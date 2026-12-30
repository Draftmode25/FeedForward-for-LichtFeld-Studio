# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run via python -m unittest discover -s tests from a backend environment."""

import importlib.util
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import worker

worker.bootstrap()
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from feedforward.backends import MODELS, Result, View, validate
from feedforward.backends.geometry import resize, view, checkpoint
from feedforward.colmap import (
    check_support,
    source_K,
    validate_views,
    _rotation_to_quaternion,
    prepare_masks,
    _downsample,
)
from feedforward.pipeline import run_pipeline, trajectory
from feedforward.extraction import probe_video, sample_rate, extract_frames
from feedforward.refinement import refine, _solve
from tools.compare import compare


def quiet(*args):
    pass


class PipelineTests(unittest.TestCase):
    def setUp(self):
        # Synthetic image fixtures never need the multi-GiB model cache.
        model = patch("feedforward.pipeline.prepare_model")
        model.start()
        self.addCleanup(model.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        from feedforward.licensing import receipt
        path = receipt(MODELS["lingbot2"])
        path.parent.mkdir(parents=True)
        path.touch()
        self.source = self.root / "input"
        self.source.mkdir()
        self.frames = []
        for i in range(8):
            path = self.source / f"frame_{i + 1:06d}.jpg"
            Image.new("RGB", (96, 64), (i, 20, 200)).save(path)
            self.frames.append(path)
        self.K = np.array([[80.0, 0, 47.5], [0, 81, 31.5], [0, 0, 1.0]])
        self.settings = dict(
            MODELS["lingbot2"].options(),
            input_path=str(self.source),
            input_is_images=True,
            point_budget=200,
            output_dir=str(self.root / "out"),
        )
        self.cancel = threading.Event()

    def views(self, frames=None):
        views = []
        for i, path in enumerate(frames or self.frames):
            pose = np.eye(4)
            pose[0, 3] = 0.08 * i
            views.append(
                View(
                    path,
                    path.name,
                    (96, 64),
                    np.eye(3),
                    pose,
                    self.K.copy(),
                    np.full((64, 96), 3.0, np.float32),
                    np.full((64, 96), 3.0),
                )
            )
        return views

    def test_sampling_rate_and_fractional_source(self):
        self.assertEqual(sample_rate(6, 60, 120), 2)
        self.assertEqual(sample_rate(6, 10, 120, 4), 4)
        self.assertEqual(sample_rate(2.75, None, 120), 2.75)
        with (
            patch("feedforward.extraction.shutil.which", return_value="ffprobe"),
            patch("feedforward.extraction.subprocess.run") as probe,
        ):
            probe.return_value.stdout = (
                '{"streams":[{"avg_frame_rate":"30000/1001","width":4096,"height":2048}],"format":{"duration":"6.0"}}'
            )
            self.assertEqual(probe_video(self.source, allow_opencv=False), (6.0, 30000 / 1001))
            size = []
            probe_video(self.source, allow_opencv=False, dimensions=size)
            self.assertEqual(size, [4096, 2048])
        for bad in (0, -1, float("nan"), 61):
            with self.assertRaisesRegex(ValueError, "FPS"):
                validate(dict(self.settings, input_is_images=False, fps=bad))

    def test_presets(self):
        for spec in MODELS.values():
            for i in range(3):
                validate(spec.options(i))
        with self.assertRaises(ValueError):
            validate(dict(MODELS["loopmap"].options(), resolution=401))

    def test_world_to_camera_and_quaternion(self):
        for angle in ([4, -8, 52], [180, 0, 0], [0, 180, 0], [0, 0, 180]):
            R = Rotation.from_euler("xyz", angle, degrees=True).as_matrix()
            q = _rotation_to_quaternion(R)
            np.testing.assert_allclose(Rotation.from_quat([*q[1:], q[0]]).as_matrix(), R, atol=1e-10)
            W = np.eye(4)
            W[:3, :3], W[:3, 3] = R, (1, 2, -3)
            v = view(
                self.frames[0], np.eye(3), W[:3], self.K, np.ones((64, 96)), None, (96, 64), inverse=True
            )
            np.testing.assert_allclose(v.c2w @ W, np.eye(4), atol=1e-10)

    def test_odd_crop_padding_and_half_resolution_depth(self):
        for dx, dy in ((-8, -3), (7, 5)):
            T = resize(53 / 96, 39 / 64, dx, dy)
            v = view(self.frames[0], T, np.eye(4), T @ self.K, np.ones((16, 24)), None, (48, 32))
            np.testing.assert_allclose(source_K(v), self.K)
            validate_views([v], self.frames[:1])

    @unittest.skipUnless(importlib.util.find_spec("loopmap"), "needs the pinned LoopMap environment")
    def test_loopmap_crop_exif_and_calibrated_colmap(self):
        from feedforward.backends.loopmap import _prepare_sequence
        from feedforward.colmap import camera_lines
        from feedforward.extraction import _write_jpeg

        # The first JPEG is a landscape capture stored sideways. EXIF must
        # be applied exactly once, even when the other images are upright.
        source = self.root / "sideways.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (520, 800)).save(source, exif=exif)
        _write_jpeg(source, self.frames[0])
        Image.new("RGB", (800, 520)).save(self.frames[1])
        Image.new("RGB", (520, 800)).save(self.frames[2])
        frames = self.frames[:3]
        s = dict(resolution=512, loopmap_principal_points=[[359.5, 239.5], None, None])
        images, transforms, details = _prepare_sequence(frames, s, self.cancel)
        self.assertEqual(images.shape[0], 3)
        self.assertGreater(images.shape[3], images.shape[2])
        self.assertTrue(details["principal_points_supplied"])
        for i, (path, (T, (w, h)), box) in enumerate(zip(frames, transforms, details["crop_boxes_xyxy"])):
            left, top, right, bottom = box
            self.assertAlmostEqual((right-left) / (bottom-top), w / h, delta=0.004)
            np.testing.assert_allclose(T @ [left-0.5, top-0.5, 1], [-0.5, -0.5, 1], atol=1e-8)
            np.testing.assert_allclose(T @ [right-0.5, bottom-0.5, 1], [w-0.5, h-0.5, 1])
            K = np.array([[300, 0, (w-1)/2], [0, 300, (h-1)/2], [0, 0, 1]])
            v = view(path, T, np.eye(4), K, np.ones((h, w)), None, (w, h))
            line, _ = camera_lines(i+1, v, np.eye(3))
            parts = line.split()
            self.assertEqual(tuple(map(int, parts[2:4])), (800, 520) if i < 2 else (520, 800))
            np.testing.assert_allclose(list(map(float, parts[4:])), [
                300*(right-left)/w, 300*(bottom-top)/h, (left+right)/2, (top+bottom)/2])
            if i == 0:
                np.testing.assert_allclose(list(map(float, parts[6:])), [360, 240], atol=0.5)
        with self.assertRaisesRegex(ValueError, "principal_points"):
            _prepare_sequence(frames, dict(s, loopmap_principal_points=[None]), self.cancel)

    def test_loopmap_preserves_panorama_and_mixed_canvas(self):
        from feedforward.backends.loopmap import _prepare_sequence
        for extra in ({}, {"panorama_clips": [2]}):
            s = dict(panorama=True, resolution=384, **extra)
            with patch("feedforward.backends.loopmap._mixed_sequence", return_value=("batch", [])) as prepare:
                batch, _, info = _prepare_sequence(self.frames, s, self.cancel)
                prepare.assert_called_once_with(self.frames, 384, self.cancel)
                self.assertEqual(batch, "batch")
                self.assertEqual(info["preprocessing"], "square_bicubic")
            with self.assertRaisesRegex(ValueError, "principal points"):
                _prepare_sequence(self.frames, dict(s, loopmap_principal_points=[]), self.cancel)

    def test_loopmap_progress_observes_passes_and_restores_model(self):
        from feedforward.backends.loopmap import _pass_progress

        class Model:
            def refine_latent_once(self, value, *, retained_outputs):
                return value, retained_outputs

            def decode_refinement(self, value):
                return value

        class Mapper:
            model = Model()

        mapper = Mapper()
        events = []
        with _pass_progress(mapper, 8, 240, self.cancel, lambda f, s: events.append((f, s))):
            for i in (1, 2):
                self.assertEqual(mapper.model.refine_latent_once(i, retained_outputs="dense"), (i, "dense"))
            self.assertEqual(mapper.model.decode_refinement(42), 42)
        self.assertEqual(vars(mapper.model), {})
        self.assertEqual(len(events), 3)
        self.assertIn("pass 2 of up to 8", events[1][1])
        self.assertIn("decoding", events[2][1])
        self.assertTrue(0.32 < events[0][0] < events[1][0] < events[2][0] < 0.81)
        self.cancel.set()
        with self.assertRaises(InterruptedError):
            with _pass_progress(mapper, 8, 240, self.cancel, quiet):
                mapper.model.refine_latent_once(1, retained_outputs="none")
        self.assertEqual(vars(mapper.model), {})
        with _pass_progress(object(), 8, 240, self.cancel, quiet):
            pass  # Implementations without per-pass methods use stage progress.

    def test_loopmap_fp32_rebase_and_invalid_projective_row(self):
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 3] = [1, 2, 3]
        pose[3] += np.array([-5.1e-8, -1.5e-9, -3e-8, 1.19e-7])

        def make_view():
            return view(self.frames[0], np.eye(3), pose, self.K, np.ones((64, 96)), None, (96, 64))

        v = make_view()
        validate_views([v], self.frames[:1])
        np.testing.assert_array_equal(v.c2w[3], [0, 0, 0, 1])
        np.testing.assert_array_equal(v.c2w[:3], pose[:3])
        pose[3, 0] = 0.001
        with self.assertRaisesRegex(ValueError, "Invalid camera pose"):
            validate_views([make_view()], self.frames[:1])

    def test_invalid_pose_and_calibration(self):
        for key in ("pose", "focal", "order", "confidence"):
            views = self.views()
            if key == "pose":
                views[0].c2w[0, 0] = -1
            if key == "focal":
                views[0].K[0, 0] = 0
            if key == "order":
                views.reverse()
            if key == "confidence":
                views[0].confidence = np.zeros((1, 2))
            with self.assertRaises(ValueError):
                validate_views(views, self.frames)

    def test_occlusion_and_duplicate_front_wall(self):
        v = self.views()[0]
        prepare_masks([v], {}, {})
        stats = dict(agreed=0, occluded=0, tested=0, unverified=0)
        xyz = np.array(
            [[0.0, 0.0, 3.0], [0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [10.0, 0.0, 2.0], [0.0, 0.0, -1.0]]
        )
        keep = check_support(xyz, [v], 1, 0.03, stats)
        np.testing.assert_array_equal(keep, [True, False, True, True, True])
        self.assertEqual(stats, dict(agreed=1, occluded=1, tested=2, unverified=3))

    def test_mask_confidence_and_voxel(self):
        v = self.views()[0]
        mask = np.zeros((64, 96), np.uint8)
        mask[:, :30] = 255
        Image.fromarray(mask).save(self.root / (v.path.stem + ".png"))
        v.confidence[40, 40] = 0.5
        prepare_masks([v], dict(conf_threshold=1.0, mask_dir=str(self.root)), {})
        self.assertEqual(int(v.mask.sum()), (96 - 30) * 64 - 1)
        xyz = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.1], [2.0, 2.0, 2.0]])
        out, rgb = _downsample(xyz, xyz, dict(voxel=0.2, point_budget=5))
        self.assertEqual(len(out), 2)
        np.testing.assert_allclose(rgb, out)

    def test_no_evidence_no_adjustment_and_jump(self):
        views = self.views()
        views[4].c2w[0, 3] += 10
        self.assertTrue(trajectory(views)["possible_jumps"])
        self.assertFalse(refine(views, self.cancel, quiet)["applied"])

    @unittest.skipUnless(importlib.util.find_spec("pycolmap"), "optional PyCOLMAP")
    def test_bundle_adjustment(self):
        views = self.views()
        rng = np.random.default_rng(1)
        tracks = []
        for xyz in rng.uniform([-0.4, -0.3, 2.6], [0.4, 0.3, 4.0], (50, 3)):
            obs = []
            for i, v in enumerate(views):
                p = self.K @ (xyz - v.c2w[:3, 3])
                obs.append((i, p[:2] / p[2]))
            tracks.append((xyz, obs))
        views[3].c2w[1, 3] = 0.01
        report = _solve(views, tracks)
        self.assertTrue(report["applied"])
        self.assertLess(report["after_px"], report["before_px"])
        self.assertAlmostEqual(views[3].c2w[1, 3], 0.0, places=4)

    def test_pipeline_replay_and_reuse(self):
        def fake(frames, settings, cancel, progress, metrics):
            metrics.update(inference_seconds=0.1, peak_allocated_gib=1.0)
            return Result(self.views(frames), {})

        with patch("feedforward.pipeline.infer", side_effect=fake) as backend:
            a = run_pipeline(self.settings, self.cancel, quiet)
            self.assertEqual(run_pipeline(self.settings, self.cancel, quiet), a)
            self.assertEqual(backend.call_count, 1)
            b = run_pipeline(dict(self.settings, **MODELS["lingbot1"].options()), self.cancel, quiet)
            self.assertNotEqual(a, b)
            self.assertEqual(len(list(compare([a, b]))), 2)
            self.assertEqual(len(list((b / "depths").glob("*.tiff"))), 8)
            self.assertEqual((b / "images" / self.frames[0].name).read_bytes(), self.frames[0].read_bytes())
            (b / "images" / self.frames[0].name).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                list(compare([a, b]))
            if importlib.util.find_spec("pycolmap"):
                import pycolmap

                rec = pycolmap.Reconstruction(str(a / "sparse/0"))
                self.assertEqual((rec.num_images(), rec.num_points3D()), (8, 200))
                np.testing.assert_allclose(rec.camera(1).params, [80, 81, 48, 32])
                np.testing.assert_allclose(rec.image(2).projection_center(), [0.08, 0, 0], atol=1e-7)

    def test_malformed_export_never_reused(self):
        def fake(frames, *args):
            return Result(self.views(frames), {})

        with patch("feedforward.pipeline.infer", side_effect=fake):
            a = run_pipeline(self.settings, self.cancel, quiet)
            (a / "sparse/0/images.txt").write_text("truncated")
            b = run_pipeline(self.settings, self.cancel, quiet)
            self.assertNotEqual(a, b)
            self.assertEqual((a / "sparse/0/images.txt").read_text(), "truncated")
            self.assertEqual(len((b / "sparse/0/images.txt").read_text().splitlines()), 16)

    def test_failed_job_cleanup(self):
        with patch("feedforward.pipeline.infer", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                run_pipeline(self.settings, self.cancel, quiet)
        self.assertFalse(list((self.root / "out").iterdir()))
        self.assertTrue(all(p.exists() for p in self.frames))

    def test_combined_video_reconstruction_passes_ordered_frames_to_one_inference(self):
        clips = [self.root / "z" / "walk.mp4", self.root / "a" / "walk.mp4"]
        for clip in clips:
            clip.parent.mkdir()
            clip.touch()
        decoded = []

        def decode(clip, folder, fps, limit, ids, cancel, progress):
            decoded.append((clip, limit))
            paths = []
            for i in range(limit):
                path = folder / f"candidate_{i:06d}.jpg"
                Image.new("RGB", (96, 64), (30 if clip == clips[0] else 200, 0, 0)).save(path)
                ids.append(f"{clip.name}#frame={i}")
                paths.append(path)
            return paths

        def infer(frames, settings, cancel, progress, metrics):
            self.assertEqual(len(frames), 12)
            self.assertEqual([p.name for p in frames], [f"frame_{i:06d}.jpg" for i in range(1, 13)])
            colors = []
            for frame in frames:
                with Image.open(frame) as image:
                    colors.append(image.getpixel((0, 0))[0] > 100)
            self.assertEqual(colors, [False] * 4 + [True] * 8)
            return Result(self.views(frames), {})

        settings = dict(self.settings, input_path=list(map(str, clips)), input_is_images=False,
                        fps=10, max_frames=12)
        with (patch("feedforward.extraction.probe_video", side_effect=[(1, 30), (2, 30)]),
              patch("feedforward.extraction._extract_ffmpeg", side_effect=decode),
              patch("feedforward.pipeline.infer", side_effect=infer) as model):
            output = run_pipeline(settings, self.cancel, quiet)
            model.assert_called_once()
        self.assertEqual(decoded, [(clips[0], 4), (clips[1], 8)])
        self.assertTrue((output / "sparse" / "0" / "images.txt").is_file())
        self.assertEqual(len(list((output / "images").glob("*.jpg"))), 12)
        from feedforward.pipeline import signature
        self.assertNotEqual(signature(settings), signature(dict(settings, input_path=settings["input_path"][::-1])))

    def test_two_panoramas_one_dataset(self):
        from feedforward import panorama
        from tools.compare import read_run

        clips = [self.root / name for name in ("one.mp4", "two.mp4")]
        for clip in clips:
            clip.touch()

        def decode(clip, folder, fps, limit, ids, cancel, progress):
            path = folder / "candidate_1.jpg"
            Image.new("RGB", (256, 128), (100, 20, 50)).save(path)
            ids.append(f"{clip.name}#frame=71")
            return [path]

        def infer(frames, settings, cancel, progress, metrics):
            views = []
            for i, path in enumerate(frames):
                pose = np.eye(4)
                yaw, pitch, _ = panorama.view_layout(6, 90, 0)[i % 8]
                pose[:3, :3] = panorama.orientation(yaw, pitch)
                pose[0, 3] = 10 * (i // 8) + (-1) ** i * 0.25
                depth = np.zeros((65, 65), np.float32)
                depth[32, 32] = 3
                views.append(View(path, "", (65, 65), np.eye(3), pose, self.K.copy(), depth))
            return Result(views, {})

        settings = dict(self.settings, input_path=list(map(str, clips)), input_is_images=False,
                        fps=1, max_frames=2, panorama=True, pano_size=65, auto_level=True)
        with (patch("feedforward.extraction.probe_video", return_value=(1, 30)),
              patch("feedforward.extraction._extract_ffmpeg", side_effect=decode),
              patch.object(panorama, "projection_maps", wraps=panorama.projection_maps) as maps,
              patch("feedforward.pipeline.infer", side_effect=infer) as model):
            output = run_pipeline(settings, self.cancel, quiet)
            self.assertEqual(output, run_pipeline(settings, self.cancel, quiet))
            maps.assert_called_once()
            model.assert_called_once()
        report = read_run(output)
        self.assertTrue(report["rig"]["applied"])
        self.assertEqual(report["image_count"], 16)
        self.assertEqual(report["depth_maps"], 16)
        self.assertEqual(report["settings"]["pano_views_per_frame"], 8)
        self.assertEqual(len(report["pole_depth_alignment"]["views"]), 4)
        self.assertEqual([c["pitch_deg"] for c in report["rig"]["cameras"]], [0]*6 + [90, -90])
        from feedforward.pipeline import signature
        self.assertNotEqual(report["signature"], signature({**panorama.DEFAULTS, **settings}))
        self.assertEqual(report["trajectory"]["median_step"], 10)
        self.assertFalse((output / "panoramas").exists())
        self.assertEqual([r["image"] for r in report["frames"]],
                         [f"video_{c:03d}_frame_000001_view_{v:02d}.jpg"
                          for c in (1, 2) for v in range(1, 9)])
        self.assertIn("two.mp4#frame=71#view=1", report["frames"][8]["source"])
        sparse = output / "sparse/0"
        self.assertEqual((sparse / "cameras.txt").read_text().splitlines()[0],
                         "1 PINHOLE 65 65 32.5 32.5 32.5 32.5")
        xyz = np.loadtxt(sparse / "points3D.txt")[:, 1:4]
        np.testing.assert_allclose(xyz[[0, 3, 6, 7, 8]],
                                   [[0, 0, 3], [0, 0, -3], [0, -3, 0], [0, 3, 0], [10, 0, 3]], atol=1e-8)

    def test_reject_mismatched_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            checkpoint(dict(backend="loopmap", checkpoint=str(self.frames[0])))

    def test_mixed_sequence_exports_one_dataset_and_fits_only_panorama(self):
        from feedforward import panorama
        from tools.compare import read_run

        clips = [self.root / name for name in ("first.mp4", "panorama.mp4", "last.mp4")]
        for clip in clips:
            clip.touch()

        def decode(clip, folder, fps, limit, ids, cancel, progress):
            path = folder / "candidate_1.jpg"
            size = (256, 128) if clip == clips[1] else (96, 64)
            Image.new("RGB", size, (80, 70, 65)).save(path)
            ids.append("frame=25")
            return [path]

        predicted = []
        def infer(frames, settings, cancel, progress, metrics):
            layout = panorama.view_layout(6, 90, 0)
            for i, path in enumerate(frames):
                pano = 1 <= i <= 8
                pose = np.eye(4)
                pose[0, 3] = i
                if pano:
                    pose[:3, :3] = panorama.orientation(*layout[i - 1][:2])
                size = (65, 65) if pano else (96, 64)
                depth = np.ones(size[::-1], np.float32)
                predicted.append(View(path, "", size, np.eye(3), pose, self.K.copy(), depth))
            return Result(predicted, {})

        settings = dict(self.settings, input_path=list(map(str, clips)), input_is_images=False,
                        max_frames=3, fps=1, panorama=True, panorama_clips=[2], pano_size=65, auto_level=False,
                        support=1)
        with (patch("feedforward.extraction.probe_video", return_value=(1, 30)),
              patch("feedforward.extraction._extract_ffmpeg", side_effect=decode),
              patch("feedforward.pipeline.infer", side_effect=infer) as model,
              patch("feedforward.colmap.check_support", wraps=check_support) as support):
            output = run_pipeline(settings, self.cancel, quiet)
            self.assertEqual(output, run_pipeline(settings, self.cancel, quiet))
            model.assert_called_once()
            # One sample per clip. No other clip should supply depth evidence.
            self.assertEqual(support.call_count, 10)
            self.assertTrue(all(call.args[1] == [] for call in support.call_args_list))
        report = read_run(output)
        self.assertEqual(report["image_count"], 10)
        self.assertEqual(report["settings"]["panorama_clips"], [2])
        self.assertEqual(len(report["rig"]["before_correction"]), 1)
        self.assertEqual(len(report["pole_depth_alignment"]["views"]), 2)
        self.assertEqual(report["frames"][0]["image"], "video_001_frame_000001.jpg")
        self.assertEqual(report["frames"][-1]["image"], "video_003_frame_000001.jpg")
        np.testing.assert_allclose([v.c2w[0, 3] for v in predicted], [0, *([4.5] * 8), 9])
        np.testing.assert_array_equal(predicted[0].K, self.K)

    def test_blur_rejection(self):
        with self.assertRaisesRegex(ValueError, "usable frames.*Best sharpness.*Auto"):
            extract_frames(
                self.source,
                self.root / "out",
                is_image_dir=True,
                fps=3,
                blur_filter=True,
                blur_threshold=10,
                max_frames=8,
                cancel=self.cancel,
                progress=quiet,
            )

    def test_auto_sharpness_per_clip_preserves_order_and_absolute_override(self):
        from feedforward.extraction import _filter_scores
        paths = [Path(clip) / str(i) for clip in ("4K", "HD") for i in range(4)]
        scores = dict(zip(paths, [0, 1, 8, 12, 15, 50, 80, 100]))
        self.assertEqual(_filter_scores(scores, 0), paths[2:4] + paths[5:])
        self.assertEqual(_filter_scores(scores, 50), paths[5:])
        self.assertEqual(_filter_scores({paths[0]: 0.0}, 0), [])

    def test_auto_sharpness_rejects_blur_and_blank_on_unicode_path(self):
        from PIL import ImageFilter
        from feedforward.extraction import _sharpness
        sharp = Image.fromarray(np.uint8((np.indices((128, 128))[1] // 8 % 2) * 220))
        for path in self.frames[:5]:
            sharp.save(path)
        sharp.filter(ImageFilter.GaussianBlur(5)).save(self.frames[5])
        out = self.root / "frames_\u753b"
        ids = []
        found = extract_frames(self.source, out / "images", is_image_dir=True, fps=3, blur_filter=True,
                               blur_threshold=0, max_frames=8, minimum=2, source_ids=ids,
                               cancel=self.cancel, progress=quiet)
        self.assertEqual(ids, [p.name for p in self.frames[:5]])
        self.assertEqual(len(found), 5)
        bad = out / "broken.jpg"
        bad.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "Unreadable frame"):
            _sharpness(bad)

    def test_fastforks_is_opt_in_and_has_no_offload_discount(self):
        from feedforward.backends import estimate_gib
        from feedforward.backends.accelerator import options, install
        from feedforward.licensing import receipt
        for spec in MODELS.values():
            self.assertFalse(spec.options().get("fastforks"))
        with self.assertRaisesRegex(ValueError, "Fastforks"):
            validate(dict(self.settings, fastforks=True))
        s = MODELS["loopmap"].options()
        fast = dict(s, fastforks=True, adaptive_stop=False, offline=True)
        self.assertGreater(estimate_gib(fast, 120), estimate_gib(s, 120))
        self.assertEqual(options(fast, 288, 512), ("loopmap", dict(long_side=512, max_steps=8, cutoff=0)))
        self.assertEqual(options(s, 288, 512)[1]["cutoff"], s["cutoff"])
        self.assertEqual(options(MODELS["omega"].options(), 288, 512)[1]["area_side"], 384)
        with self.assertRaises(PermissionError):
            install(fast, self.cancel, quiet)
        receipt(MODELS["loopmap"]).touch()
        with patch("feedforward.installer._run") as run:
            with self.assertRaisesRegex(RuntimeError, "online"):
                install(fast, self.cancel, quiet)
            run.assert_not_called()

    def test_fastforks_separate_cache_and_notice(self):
        from feedforward.licensing import receipt
        from feedforward.backends.accelerator import VERSION, REVISION, LOOPMAP_BASE
        for key in ("omega", "loopmap"):
            spec = MODELS[key]
            receipt(spec).touch()
            s = dict(self.settings, **spec.options())
            with patch("feedforward.pipeline.infer",
                       side_effect=lambda frames, *_: Result(self.views(frames), {})):
                native = run_pipeline(s, self.cancel, quiet)
                accelerated = run_pipeline(dict(s, fastforks=True), self.cancel, quiet)
            self.assertNotEqual(native, accelerated)
            meta = json.loads((accelerated / "feedforward.json").read_text(encoding="utf8"))
            self.assertTrue(meta["settings"]["fastforks"])
            self.assertNotIn("offload", meta["settings"])
            text = (accelerated / "MODEL_USAGE_NOTICE.txt").read_text(encoding="utf8")
            for value in (spec.license, REVISION, VERSION, LOOPMAP_BASE if key == "loopmap" else spec.revision):
                self.assertIn(value, text)

    def test_every_export_includes_correct_terms_without_authentication_data(self):
        from feedforward.licensing import receipt, VERSION
        secret = "hf_" + "X" * 20
        self.frames[0].rename(self.source / (secret + ".jpg"))
        for spec in MODELS.values():
            with self.subTest(model=spec.key):
                receipt(spec).touch()
                settings = dict(self.settings, **spec.options(), token=secret, password=secret,
                                unknown={"access_token": secret})
                def fake(frames, settings, cancel, progress, metrics):
                    return Result(self.views(frames), {})
                with patch("feedforward.pipeline.infer", side_effect=fake):
                    output = run_pipeline(settings, self.cancel, quiet)
                raw = (output / "feedforward.json").read_text(encoding="utf8")
                notice = (output / "MODEL_USAGE_NOTICE.txt").read_text(encoding="utf8")
                data = json.loads(raw)["model_usage"]
                self.assertNotIn(secret, raw + notice)
                self.assertEqual(data["feedforward_version"], VERSION)
                for value in (spec.key, spec.name, spec.revision, spec.weights_revision, spec.license,
                              data["license_url"], data["attribution"], data["restrictions"]):
                    self.assertIn(value, notice)
                self.assertIn("GPL-3.0-or-later", notice)
                self.assertEqual("FAIR" in notice, spec.key != "lingbot1")
                self.assertIn("Robbyant" if spec.key.startswith("lingbot") else "Meta", notice)

    def test_receipt_required_before_replay(self):
        from feedforward.licensing import receipt
        with patch("feedforward.pipeline.infer", return_value=Result(self.views(), {})):
            with patch("feedforward.pipeline.destination", return_value=self.root) as target:
                self.assertEqual(run_pipeline(self.settings, self.cancel, quiet), self.root)
                receipt(MODELS["lingbot2"]).unlink()
                with self.assertRaises(PermissionError):
                    run_pipeline(self.settings, self.cancel, quiet)
                target.assert_called_once()
