# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

import tempfile
import threading
import unittest
from pathlib import Path

import worker

worker.bootstrap()
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from feedforward import panorama
from feedforward.backends import View
from feedforward.backends.geometry import resize
from feedforward.colmap import source_K


class PanoramaTests(unittest.TestCase):
    def test_custom_vertical_rings_and_counts(self):
        for top, bottom in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 3), (6, 6)):
            options = dict(panorama.DEFAULTS, pano_count=4, pano_top=top, pano_bottom=bottom)
            panorama.validate_panorama(options)
            self.assertEqual(panorama.view_count(options), 4 + top + bottom)
            maps = panorama.projection_maps(360, 180, 101, 90, 0, 4, top, bottom)
            self.assertEqual(len(maps), 4 + top + bottom)
            for j, count, sign in ((4, top, 1), (4 + top, bottom, -1)):
                for i in range(count):
                    x, y = maps[j+i]
                    if count == 1:
                        self.assertEqual(y[50, 50], 0 if sign > 0 else 179)
                    else:
                        np.testing.assert_allclose([x[50, 50]+0.5, y[50, 50]+0.5],
                                                   [(180 + 360*i/count) % 360, 90 - sign*60], atol=1e-4)

    def test_directions_and_pitch(self):
        maps = panorama.projection_maps(360, 180, 101, 90, 0, 6)
        for (x, y), longitude in zip(maps[:-2], (180, 240, 300, 0, 60, 120), strict=True):
            self.assertAlmostEqual(x[50, 50] + 0.5, longitude, places=4)
            self.assertAlmostEqual(y[50, 50], 89.5, places=4)
        # A 25 pixel offset on this grid subtends atan(25 / 50.5).
        angle = np.degrees(np.arctan(25 / 50.5))
        x, y = maps[0]
        self.assertAlmostEqual(x[50, 75], 179.5 + angle, places=4)
        self.assertAlmostEqual(y[25, 50], 89.5 - angle, places=4)
        x, y = panorama.projection_maps(360, 180, 101, 90, 30, 4)[1]
        np.testing.assert_allclose([x[50, 50], y[50, 50]], [269.5, 59.5], atol=1e-4)

    def test_vertical_views_face_poles_even_with_custom_side_pitch(self):
        maps = panorama.projection_maps(360, 180, 101, 70, 18, 5)
        self.assertEqual(len(maps), 7)
        for (x, y), row, sign in ((maps[-2], 0, 1), (maps[-1], 179, -1)):
            self.assertEqual(y[50, 50], row)
            # The lower edge of the sky view and upper edge of the ground view
            # point toward the first side camera. Both right edges look east.
            self.assertAlmostEqual(x[50 + 30 * sign, 50], 179.5, places=4)
            self.assertAlmostEqual(x[50, 80], 269.5, places=4)
            angle = np.degrees(np.arctan(30 * np.tan(np.radians(55)) / 50.5))
            self.assertAlmostEqual(y[50, 80], 89.5 - sign * (90 - angle), places=4)

    def test_named_presets_cover_sphere_with_overlap_at_poles(self):
        lon, lat = np.meshgrid(np.radians(np.arange(360)), np.radians(np.arange(-90, 91)))
        rays = np.stack([np.cos(lat)*np.sin(lon), -np.sin(lat), np.cos(lat)*np.cos(lon)], axis=-1)
        for count, fov in ((4, 110), (6, 90), (8, 90)):
            coverage = np.zeros(lat.shape, int)
            for yaw, pitch, angle in panorama.view_layout(count, fov, 0):
                local = rays @ panorama.orientation(yaw, pitch)
                coverage += np.max(np.abs(local[..., :2]), axis=-1) < local[..., 2] * np.tan(np.radians(angle/2))
            self.assertTrue((coverage > 0).all())
            self.assertGreaterEqual(coverage[90 + 42, 0], 2)
            self.assertGreaterEqual(coverage[90 - 42, 0], 2)

    def test_seam_interpolates_and_poles_do_not_wrap(self):
        image = np.zeros((180, 360), np.uint8)
        image[:, -1], image[:, 0] = 40, 200
        x, y = panorama.projection_maps(360, 180, 101, 90, 0, 6)[3]
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "seam.png"
            Image.fromarray(image).save(source)
            paths, _ = panorama.split_frames(
                [source], ["test"], [1], Path(folder) / "views", dict(panorama.DEFAULTS, pano_size=101),
                threading.Event(), lambda *_: None,
            )
            with Image.open(paths[3]) as tile:
                # The center falls halfway between the last and first columns.
                self.assertAlmostEqual(tile.getpixel((50, 50))[0], 120, delta=5)
        self.assertGreater(x[50, 49], 357)
        self.assertLess(x[50, 51], 2)
        for pitch, row in ((90, 0), (-90, 179)):
            _, y = panorama.projection_maps(360, 180, 101, 90, pitch, 2)[0]
            self.assertEqual(y[50, 50], row)

    def test_rig_fit_in_camera_to_world_space(self):
        options = dict(panorama.DEFAULTS, pano_pitch=12)
        base = Rotation.from_euler("xyz", [23, 40, -16], degrees=True).as_matrix()
        transform = resize(0.5, 0.5)
        predicted = np.array([[260., 0, 254.5], [0, 250., 257.5], [0, 0, 1]])
        views, expected = [], []
        for i in range(8):
            sign = (-1) ** i
            pose = np.eye(4)
            angles = [60 * i, 12] if i < 6 else [0, 90 if i == 6 else -90]
            offset = Rotation.from_euler("YX", angles, degrees=True).as_matrix()
            expected.append(base @ offset)
            pose[:3, :3] = Rotation.from_euler("z", sign * 2, degrees=True).as_matrix() @ expected[-1]
            pose[:3, 3] = [1 + sign * 0.25, 2, 3]
            views.append(View(Path(f"frame_1_view_{i}.jpg"), "", (512, 512), transform, pose,
                              transform @ predicted, np.full((256, 256), 3.), world=np.ones(3)))

        def report(_, message):
            # Report in the training grid before overriding any inference calibration.
            # Side cameras and the wider pole cameras have different known focal lengths.
            mean_fx_error = (6 * 4 + 2 * (260 - 256 / np.tan(np.radians(55)))) / 8
            self.assertIn(f"fx {mean_fx_error:.2f}", message)
            np.testing.assert_allclose(source_K(views[0]), predicted)

        original = views[0].c2w.copy()
        result = panorama.fit_rig(views, dict(options, pano_rig=False), threading.Event(), report)
        self.assertFalse(result["applied"])
        np.testing.assert_array_equal(views[0].c2w, original)
        np.testing.assert_allclose(source_K(views[0]), predicted)
        self.assertIsNotNone(views[0].world)
        result = panorama.fit_rig(views, options, threading.Event(), report)
        self.assertTrue(result["applied"])
        before = result["before_correction"][0]
        self.assertAlmostEqual(before["center_rms"], 0.25)
        self.assertAlmostEqual(before["rotation_rms_deg"], 2)
        np.testing.assert_allclose(before["intrinsics_delta_px"][0], [4, -6, -1, 2])
        for i, (view, rotation) in enumerate(zip(views, expected, strict=True)):
            np.testing.assert_allclose(view.c2w[:3, 3], [1, 2, 3])
            np.testing.assert_allclose(view.c2w[:3, :3], rotation, atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(view.c2w[:3, :3]), 1)
            f = 256 if i < 6 else 256 / np.tan(np.radians(55))
            np.testing.assert_allclose(source_K(view), [[f, 0, 255.5], [0, f, 255.5], [0, 0, 1]])
            self.assertIsNone(view.world)
            np.testing.assert_array_equal(view.depth, 3.)

    def test_pole_scale_matches_same_rays_without_moving_side_views(self):
        # A sphere at constant range yields a different camera Z in each view.
        size = 128
        y, x = np.mgrid[:size, :size]
        views, expected = [], []
        for i, (yaw, pitch, fov) in enumerate(panorama.view_layout(6, 90, 0)):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("YX", [yaw, pitch], degrees=True).as_matrix()
            K = panorama.calibration(size, fov)
            depth = 4 / np.sqrt(1 + ((x-63.5)**2 + (y-63.5)**2) / K[0, 0]**2)
            expected.append(depth)
            factor = 1.285 if i == 7 else 0.93 if i == 6 else 1
            views.append(View(Path(f"{i}.jpg"), "", (size, size), np.eye(3), pose, K, depth * factor,
                              mask=np.ones_like(depth, bool)))
        report = panorama.align_pole_depths(views, 8, threading.Event(), sides=6)
        self.assertEqual(len(report["views"]), 2)
        for v, reference in zip(views, expected, strict=True):
            np.testing.assert_allclose(v.depth, reference, rtol=0.002)
        # With a single overlapping reference, leave a suspected offset alone.
        for v in views[1:6]:
            v.mask[:] = False
        views[7].depth *= 1.3
        original = views[7].depth.copy()
        report = panorama.align_pole_depths(views, 8, threading.Event(), sides=6)
        self.assertEqual(report["views"][1]["scale"], 1.)
        np.testing.assert_array_equal(views[7].depth, original)

    def test_invalid_parameters(self):
        for bad in (dict(pano_count=0), dict(pano_pitch=91), dict(pano_fov=180),
                    dict(pano_top=-1), dict(pano_bottom=7), dict(pano_top=1.5),
                    dict(pano_size=-1), dict(input_is_images=True)):
            with self.assertRaises(ValueError):
                panorama.validate_panorama(bad)
