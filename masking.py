# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""CPU segmentation, ground-view reprojection and LichtFeld training masks."""

import json
from itertools import groupby
from pathlib import Path
import tempfile

from . import mask_models

DEFAULTS = dict(model="balanced", expansion=8, temporal=True, ground_only=False)


def validate(options):
    if not mask_models.ready(options["model"]):
        raise ValueError("Download the selected model in Setup > Masking or disable automatic masking.")
    if not 0 <= options["expansion"] <= 128:
        raise ValueError("Choose 0 to 128 pixels of expansion.")


def metadata(options):
    sources = {repo: mask_models.REVISIONS[repo] for repo, *_ in mask_models.FILES[options["model"]]}
    return dict(options, people=True, white="keep", black="ignore", sources=sources, license="Apache-2.0")


def usage_notice(options):
    data = metadata(options)
    lines = ["", "Person masking using " + mask_models.PICKER[data["model"]],
             "PP-HumanSeg by PaddlePaddle Authors, distributed by OpenCV."]
    if data["model"] == "sam":
        lines.append("SAM 2.1 Tiny by Meta Platforms, Inc. and affiliates.")
    lines.extend(f"https://huggingface.co/{repo}/tree/{rev}" for repo, rev in data["sources"].items())
    lines += ["Masking model files are Apache-2.0. Reconstruction terms still apply.",
              "Training masks do not obscure people in source photographs. Review before sharing."]
    return "\n".join(lines) + "\n"


def _layout(settings):
    from .panorama import view_layout
    if not settings.get("panorama"):
        return [None]
    layout = view_layout(settings["pano_count"], settings["pano_fov"], settings["pano_pitch"],
                         settings.get("pano_top", 1), settings.get("pano_bottom", 1))
    return layout[:settings.get("pano_views_per_frame", len(layout))]


def _ground_map(size, direction, ground):
    """Map side pixels to the downward view using their shared center."""
    import numpy as np
    from .panorama import calibration, orientation
    def camera(view):
        return orientation(*view[:2]) @ np.linalg.inv(calibration(size, view[2]))
    transform = np.linalg.solve(camera(ground), camera(direction))
    y, x = np.ogrid[:size, :size]
    u, v, z = (a*x + b*y + c for a, b, c in transform)
    if not (z > 0).any():
        return None
    return tuple(np.where(z > 0, t/np.maximum(z, 1e-8), -1).astype(np.float32) for t in (u, v))


def _read(path):
    from PIL import Image
    import numpy as np
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _binary(path, shape):
    from PIL import Image
    import numpy as np
    with Image.open(path) as image:
        if image.size != shape[::-1]:
            raise ValueError(f"Mask size mismatch for {path.name}")
        return np.asarray(image.convert("L")) >= 128


def generate(frames, dest, settings, cancel, progress, *, clip_ids=None, old_masks=None):
    options = settings["auto_mask"]
    validate(options)
    segment = mask_models.load(options["model"])
    dest.mkdir()
    if "panorama_clips" not in settings:
        _generate_clip(frames, dest, settings, segment, cancel, progress, clip_ids, old_masks)
        return

    from .panorama import VIDEO_FRAME_NAME, image_groups
    count = len(_layout(settings))
    groups = list(image_groups(frames, settings, count))
    def clip_key(item):
        group, is_rig = item
        return VIDEO_FRAME_NAME.fullmatch(frames[group.start].name)[1], is_rig

    for (_, panoramic), slices in groupby(groups, key=clip_key):
        ranges = [group for group, _ in slices]
        start, end = ranges[0].start, ranges[-1].stop
        _generate_clip(frames[start:end], dest, dict(settings, panorama=panoramic), segment, cancel,
                       lambda f, m: progress((start + f * (end - start)) / len(frames), m), None, old_masks)


def _generate_clip(frames, dest, settings, segment, cancel, progress, clip_ids, old_masks):
    options = settings["auto_mask"]
    import cv2
    import numpy as np
    from PIL import Image

    layout = _layout(settings)
    n = len(layout)
    if not frames or len(frames) % n:
        raise ValueError("Incomplete camera group for masking.")
    radius = options["expansion"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1,)*2) if radius else None
    ground_maps = {}
    sides = settings["pano_count"] if settings.get("panorama") else n
    first_bottom = min(n, sides + settings.get("pano_top", 1))
    if options.get("ground_only") and settings.get("panorama") and first_bottom == n:
        raise ValueError("This layout has no bottom views. Disable bottom-only detection.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        raw = [Path(tmp) / (p.stem + ".png") for p in frames]
        for i, frame in enumerate(frames):
            if cancel.is_set():
                raise InterruptedError()
            progress(0.75*i/len(frames), f"Masking view {i+1}/{len(frames)} on CPU")
            rgb = _read(frame)
            # The straight-up view often yields false people against building silhouettes.
            upper = sides <= i % n < first_bottom
            skip = upper or (first_bottom < n and options.get("ground_only") and i % n < first_bottom)
            excluded = segment(rgb) if not skip else np.zeros(rgb.shape[:2], bool)
            Image.fromarray(excluded).save(raw[i])
        def detection(i):
            with Image.open(raw[i]) as image:
                mask = np.array(image, dtype=bool)
            # Fill one-frame misses only when both neighbors agree in the same view and clip.
            if (options["temporal"] and not settings.get("input_is_images")
                    and n <= i < len(frames)-n and
                    (clip_ids is None or clip_ids[i-n] == clip_ids[i] == clip_ids[i+n])):
                with Image.open(raw[i-n]) as prev, Image.open(raw[i+n]) as nxt:
                    if prev.size == nxt.size == mask.shape[::-1]:
                        mask |= np.asarray(prev, bool) & np.asarray(nxt, bool)
            return mask

        for i, frame in enumerate(frames):
            if cancel.is_set():
                raise InterruptedError()
            mask = detection(i)
            direction = layout[i % n]
            if first_bottom < n and i % n < sides:
                if i % n == 0:
                    grounds = {j: detection(i+j).astype(np.uint8) for j in range(first_bottom, n)}
                for j, ground in grounds.items():
                    if not ground.any():
                        continue
                    key = (direction, layout[j])
                    if key in ground_maps:
                        grid = ground_maps[key]
                    else:
                        grid = _ground_map(mask.shape[0], direction, layout[j])
                        if (len(ground_maps)+1) * mask.size * 8 <= 128 * 1024**2:
                            ground_maps[key] = grid
                    if grid is not None:
                        mask |= cv2.remap(ground, *grid, cv2.INTER_NEAREST) != 0
            if kernel is not None:
                mask = cv2.dilate(mask.astype(np.uint8), kernel) != 0
            if settings.get("mask_dir"):
                mask |= _binary(Path(settings["mask_dir"]) / raw[i].name, mask.shape)
            if old_masks:
                mask |= ~_binary(old_masks / raw[i].name, mask.shape)
            Image.fromarray((~mask).astype(np.uint8)*255).save(dest / raw[i].name)
            progress(0.75 + 0.25*(i+1)/len(frames), f"Saving training mask {i+1}/{len(frames)}")


def _preview(settings, stage, cancel, progress):
    from .extraction import IMAGE_EXTENSIONS
    from .panorama import image_groups, split_frames
    from PIL import Image, ImageOps
    import numpy as np
    import cv2

    source = settings["input_path"]
    path = Path(source[0] if isinstance(source, list) else source).expanduser()
    if settings.get("existing"):
        record = json.loads((path/"feedforward.json").read_text(encoding="utf8"))
        params = record["settings"]
        if params.get("panorama"):
            params.setdefault("pano_views_per_frame", params["pano_count"])
        settings = dict(params, auto_mask=settings["auto_mask"], mask_dir="", output_dir=settings["output_dir"])
        frames = [path / "images" / Path(r["image"]).name for r in record["frames"]]
        if "panorama_clips" in settings:
            groups = list(image_groups(frames, settings, len(_layout(settings))))
            group, panoramic = groups[len(groups) // 2]
            frames = frames[group]
            settings.pop("panorama_clips")
            settings["panorama"] = panoramic
        else:
            count = len(_layout(settings))
            start = (len(frames) // count // 2) * count
            frames = frames[start:start+count]
    elif settings.get("input_is_images"):
        frames = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)[:1]
    else:
        if "panorama_clips" in settings:
            # Preview the first panorama clip so bottom-view masking is visible.
            settings = settings.copy()
            index = settings.pop("panorama_clips")[0]
            path = Path(source[index - 1]).expanduser()
        capture = cv2.VideoCapture(str(path))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT))//2))
            ok, image = capture.read()
            if not ok:
                raise ValueError("Could not read preview frame.")
            preview = stage / "frame.jpg"
            Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(preview, quality=95)
            frames = [preview]
            if settings.get("panorama"):
                frames, _ = split_frames(frames, ["preview"], [1], stage / "images", settings, cancel, progress)
        finally:
            capture.release()
    masks = stage / "masks"
    generate(frames, masks, settings, cancel, progress)
    columns = min(len(frames), 4)
    sheet = Image.new("RGB", (columns*384, ((len(frames)+columns-1)//columns)*384))
    for i, path in enumerate(frames):
        rgb = _read(path).copy()
        hidden = ~_binary(masks / (path.stem+".png"), rgb.shape[:2])
        rgb[hidden] = rgb[hidden]*0.4 + np.array([153, 12, 12])
        tile = ImageOps.pad(Image.fromarray(rgb), (384, 384))
        sheet.paste(tile, (384*(i % columns), 384*(i//columns)))
    target = Path(settings["output_dir"]) / "mask-preview.jpg"
    sheet.save(target, quality=94)
    return target


def _copy_dataset(settings, stage, cancel, progress):
    """Make an independent training copy using existing poses and optional saved depth."""
    import hashlib
    import shutil
    from .pipeline import _intact, digest, SPARSE_FILES, destination
    from .colmap import export_colmap
    from .backends import View, Result
    from .backends.geometry import resize
    from scipy.spatial.transform import Rotation
    import numpy as np
    from PIL import Image

    src = Path(settings["input_path"]).resolve()
    record = json.loads((src / "feedforward.json").read_text(encoding="utf8"))
    if not _intact(src, record, cancel):
        raise ValueError("Select an intact FeedForward dataset with text cameras.")
    original = record["settings"]
    if original.get("panorama") and "pano_views_per_frame" not in original:
        original["pano_views_per_frame"] = original["pano_count"]
    options = settings["auto_mask"]
    frames = [src / "images" / row["image"] for row in record["frames"]]
    ids = [row["source"].split(":", 1)[0] if row["source"].startswith("clip") else "" for row in record["frames"]]
    masks = stage / "masks"
    generate(frames, masks, dict(original, auto_mask=options, mask_dir=""), cancel,
             lambda f, m: progress(f*0.75, m), clip_ids=ids,
             old_masks=src / "masks" if (src / "masks").is_dir() else None)
    (stage / "images").mkdir()
    for path in frames:
        if cancel.is_set():
            raise InterruptedError()
        shutil.copyfile(path, stage / "images" / path.name)
    sparse = src / "sparse/0"
    if record["depth_maps"]:
        cameras = {int(row[0]): row for row in (line.split() for line in
                   (sparse / "cameras.txt").read_text().splitlines() if line.strip())}
        poses = [line.split() for line in (sparse / "images.txt").read_text().splitlines() if line.strip()]
        views = []
        for frame, row, pose in zip(frames, record["frames"], poses, strict=True):
            _, model, w, h, fx, fy, cx, cy = cameras[int(pose[8])]
            if pose[9] != frame.name or model != "PINHOLE":
                raise ValueError("Unsupported saved camera format.")
            w, h = int(w), int(h)
            K = np.array([[float(fx), 0, float(cx)-0.5], [0, float(fy), float(cy)-0.5], [0, 0, 1]])
            c2w = np.eye(4)
            c2w[:3, :3] = Rotation.from_quat([*pose[2:5], pose[1]]).as_matrix().T
            c2w[:3, 3] = -c2w[:3, :3] @ np.array(pose[5:8], float)
            depth_path = src / "depths" / (frame.stem+".tiff")
            if depth_path.is_file():
                with Image.open(depth_path) as img:
                    depth = np.array(img, np.float32)
            else:
                depth = np.zeros((1, 1), np.float32)
            T = resize(depth.shape[1]/w, depth.shape[0]/h)
            views.append(View(stage/"images"/frame.name, row["source"], (w,h), T, c2w, T@K, depth))
            row.update(grid=list(depth.shape[::-1]), source_to_depth=T.tolist())
        export_colmap(stage, Result(views, {}), dict(original, auto_level=False, mask_dir="",
                      training_masks=str(masks)), cancel, progress, record)
        record["masked_copy_cloud"] = "regenerated from saved camera-Z depth"
    else:
        (stage/"sparse/0").mkdir(parents=True)
        for name in SPARSE_FILES:
            shutil.copyfile(sparse / name, stage/"sparse/0"/name)
        record["masked_copy_cloud"] = "original seed cloud retained (no saved depths)"
    earlier = (src/"MODEL_USAGE_NOTICE.txt").read_text(encoding="utf8")
    (stage/"MODEL_USAGE_NOTICE.txt").write_text(earlier + usage_notice(options), encoding="utf8")
    record.update(masked=True, masking=metadata(options), parent_signature=record["signature"],
                  sparse_hashes={n: digest(stage/"sparse/0"/n) for n in SPARSE_FILES})
    record["mask_hashes"] = {p.name: digest(p) for p in masks.glob("*.png")}
    record["signature"] = hashlib.sha256(json.dumps(
        [record["parent_signature"], record["masking"], record["mask_hashes"], record["sparse_hashes"]], sort_keys=True
    ).encode()).hexdigest()
    (stage/"feedforward.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
    out = destination(Path(settings["output_dir"]), src.name+"_masked", "", True)
    if cancel.is_set():
        raise InterruptedError()
    stage.rename(out)
    return out


def execute(settings, cancel, progress, stage):
    action = settings["mask_action"]
    if action == "preview":
        return _preview(settings, stage, cancel, progress)
    if action == "copy":
        work = stage / "copy"
        work.mkdir()
        return _copy_dataset(settings, work, cancel, progress)
    if action != "generate":
        raise ValueError("Unknown mask action.")
    root = Path(settings["output_dir"])
    frames = [root/"images"/name for name in settings["mask_frames"]]
    generate(frames, root/"masks", settings, cancel, progress, clip_ids=settings["mask_clips"])
    return root/"masks"
