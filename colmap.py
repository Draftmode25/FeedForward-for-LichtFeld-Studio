# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared pinhole export. All transforms act on integer pixel centers until COLMAP."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image

from .backends.geometry import image_size, resize

DEPTH_MARKER = ".lingbot_depth"  # Remains readable by older installations.
GEOMETRY_PRESETS = ("Balanced", "Nearby surfaces", "Distant surfaces")


def _rotation_to_quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Return normalized Hamilton quaternion in COLMAP qw,qx,qy,qz order."""
    m = rotation
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw, qx, qy, qz = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw, qx, qy, qz = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw, qx, qy, qz = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    return tuple(float(x) for x in q)


def _camera_up_level_rotation(records) -> np.ndarray:
    """Rotate estimated up to dataset -Y, which LichtFeld displays as +Y."""
    ups = []
    for record in records:
        pose = record.c2w
        up = -pose[:3, :3][:, 1]  # OpenCV camera coordinates are x-right, y-down, z-forward.
        length = float(np.linalg.norm(up))
        if np.isfinite(length) and length > 1e-8:
            ups.append(up / length)
    if not ups:
        raise ValueError("Cannot auto-level: backend did not return valid camera rotations.")

    up = np.median(np.stack(ups), axis=0)
    length = float(np.linalg.norm(up))
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("Cannot auto-level: camera up directions disagree too strongly.")
    up /= length
    target = np.asarray([0.0, -1.0, 0.0], dtype=np.float64)
    cosine = float(np.clip(np.dot(up, target), -1.0, 1.0))
    axis = np.cross(up, target)
    sine = float(np.linalg.norm(axis))
    if sine < 1e-10:
        if cosine >= 0:
            return np.eye(3, dtype=np.float64)
        return np.asarray([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    axis /= sine
    skew = np.asarray(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + skew * sine + (skew @ skew) * (1.0 - cosine)


def _sample_indices(indices: np.ndarray, limit: int) -> np.ndarray:
    if indices.size <= limit:
        return indices
    return indices[np.linspace(0, indices.size - 1, limit, dtype=np.int64)]


def _seed_indices(depth: np.ndarray, valid: np.ndarray, limit: int, preset: str) -> np.ndarray:
    indices = np.flatnonzero(valid)
    if preset == "Balanced" or indices.size <= limit:
        return _sample_indices(indices, limit)

    # Camera-Z depth has a scene-relative scale, so split each view at its
    # own median. Both groups use the same confidence threshold.
    depths = depth.ravel()[indices]
    preferred = depths <= np.median(depths)
    if preset == "Distant surfaces":
        preferred = ~preferred
    favored, other = indices[preferred], indices[~preferred]
    favored_limit = min(favored.size, max(math.ceil(2 * limit / 3), limit - other.size))
    return np.sort(
        np.concatenate(
            (
                _sample_indices(favored, favored_limit),
                _sample_indices(other, limit - favored_limit),
            )
        )
    )


def source_K(v):
    """Training intrinsics in OpenCV coordinates, prior to COLMAP half-pixel shift."""
    return np.linalg.solve(v.transform, v.K)


def validate_views(views, frames):
    if not frames or [v.path for v in views] != frames or len(set(frames)) != len(frames):
        raise ValueError("Missing, duplicate or out-of-order camera predictions.")
    for v in views:
        R = v.c2w[:3, :3]
        if (
            v.c2w.shape != (4, 4)
            or not np.isfinite(v.c2w).all()
            or not np.allclose(v.c2w[3], [0, 0, 0, 1])
            or not np.allclose(R.T @ R, np.eye(3), atol=0.002)
            or np.linalg.det(R) <= 0
        ):
            raise ValueError(f"Invalid camera pose for {v.path.name}")
        if v.size != image_size(v.path) or v.depth.ndim != 2:
            raise ValueError(f"Image or depth size mismatch for {v.path.name}")
        for matrix in (v.transform, v.K, source_K(v)):
            if (
                matrix.shape != (3, 3)
                or not np.isfinite(matrix).all()
                or min(matrix[0, 0], matrix[1, 1]) <= 0
                or not np.allclose(matrix[2], [0, 0, 1])
                or abs(matrix[0, 1]) + abs(matrix[1, 0]) > 1e-6
            ):
                raise ValueError(f"Invalid pinhole calibration for {v.path.name}")
        if v.confidence is not None and v.confidence.shape != v.depth.shape:
            raise ValueError(f"Depth and confidence shapes differ for {v.path.name}")


def _sample_grid(T, shape, target):
    """Map each target center through T to a nearest source sample."""
    h, w = shape
    x = np.floor(T[0, 0] * np.arange(target[0]) + T[0, 2] + 0.5).astype(int)
    y = np.floor(T[1, 1] * np.arange(target[1]) + T[1, 2] + 0.5).astype(int)
    inside = ((y >= 0) & (y < h))[:, None] & ((x >= 0) & (x < w))[None, :]
    return np.ix_(y.clip(0, h - 1), x.clip(0, w - 1)), inside


def write_depth(folder, v):
    w, h = v.size
    dh, dw = v.depth.shape
    scale = min(dw / w, dh / h, 1.0)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    if abs(size[0] * h / (size[1] * w) - 1) > 0.009:
        size = v.size
    grid, inside = _sample_grid(v.transform @ resize(w / size[0], h / size[1]), (dh, dw), size)
    valid = inside & v.mask[grid]
    if not valid.any():
        return 0
    folder.mkdir(exist_ok=True)
    canvas = np.where(valid, v.depth[grid], np.float32(0)).astype(np.float32)
    Image.fromarray(canvas).save(folder / (v.path.stem + ".tiff"), compression="tiff_adobe_deflate")
    return 1


def prepare_masks(views, s, metrics):
    count = total = 0
    low, high = math.inf, -math.inf
    for v in views:
        mask = np.isfinite(v.depth) & (v.depth > 0)
        if v.mask is not None:
            mask &= v.mask
        if v.confidence is not None:
            finite = np.isfinite(v.confidence)
            values = v.confidence[finite]
            if values.size:
                count += values.size
                total += float(values.sum(dtype=float))
                low, high = min(low, float(values.min())), max(high, float(values.max()))
            mask &= finite & (v.confidence >= s.get("conf_threshold", 0))
        if s.get("training_masks") or s.get("mask_dir"):
            training = s.get("training_masks")
            path = Path(training or s["mask_dir"]) / (v.path.stem + ".png")
            if not path.is_file():
                raise ValueError(f"Missing exclusion mask {path.name}. White excludes sky or moving objects.")
            with Image.open(path) as image:
                if image.size != v.size:
                    raise ValueError(f"Mask must match the training image size: {path.name}")
                grid, inside = _sample_grid(np.linalg.inv(v.transform), v.size[::-1], v.depth.shape[::-1])
                white = np.asarray(image.convert("L"))[grid] >= 128
                mask &= inside & (white if training else ~white)
        v.mask = mask
    metrics["confidence"] = dict(min=low, mean=total / count, max=high) if count else None


def check_support(points, others, minimum, tolerance, stats):
    """A closer surface occludes our sample. Only visible tests count as evidence."""
    tested = np.zeros(len(points), int)
    agree = np.zeros_like(tested)
    for other in others:
        local = (points - other.c2w[:3, 3]) @ other.c2w[:3, :3]
        ids = np.flatnonzero(local[:, 2] > 1e-8)
        proj = local[ids] @ other.K.T
        uv = proj[:, :2] / proj[:, 2:]
        h, w = other.depth.shape
        inside = (uv >= -0.5).all(1) & (uv < [w - 0.5, h - 0.5]).all(1)
        x, y = np.floor(uv[inside] + 0.5).astype(int).T
        ids = ids[inside]
        depth = other.depth[y, x]
        valid = other.mask[y, x]
        delta = local[ids, 2] - depth
        threshold = tolerance * depth
        visible = valid & (delta <= threshold)
        tested[ids[visible]] += 1
        agree[ids[visible & (np.abs(delta) <= threshold)]] += 1
        stats["occluded"] += int((valid & ~visible).sum())
    stats["tested"] += int(tested.sum())
    stats["agreed"] += int(agree.sum())
    stats["unverified"] += int((tested == 0).sum())
    # Never count invisible cameras against a sample. Require all available
    # tests when coverage is lower than requested, preserving unseen edges.
    return agree >= np.minimum(tested, minimum)


def camera_lines(i, v, level):
    K = source_K(v)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5
    w, h = v.size
    camera = f"{i} PINHOLE {w} {h} {fx:.12g} {fy:.12g} {cx:.12g} {cy:.12g}"
    R = v.c2w[:3, :3].T
    q = _rotation_to_quaternion(R @ level.T)
    t = -R @ v.c2w[:3, 3]
    pose = " ".join(f"{x:.14g}" for x in (*q, *t))
    return camera, f"{i} {pose} {i} {v.path.name}"


def _downsample(xyz, rgb, settings):
    voxel = settings.get("voxel", 0)
    if voxel:
        _, keep = np.unique(np.floor(xyz / voxel), axis=0, return_index=True)
        keep.sort()
        xyz, rgb = xyz[keep], rgb[keep]
    if settings.get("outliers") and len(xyz) > 12:
        from scipy.spatial import cKDTree

        dist = cKDTree(xyz).query(xyz, k=9)[0][:, 1:].mean(1)
        median = np.median(dist)
        keep = dist <= median + 4.5 * np.median(np.abs(dist - median))
        xyz, rgb = xyz[keep], rgb[keep]
    indices = _sample_indices(np.arange(len(xyz)), settings["point_budget"])
    return xyz[indices], rgb[indices]


def export_colmap(output, result, settings, cancel, progress, metrics):
    views = result.views
    prepare_masks(views, settings, metrics)
    group_size = settings.get("pano_views_per_frame", 1)
    rig_views = views
    level_views = views
    if group_size > 1:
        from .panorama import image_groups

        rig_views, level_views = [], []
        for group, is_rig in image_groups([v.path for v in views], settings, group_size):
            frames = views[group]
            if is_rig:
                rig_views.extend(frames)
                level_views.extend(frames[:settings["pano_count"]])
            else:
                level_views.extend(frames)
    if (settings.get("panorama") and settings.get("pano_rig")
            and group_size > settings["pano_count"] and "pole_depth_alignment" not in metrics):
        from .panorama import align_pole_depths

        progress(0.86, "Checking 360 sky and ground depths against overlapping side views")
        metrics["pole_depth_alignment"] = align_pole_depths(rig_views, group_size, cancel, sides=settings["pano_count"])
    # Sky and ground cameras have horizontal image-up axes. Level from side views only.
    level = _camera_up_level_rotation(level_views) if settings.get("auto_level", True) else np.eye(3)
    budget = settings["point_budget"]
    support = settings.get("support", 0)
    mixed_support = support and "panorama_clips" in settings
    if mixed_support:
        from .panorama import VIDEO_FRAME_NAME

        clip_ids = [int(VIDEO_FRAME_NAME.fullmatch(v.path.name)[1]) for v in views]
        pano_clips = set(settings["panorama_clips"])
    stride = settings.get("stride", 1)
    limit = math.ceil(budget / len(views)) * (3 if support or settings.get("voxel") else 1)
    stats = dict(tested=0, agreed=0, occluded=0, unverified=0)
    sparse = output / "sparse/0"
    sparse.mkdir(parents=True)
    depths = output / "depths"
    cameras, images, points, colors = [], [], [], []
    depth_count = 0
    for i, v in enumerate(views):
        if cancel.is_set():
            raise InterruptedError()
        progress(0.86 + 0.1 * i / len(views), f"Exporting camera {i + 1}/{len(views)}")
        camera, image = camera_lines(i + 1, v, level)
        cameras.append(camera)
        images.extend([image, ""])
        if settings.get("write_depth_maps", True):
            depth_count += write_depth(depths, v)
        sampled = v.mask
        if stride > 1:
            sampled = np.zeros_like(v.mask)
            sampled[::stride, ::stride] = v.mask[::stride, ::stride]
        indices = _seed_indices(v.depth, sampled, limit, settings.get("geometry_preset", "Balanced"))
        if not indices.size:
            continue
        y, x = np.unravel_index(indices, v.depth.shape)
        pixels = np.column_stack((x, y, np.ones(len(x))))
        rays = pixels @ np.linalg.inv(v.K).T
        world = (rays * v.depth[y, x, None]) @ v.c2w[:3, :3].T + v.c2w[:3, 3]
        original = pixels @ np.linalg.inv(v.transform).T
        keep = (original[:, :2] >= -0.5).all(1) & (original[:, :2] < np.array(v.size) - 0.5).all(1)
        if support:
            # Compare the same direction across frames, including ground against ground.
            step = group_size if not mixed_support or clip_ids[i] in pano_clips else 1
            neighbors = [views[j] for d in (-2, -1, 1, 2)
                         if 0 <= (j := i + d * step) < len(views)
                         and (not mixed_support or clip_ids[j] == clip_ids[i])]
            keep &= check_support(world, neighbors, support, settings.get("tolerance", 0.05), stats)
        if not keep.any():
            continue
        if v.rgb is None:
            u, t = np.floor(original[keep, :2] + 0.5).astype(int).T
            with Image.open(v.path) as image:
                rgb = np.asarray(image.convert("RGB"))[t, u]
        else:
            rgb = v.rgb[y[keep], x[keep]]
        points.append(world[keep] @ level.T)
        colors.append(rgb)
    if not points:
        raise ValueError("No valid points. Check confidence, masks, view overlap and depth tolerance.")
    xyz, rgb = _downsample(np.concatenate(points), np.concatenate(colors), settings)
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Invalid or empty point cloud after filtering.")
    if depth_count:
        (depths / DEPTH_MARKER).write_text("float32 camera-Z depth in reconstruction units\n")
    (sparse / "cameras.txt").write_text("\n".join(cameras) + "\n")
    (sparse / "images.txt").write_text("\n".join(images) + "\n")
    with (sparse / "points3D.txt").open("w") as f:
        for j, ((x, y, z), (r, g, b)) in enumerate(zip(xyz, rgb), 1):
            f.write(f"{j} {x:.10g} {y:.10g} {z:.10g} {r} {g} {b} 0\n")
    stats["agreement"] = stats["agreed"] / stats["tested"] if stats["tested"] else None
    metrics.update(points=len(xyz), depth_maps=depth_count, consistency=stats if support else None)
