# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Stitched panorama projection and optional common-center camera fitting."""

import re
from math import cos, radians, sin, tan


DEFAULTS = dict(pano_count=6, pano_top=1, pano_bottom=1, pano_fov=90.0, pano_pitch=0.0, pano_size=512, pano_rig=True)
# A 90° square at the pole can miss the gaps between the six side cameras.
POLE_FOV = 110.0
DEPTH_ALIGNMENT_VERSION = 1
VIDEO_FRAME_NAME = re.compile(r"video_(\d{3,})_frame_\d{6,}(?:_view_(\d{2}))?\.jpg")


def image_groups(paths, options, count):
    """Yield ordered slices and identify the slices that belong to a 360 rig."""
    if "panorama_clips" not in options:
        for start in range(0, len(paths), count):
            yield slice(start, start + count), bool(options.get("panorama"))
        return
    panoramic_clips = set(options["panorama_clips"])
    start = 0
    while start < len(paths):
        match = VIDEO_FRAME_NAME.fullmatch(paths[start].name)
        if not match:
            raise ValueError("Invalid mixed video frame name.")
        panoramic = int(match[1]) in panoramic_clips
        end = start + (count if panoramic else 1)
        stem = paths[start].stem.rsplit("_view_", 1)[0]
        if panoramic:
            expected = [f"{stem}_view_{i:02d}.jpg" for i in range(1, count + 1)]
            if [p.name for p in paths[start:end]] != expected:
                raise ValueError("Incomplete 360 camera group in mixed videos.")
        elif match[2]:
            raise ValueError("Unexpected 360 view in a regular video.")
        yield slice(start, end), panoramic
        start = end


def _pole_overlap(side, pole):
    """Log scale samples from corresponding valid rays of a common-center rig."""
    import numpy as np

    h, w = side.depth.shape
    step = max(1, max(h, w) // 96)
    y, x = np.mgrid[step//2:h:step, step//2:w:step]
    valid = side.mask[y, x]
    x, y = x[valid], y[valid]
    rays = np.linalg.solve(side.K, np.stack((x, y, np.ones_like(x))))
    # Depth is camera Z, not Euclidean range. Rotate before comparing it.
    local = pole.c2w[:3, :3].T @ side.c2w[:3, :3] @ rays
    u, v, z = pole.K @ local
    ph, pw = pole.depth.shape
    inside = (z > 1e-6) & (u >= 0) & (v >= 0) & (u <= (pw-1)*z) & (v <= (ph-1)*z)
    a = np.rint(u[inside] / z[inside]).astype(int)
    b = np.rint(v[inside] / z[inside]).astype(int)
    keep = pole.mask[b, a]
    expected = side.depth[y[inside], x[inside]] * local[2, inside]
    return np.log(expected[keep] / pole.depth[b[keep], a[keep]])


def align_pole_depths(views, count, cancel, *, sides):
    """Match each pole to its own frame's side views, leaving uncertain depths alone."""
    import numpy as np

    reports = []
    for start in range(0, len(views), count):
        if cancel.is_set():
            raise InterruptedError()
        group = views[start:start+count]
        for pole in group[sides:]:
            samples = [_pole_overlap(side, pole) for side in group[:sides]]
            samples = [s for s in samples if len(s) >= 32]
            info = dict(image=pole.path.name, side_views=len(samples), scale=1.0)
            reports.append(info)
            if len(samples) < 2:
                continue
            # Give each direction an equal vote even if one wall dominates the overlap.
            votes = np.array([np.median(s) for s in samples])
            shift = float(np.median(votes))
            ratios = np.concatenate(samples)
            before = float(np.median(np.abs(ratios)))
            after = float(np.median(np.abs(ratios - shift)))
            info.update(samples=len(ratios), median_abs_log_error=before)
            # Reject extreme scales, inconsistent directions and marginal improvements.
            if (abs(shift) > np.log(2) or abs(shift) < 0.01 or after > 0.05
                    or after >= before * 0.75 or np.count_nonzero(abs(votes-shift) < 0.05) <= len(votes)//2):
                continue
            scale = float(np.exp(shift))
            pole.depth = pole.depth * scale
            pole.world = None
            info.update(scale=scale, corrected_median_abs_log_error=after)
    return dict(version=DEPTH_ALIGNMENT_VERSION, views=reports)


def view_count(options):
    return sum(options.get(k, DEFAULTS[k]) for k in ("pano_count", "pano_top", "pano_bottom"))


def view_layout(count, fov, pitch, top=1, bottom=1):
    """Ordered (yaw, pitch, field of view) for projection, rig fitting and export."""
    layout = [(360 * i / count, pitch, fov) for i in range(count)]
    for number, sign in ((top, 1), (bottom, -1)):
        # Multiple views at exactly 90 degrees would only roll the same image.
        tilt = sign * (90. if number == 1 else 60.)
        layout.extend((360 * i / number, tilt, POLE_FOV) for i in range(number))
    return layout


def validate_panorama(settings):
    if settings.get("input_is_images"):
        raise ValueError("360 video needs a stitched equirectangular video.")
    for key, low, high in (("pano_count", 2, 24), ("pano_top", 0, 6), ("pano_bottom", 0, 6),
                           ("pano_size", 64, 2048),
                           ("pano_fov", 10, 170), ("pano_pitch", -90, 90)):
        value = settings.get(key, DEFAULTS[key])
        if (key in ("pano_count", "pano_top", "pano_bottom", "pano_size") and type(value) is not int) or not low <= value <= high:
            raise ValueError(f"Choose a 360 {key[5:]} between {low} and {high}.")


def calibration(size, fov):
    import numpy as np

    focal = size / (2 * tan(radians(fov) / 2))
    center = (size - 1) / 2
    return np.array([[focal, 0., center], [0., focal, center], [0., 0., 1.]])


def orientation(yaw, pitch):
    """View to rig, OpenCV right/down/forward. Positive yaw looks right, pitch looks up."""
    import numpy as np

    y, p = radians(yaw), radians(pitch)
    return np.array([[cos(y), 0, sin(y)], [0, 1, 0], [-sin(y), 0, cos(y)]]) @ np.array(
        [[1, 0, 0], [0, cos(p), -sin(p)], [0, sin(p), cos(p)]]
    )


def _projection_grid(height, size, fov, pitch):
    import numpy as np

    axis = (np.arange(size, dtype=np.float32) - (size - 1) / 2) / float(calibration(size, fov)[0, 0])
    x, y = np.meshgrid(axis, axis)
    p = radians(pitch)
    down = cos(p) * y - sin(p)
    forward = sin(p) * y + cos(p)
    longitude = np.arctan2(x, forward) / (2 * np.pi) + 0.5
    latitude = np.arctan2(down, np.hypot(x, forward)) / np.pi + 0.5
    # BORDER_WRAP handles the longitude seam. Clamp latitude to the pole rows.
    map_y = np.clip(latitude * height - 0.5, 0, height - 1).astype(np.float32)
    return longitude, map_y


def projection_maps(width, height, size, fov, pitch, count, top=1, bottom=1):
    import numpy as np

    maps = []
    grids = {}
    for yaw, tilt, angle in view_layout(count, fov, pitch, top, bottom):
        if (tilt, angle) not in grids:
            grids[tilt, angle] = _projection_grid(height, size, angle, tilt)
        longitude, map_y = grids[tilt, angle]
        map_x = ((longitude + yaw / 360) % 1 * width - 0.5).astype(np.float32)
        maps.append((map_x, map_y))
    return maps


def split_frames(frames, ids, clips, output, options, cancel, progress):
    import cv2
    import numpy as np

    output.mkdir()
    count = options["pano_count"]
    maps = {}
    warned_clips = set()
    paths, sources = [], []
    per_clip = {}
    panoramic_clips = options.get("panorama_clips")
    for n, (path, source, clip) in enumerate(zip(frames, ids, clips, strict=True)):
        if cancel.is_set():
            raise InterruptedError()
        per_clip[clip] = per_clip.get(clip, 0) + 1
        stem = f"video_{clip:03d}_frame_{per_clip[clip]:06d}"
        if panoramic_clips is not None and clip not in panoramic_clips:
            target = output / f"{stem}.jpg"
            path.rename(target)
            paths.append(target)
            sources.append(source)
            progress(0.16 + 0.04 * (n + 1) / len(frames), f"Preparing source frame {n + 1}/{len(frames)}")
            continue
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode panorama {path.name}")
        height, width = image.shape[:2]
        if width != height * 2 and clip not in warned_clips:
            warned_clips.add(clip)
            progress(0.16 + 0.04 * n / len(frames),
                     f"Warning: clip {clip} is {width} x {height}. Expected a 2:1 panorama.")
        if (width, height) not in maps:
            maps[width, height] = projection_maps(width, height, options["pano_size"],
                                                  options["pano_fov"], options["pano_pitch"], count,
                                                  options.get("pano_top", 1), options.get("pano_bottom", 1))
        for index, (mx, my) in enumerate(maps[width, height], 1):
            if cancel.is_set():
                raise InterruptedError()
            tile = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            target = output / f"{stem}_view_{index:02d}.jpg"
            ok, encoded = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError(f"Failed to encode {target.name}")
            encoded.tofile(target)
            paths.append(target)
            sources.append(f"{source}#view={index}")
        progress(0.16 + 0.04 * (n + 1) / len(frames), f"Preparing source frame {n + 1}/{len(frames)}")
    return paths, sources


def fit_rig(views, options, cancel, progress):
    import numpy as np
    from .colmap import source_K

    layout = view_layout(options["pano_count"], options["pano_fov"], options["pano_pitch"],
                         options.get("pano_top", 1), options.get("pano_bottom", 1))
    count = len(layout)
    if not views or len(views) % count:
        raise ValueError("Incomplete 360 camera group.")
    relative = np.stack([orientation(yaw, pitch) for yaw, pitch, _ in layout])
    known = np.stack([calibration(options["pano_size"], fov) for _, _, fov in layout])
    # All diagnostics use the original training-image pixel grid before correction.
    predicted = np.stack([source_K(v) for v in views])
    delta = (predicted.reshape(-1, count, 3, 3) - known).reshape(-1, 3, 3)
    errors = delta[:, [0, 1, 0, 1], [0, 1, 2, 2]]
    mean = np.abs(errors).mean(axis=0)
    progress(0.856, f"360 calibration mean absolute error in pixels: fx {mean[0]:.2f}, fy {mean[1]:.2f}, "
             f"cx {mean[2]:.2f}, cy {mean[3]:.2f}")
    groups = []
    for start in range(0, len(views), count):
        if cancel.is_set():
            raise InterruptedError()
        group = views[start:start + count]
        poses = np.stack([v.c2w for v in group])
        centers = poses[:, :3, 3]
        center = centers.mean(axis=0)
        rotations = poses[:, :3, :3] @ relative.transpose(0, 2, 1)
        u, _, vt = np.linalg.svd(rotations.mean(axis=0))
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        rotation = u @ vt
        trace = np.trace(rotations @ rotation.T, axis1=1, axis2=2)
        angles = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
        groups.append(dict(frame=group[0].path.stem.rsplit("_view_", 1)[0],
                           center_rms=float(np.sqrt(np.mean(np.sum((centers - center) ** 2, axis=1)))),
                           rotation_rms_deg=float(np.sqrt(np.mean(angles ** 2))),
                           intrinsics_delta_px=errors[start:start + count].tolist()))
        if options["pano_rig"]:
            for v, offset, intrinsic in zip(group, relative, known, strict=True):
                v.c2w = np.eye(4)
                v.c2w[:3, :3] = rotation @ offset
                v.c2w[:3, 3] = center
                v.K = v.transform @ intrinsic
                # Keep the pixel-aligned camera-Z depths. Export unprojects them
                # with the corrected intrinsics and pose, as for COLMAP refinement.
                v.world = None
    cameras = [dict(view=i, yaw_deg=yaw, pitch_deg=pitch, fov_deg=fov, known_K_px=k.tolist())
               for i, ((yaw, pitch, fov), k) in enumerate(zip(layout, known, strict=True), 1)]
    return dict(applied=options["pano_rig"], known_K_px=known[0].tolist(), cameras=cameras,
                intrinsics_order=["fx", "fy", "cx", "cy"], mean_abs_error_px=mean.tolist(),
                before_correction=groups)
