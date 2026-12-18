# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Conservative, optional COLMAP pose adjustment using measured image tracks."""

from collections import defaultdict, Counter
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .colmap import camera_lines, source_K


def _features(view):
    gray = cv2.imread(str(view.path), cv2.IMREAD_GRAYSCALE)
    w, h = view.size
    scale = min(1.0, 1200 / max(view.size))
    gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    keypoints, desc = cv2.SIFT_create(nfeatures=1800).detectAndCompute(gray, None)
    xy = np.array([k.pt for k in keypoints], dtype=float).reshape(-1, 2)
    xy = (xy + 0.5) * np.array([w / gray.shape[1], h / gray.shape[0]]) - 0.5
    return xy, desc


def _matches(a, b):
    if min(len(a[0]), len(b[0])) < 12:
        return []
    matcher = cv2.BFMatcher()

    def ratio(x, y):
        return {
            (m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(x, y, k=2) if m.distance < 0.75 * n.distance
        }

    pairs = sorted(ratio(a[1], b[1]) & {(j, i) for i, j in ratio(b[1], a[1])})
    if len(pairs) < 12:
        return []
    x, y = np.array(pairs).T
    _, mask = cv2.findFundamentalMat(a[0][x], b[0][y], cv2.FM_RANSAC, 2.0, 0.999)
    return [] if mask is None else [pair for pair, good in zip(pairs, mask.ravel()) if good]


def _triangulate(track, features, projections, views):
    track = sorted(track)
    indices = [i for i, _ in track]
    if len(set(indices)) < 3 or len(set(indices)) != len(indices):
        return
    xy = np.array([features[i][0][k] for i, k in track])
    P = projections[indices]
    rows = xy[:, :, None] * P[:, 2:3] - P[:, :2]
    x = np.linalg.svd(rows.reshape(-1, 4), full_matrices=False)[2][-1]
    if abs(x[3]) < 1.0e-10:
        return
    point = x / x[3]
    proj = P @ point
    if (proj[:, 2] <= 0).any():
        return
    errors = np.linalg.norm(proj[:, :2] / proj[:, 2:] - xy, axis=1)
    if errors.max() > 8:
        return
    rays = point[:3] - np.array([views[i].c2w[:3, 3] for i in indices])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    if (rays @ rays[0]).min() > np.cos(np.deg2rad(1)):
        return
    return point[:3], list(zip(indices, xy))


def _tracks(views, cancel, progress):
    features, parent = [], {}

    def find(node):
        while node != parent.setdefault(node, node):
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for i, view in enumerate(views):
        if cancel.is_set():
            raise InterruptedError()
        progress(0.83 + 0.02 * i / len(views), f"Matching SIFT features {i + 1}/{len(views)}")
        features.append(_features(view))
        for j in range(max(0, i - 2), i):
            for a, b in _matches(features[j], features[i]):
                parent[find((j, a))] = find((i, b))
        if i >= 2:
            features[i - 2] = (features[i - 2][0], None)
    groups = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)
    projections = np.stack([source_K(v) @ np.linalg.inv(v.c2w)[:3] for v in views])
    tracks = []
    for group in groups.values():
        if len(group) >= 3:
            result = _triangulate(group, features, projections, views)
            if result:
                tracks.append(result)
    return tracks


def _write_tracks(root, tracks, views):
    observations = defaultdict(list)
    points = []
    for pid, (xyz, obs) in enumerate(tracks, 1):
        refs = []
        for i, xy in obs:
            refs.append(f"{i + 1} {len(observations[i])}")
            x, y = xy + 0.5
            observations[i].append(f"{x} {y} {pid}")
        points.append(f"{pid} " + " ".join(map(str, xyz)) + " 128 128 128 0 " + " ".join(refs))
    cameras, images = [], []
    for i, view in enumerate(views):
        camera, image = camera_lines(i + 1, view, np.eye(3))
        cameras.append(camera)
        images.extend((image, " ".join(observations[i])))
    for name, rows in (("cameras", cameras), ("images", images), ("points3D", points)):
        (root / f"{name}.txt").write_text("\n".join(rows) + "\n")


def _solve(views, tracks):
    import pycolmap as pc

    with tempfile.TemporaryDirectory() as d:
        _write_tracks(Path(d), tracks, views)
        rec = pc.Reconstruction(d)
    rec.update_point_3d_errors()
    before = rec.compute_mean_reprojection_error()
    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = opts.refine_principal_point = opts.refine_extra_params = False
    opts.refine_sensor_from_rig = opts.print_summary = False
    opts.loss_function_type = pc.LossFunctionType.CAUCHY
    opts.loss_function_scale = 2.0
    opts.solver_options.max_num_iterations = 30
    config = pc.BundleAdjustmentConfig()
    centers = np.stack([v.c2w[:3, 3] for v in views])
    anchor = int(np.argmax(np.linalg.norm(centers - centers[0], axis=1)))
    for i in range(len(views)):
        config.add_image(i + 1)
        config.set_constant_cam_intrinsics(i + 1)
        if i in (0, anchor):
            config.set_constant_rig_from_world_pose(rec.image(i + 1).frame_id)
    summary = pc.create_default_bundle_adjuster(opts, config, rec).solve()
    rec.update_point_3d_errors()
    after = rec.compute_mean_reprojection_error()
    poses = [
        np.vstack([rec.image(i + 1).cam_from_world().inverse().matrix(), [0, 0, 0, 1]])
        for i in range(len(views))
    ]
    info = dict(tracks=len(tracks), before_px=before, after_px=after, applied=False)
    step = np.median(np.linalg.norm(np.diff(centers, axis=0), axis=1))
    reliable = summary.IsSolutionUsable() and 0 <= after < before
    for v, pose in zip(views, poses):
        rotation = pose[:3, :3].T @ v.c2w[:3, :3]
        reliable &= bool(
            np.trace(rotation) > 1 + 2 * np.cos(np.deg2rad(3))
            and np.linalg.norm(pose[:3, 3] - v.c2w[:3, 3]) < max(0.5 * step, 1e-8)
        )
    if reliable:
        for v, pose in zip(views, poses):
            v.c2w, v.world = pose, None  # Export unprojects all depths with these new poses.
        info["applied"] = True
    else:
        info["reason"] = "Solution failed the reprojection or pose-change checks"
    return info


def refine(views, cancel, progress):
    tracks = _tracks(views, cancel, progress)
    counts = Counter(i for _, obs in tracks for i, _ in obs)
    # Avoid underdetermined components. Each additional camera must connect
    # to an already anchored region with at least eight independent tracks.
    connected = {0}
    while len(connected) < len(views):
        shared = Counter()
        for _, obs in tracks:
            if any(i in connected for i, _ in obs):
                shared.update(i for i, _ in obs if i not in connected)
        new = {i for i, n in shared.items() if n >= 8}
        if not new or min((counts[i] for i in range(len(views))), default=0) < 12:
            return dict(applied=False, tracks=len(tracks), reason="Insufficient connected three-view tracks")
        connected.update(new)
    if cancel.is_set():
        raise InterruptedError()
    progress(0.855, f"Adjusting poses with {len(tracks)} verified tracks")
    return _solve(views, tracks)
