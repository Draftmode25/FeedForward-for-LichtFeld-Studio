# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pixel transforms, strict adapter boundaries and official checkpoint resolution."""

from threading import Event
from pathlib import Path

import numpy as np
from PIL import Image

from . import MODELS, View


def image_size(path):
    with Image.open(path) as image:
        return image.size


def resize(sx, sy, dx=0, dy=0):
    # PIL/OpenCV sample at half-integer locations relative to pixel edges.
    return np.array([[sx, 0, dx + (sx - 1) / 2], [0, sy, dy + (sy - 1) / 2], [0.0, 0.0, 1.0]])


def array(x):
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def view(path, transform, pose, K, depth, confidence, grid, *, inverse=False, mask=None):
    camera = array(pose).astype(float)
    if camera.shape == (3, 4):
        camera = np.vstack((camera, [0, 0, 0, 1]))
    elif camera.shape == (4, 4) and np.allclose(camera[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        # LoopMap rebases poses with a float32 matrix inverse. Canonicalize
        # only roundoff in the homogeneous row, leaving R and t untouched.
        camera[3] = [0, 0, 0, 1]
    if inverse:
        camera = np.linalg.inv(camera)
    depth = array(depth).squeeze().astype(np.float32, copy=False)
    if depth.ndim != 2:
        raise ValueError(f"Invalid depth shape for {path.name}")
    h, w = depth.shape
    scale = resize(w / grid[0], h / grid[1])
    return View(
        path,
        path.name,
        image_size(path),
        scale @ transform,
        camera,
        scale @ array(K),
        depth,
        None if confidence is None else array(confidence).squeeze(),
        mask=mask,
    )


def checkpoint(settings):
    from ..model_access import Issue, cached, validate_local

    spec = MODELS[settings["backend"]]
    if settings.get("checkpoint"):
        try:
            return str(validate_local(spec, settings, Event()))
        except Issue as exc:
            raise ValueError(str(exc)) from None
    # The worker verified the pinned files before extraction. Adapters never
    # perform network requests or handle account credentials.
    path = cached(spec, spec.files[0])
    if not path:
        raise RuntimeError("Checkpoint unavailable. Check the model in Setup.")
    return str(path)
