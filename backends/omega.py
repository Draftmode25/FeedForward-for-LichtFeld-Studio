# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Official general-purpose 1B-512 checkpoint and W2C decoder."""

from . import Result
from .geometry import checkpoint, image_size, resize, view


def check_imports():
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images


def reconstruct(frames, settings, cancel, progress):
    import torch
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    progress(0.22, "Loading VGGT-Omega 1B-512")
    path = checkpoint(settings)
    if cancel.is_set():
        raise InterruptedError()
    accelerated = settings.get("fastforks", False)
    if not accelerated:
        model = VGGTOmega(autocast=settings["autocast"])
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
        model.cuda().eval()
    # Load individually to record exact unpadded grid sizes. Center-padding
    # matches upstream, and padded pixels never seed geometry or depth loss.
    tensors = [
        load_and_preprocess_images(
            [str(p)], mode=settings["resize_mode"], image_resolution=settings["resolution"]
        )[0]
        for p in frames
    ]
    h = max(t.shape[-2] for t in tensors)
    w = max(t.shape[-1] for t in tensors)
    transforms = []
    batch = torch.ones((len(frames), 3, h, w))
    for i, (p, image) in enumerate(zip(frames, tensors)):
        if cancel.is_set():
            raise InterruptedError()
        sw, sh = image_size(p)
        cw, ch = min(sw, 2 * sh), min(sh, 2 * sw)
        th, tw = image.shape[-2:]
        x, y = (w - tw) // 2, (h - th) // 2
        batch[i, :, y : y + th, x : x + tw] = image
        T = resize(tw / cw, th / ch, x - ((sw - cw) // 2) * tw / cw, y - ((sh - ch) // 2) * th / ch)
        transforms.append((T, x, y, tw, th))
    del tensors
    diagnostics = {"grid": [w, h]}
    if accelerated:
        from .accelerator import predict
        values, details = predict(batch, path, settings, cancel, progress)
        diagnostics.update(details)
    else:
        progress(0.35, f"Running one global pass on {len(frames)} images at {w} x {h}")
        with torch.inference_mode():
            pred = model(batch.cuda())
            poses, K = encoding_to_camera(pred["pose_enc"], (h, w))
            values = poses[0], K[0], pred["depth"][0], pred["depth_conf"][0]
    views = []
    for p, (T, x, y, tw, th), pose, k, d, conf in zip(
        frames, transforms, *values, strict=True
    ):
        v = view(p, T, pose, k, d, conf, (w, h), inverse=not accelerated)
        v.depth[:y] = v.depth[y + th :] = 0
        v.depth[:, :x] = v.depth[:, x + tw :] = 0
        views.append(v)
    return Result(views, diagnostics)
