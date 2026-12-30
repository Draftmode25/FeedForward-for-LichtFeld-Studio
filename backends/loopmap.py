# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Iterative reconstruction. Only states from the same mapper can be resumed."""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

from ..compute import namespace
from . import Result
from .geometry import checkpoint, view, array


def check_imports():
    from loopmap import (
        AcceleratedInference,
        AdaptiveStoppingConfig,
        LoopMapper,
        MemoryEfficientInference,
        load_image_sequence,
    )


def _configure_compiler():
    """Point Triton's bundled TinyCC at LichtFeld's vcpkg Python, in this worker only."""
    if os.name != "nt":
        return
    home = Path(sys.base_prefix)
    if home.parent.name.lower() != "tools" or home.name.lower() != "python3":
        return
    root = home.parent.parent
    major, minor = sys.version_info[:2]
    for var, path in (
        ("C_INCLUDE_PATH", root / "include" / f"python{major}.{minor}" / "Python.h"),
        ("LIBRARY_PATH", root / "lib" / f"python{major}{minor}.lib"),
    ):
        if path.is_file():
            previous = os.environ.get(var)
            os.environ[var] = str(path.parent) + (os.pathsep + previous if previous else "")


def _memory_options(settings, memory_type):
    target = settings.get("_target", "cuda")
    if not settings["efficient"]:
        return "off"
    tokens = settings["chunk_tokens"]
    if settings.get("accelerate") == "low_vram":
        tokens = min(tokens, memory_type.from_preset("low_vram").chunk_tokens)
    return memory_type(
        chunk_tokens=tokens,
        host_offload_above_patches=0 if settings["offload"] and target not in ("cpu", "mps", "mlx") else None,
        quantize_weights=target != "cpu" and settings.get("accelerate", "auto") != "off",
    )


@contextmanager
def _pass_progress(mapper, steps, count, cancel, progress):
    """Observe the pinned PyTorch model's pass boundaries without splitting its adaptive loop."""
    model = getattr(mapper, "model", None)
    refine = getattr(model, "refine_latent_once", None)
    decode = getattr(model, "decode_refinement", None)
    if not callable(refine) or not callable(decode):
        # MLX and other implementations may expose only the outer loop.
        yield
        return
    current = 0

    def refine_pass(*args, **kwargs):
        nonlocal current
        if cancel.is_set():
            raise InterruptedError()
        current += 1
        progress(0.35 + 0.40 * (current - 1) / steps,
                 f"LoopMap pass {current} of up to {steps} on {count:,} views")
        return refine(*args, **kwargs)

    def decode_pass(*args, **kwargs):
        if cancel.is_set():
            raise InterruptedError()
        progress(0.76, f"LoopMap decoding cameras and depth after pass {current}")
        return decode(*args, **kwargs)

    # Only this worker's mapper instance is instrumented. Restore even on cancellation.
    previous = {}
    try:
        for name, wrapper in (("refine_latent_once", refine_pass), ("decode_refinement", decode_pass)):
            previous[name] = vars(model).get(name)
            setattr(model, name, wrapper)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                vars(model).pop(name, None)
            else:
                setattr(model, name, value)


def _mixed_sequence(frames, size, cancel):
    """Fit mixed clips or square panorama faces to the original bicubic canvas."""
    import numpy as np
    import torch
    from PIL import Image
    from .geometry import resize

    images = torch.zeros((len(frames), 3, size, size), dtype=torch.float32)
    transforms = []
    for i, path in enumerate(frames):
        if cancel.is_set():
            raise InterruptedError()
        with Image.open(path) as source:
            w, h = source.size
            scale = size / max(w, h)
            width, height = max(1, round(w * scale)), max(1, round(h * scale))
            x, y = (size - width) // 2, (size - height) // 2
            image = source.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
            rgb = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1)
            images[i, :, y:y+height, x:x+width] = rgb / 255.0
            transforms.append((resize(width / w, height / h, x, y), (size, size)))
    return images, transforms


def _prepare_sequence(frames, settings, cancel):
    size = settings["resolution"]
    points = settings.get("loopmap_principal_points")
    if settings.get("panorama") or "panorama_clips" in settings:
        if points is not None:
            raise ValueError("LoopMap principal points apply only to regular videos and image folders.")
        # The projected faces are already calibrated squares. Preserve their
        # full field of view and the mixed path's padding, even on downscale.
        images, transforms = _mixed_sequence(frames, size, cancel)
        return images, transforms, {"preprocessing": "square_bicubic"}

    from loopmap import load_image_sequence

    # FeedForward has already oriented the training JPEGs. Any supplied
    # principal points refer to these selected images, in their final order.
    sequence = load_image_sequence(
        frames, long_side=size, resize_policy="crop", apply_exif=True, principal_points=points
    )
    transforms, crops = [], []
    for path, meta in zip(frames, sequence.transforms, strict=True):
        if meta.path != path:
            raise ValueError("LoopMap frame ordering changed.")
        # Keep the translation as well as the scale. The exported JPEG is
        # uncropped, so COLMAP and depth export need this complete transform.
        transforms.append((meta.source_to_inference, meta.inference_hw[::-1]))
        crops.append(meta.crop_box_xyxy)
    return sequence.images, transforms, dict(
        preprocessing="aspect_crop", crop_boxes_xyxy=crops, principal_points_supplied=points is not None
    )


def reconstruct(frames, settings, cancel, progress):
    target = settings["_target"]
    if target == "cuda":
        _configure_compiler()
    import torch
    from loopmap import AdaptiveStoppingConfig, LoopMapper, MemoryEfficientInference

    progress(0.22, "Loading the LoopMap checkpoint")
    ckpt = checkpoint(settings)
    if not settings.get("fastforks"):
        mapper = LoopMapper.from_checkpoint(
            ckpt,
            device=namespace(target),
            accelerate=settings.get("accelerate", "auto"),
            memory_efficient=_memory_options(settings, MemoryEfficientInference),
        )
    progress(0.27, f"LoopMap preparing {len(frames):,} input views")
    mixed = "panorama_clips" in settings
    images, transforms, preprocessing = _prepare_sequence(frames, settings, cancel)
    if cancel.is_set():
        raise InterruptedError()
    if settings.get("fastforks"):
        from .accelerator import predict
        values, diagnostics = predict(images, ckpt, settings, cancel, progress)
        diagnostics.update(preprocessing)
        poses, K, depths, _ = values
        # Export backprojects from camera-Z depth in the same way as Omega.
        return _views(frames, transforms, mixed, poses, K, depths, [None] * len(frames), diagnostics)
    accel = mapper.accelerated_inference
    memory = mapper.memory_efficient_inference
    mode = accel.preset if accel else "off"
    engine = "mlx" if target == "mlx" else (accel.backend if accel else "pytorch")
    label = f"{target} / {engine} ({mode})"
    steps = settings["steps"]
    stop = (
        AdaptiveStoppingConfig(cutoff=settings["cutoff"], max_steps=steps)
        if settings["adaptive_stop"]
        else False
    )
    progress(0.32, f"LoopMap {label}: processing {len(frames):,} views, up to {steps} passes")
    with torch.inference_mode(), _pass_progress(mapper, steps, len(frames), cancel, progress):
        run = mapper.loop(images, max_steps=steps, adaptive_stopping=stop)
    result = run.stop_result
    if result is None:
        raise RuntimeError("LoopMap did not decode a stopping pass.")
    progress(0.81, f"LoopMap completed {run.executed_steps} passes")
    diagnostics = dict(
        **preprocessing,
        passes=run.executed_steps,
        stop_step=run.stop_step,
        acceleration=mode,
        engine=engine,
        device=target,
        quantized_weights=bool(memory and memory.quantize_weights),
        chunk_tokens=memory.chunk_tokens if memory else None,
    )
    return _views(frames, transforms, mixed, result.camera_to_world, result.intrinsics,
                  result.depth, result.points, diagnostics)


def _views(frames, transforms, mixed, poses, intrinsics, depths, points, diagnostics):
    views = []
    for path, (transform, grid), pose, K, d, xyz in zip(
        frames, transforms, poses, intrinsics, depths, points, strict=True
    ):
        v = view(path, transform, pose, K, d, None, grid)
        if mixed:
            import numpy as np
            from ..colmap import _sample_grid

            _, v.mask = _sample_grid(np.linalg.inv(v.transform), v.size[::-1], v.depth.shape[::-1])
        if xyz is not None:
            v.world = array(xyz)
        views.append(v)
    return Result(views, diagnostics)
