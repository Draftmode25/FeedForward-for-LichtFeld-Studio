# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Iterative reconstruction. Only states from the same mapper can be resumed."""

import os
import sys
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


def reconstruct(frames, settings, cancel, progress):
    target = settings["_target"]
    if target == "cuda":
        _configure_compiler()
    import torch
    from loopmap import AdaptiveStoppingConfig, LoopMapper, MemoryEfficientInference, load_image_sequence

    progress(0.22, "Loading the LoopMap checkpoint")
    requested = settings.get("accelerate", "auto")
    mapper = LoopMapper.from_checkpoint(
        checkpoint(settings),
        device=namespace(target),
        accelerate=requested,
        memory_efficient=_memory_options(settings, MemoryEfficientInference),
    )
    accel = mapper.accelerated_inference
    memory = mapper.memory_efficient_inference
    mode = accel.preset if accel else "off"
    engine = "mlx" if target == "mlx" else (accel.backend if accel else "pytorch")
    label = f"{target} / {engine} ({mode})"
    sequence = load_image_sequence(frames, long_side=settings["resolution"])
    if cancel.is_set():
        raise InterruptedError()
    steps = settings["steps"]
    stop = (
        AdaptiveStoppingConfig(cutoff=settings["cutoff"], max_steps=steps)
        if settings["adaptive_stop"]
        else False
    )
    progress(0.32, f"LoopMap {label}: refining {len(frames)} views, up to {steps} passes")
    with torch.inference_mode():
        run = mapper.loop(sequence.images, max_steps=steps, adaptive_stopping=stop)
    result = run.stop_result
    if result is None:
        raise RuntimeError("LoopMap did not decode a stopping pass.")
    progress(0.81, f"LoopMap completed {run.executed_steps} passes")
    views = []
    for path, meta, pose, K, d, xyz in zip(
        frames,
        sequence.transforms,
        result.camera_to_world,
        result.intrinsics,
        result.depth,
        result.points,
        strict=True,
    ):
        if meta.path != path:
            raise ValueError("LoopMap frame ordering changed.")
        v = view(path, meta.source_to_inference, pose, K, d, None, meta.inference_hw[::-1])
        v.world = array(xyz)
        views.append(v)
    diagnostics = dict(
        passes=run.executed_steps,
        stop_step=run.stop_step,
        acceleration=mode,
        engine=engine,
        device=target,
        quantized_weights=bool(memory and memory.quantize_weights),
        chunk_tokens=memory.chunk_tokens if memory else None,
    )
    return Result(views, diagnostics)
