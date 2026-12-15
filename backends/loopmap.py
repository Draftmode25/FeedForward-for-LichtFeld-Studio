"""Iterative reconstruction. Only states from the same mapper can be resumed."""

from . import Result
from .geometry import checkpoint, view, array


def check_imports():
    from loopmap import AdaptiveStoppingConfig, LoopMapper, MemoryEfficientInference, load_image_sequence


def reconstruct(frames, settings, cancel, progress):
    import torch
    from loopmap import AdaptiveStoppingConfig, LoopMapper, MemoryEfficientInference, load_image_sequence

    progress(0.22, "Loading the LoopMap checkpoint")
    mapper = LoopMapper.from_checkpoint(checkpoint(settings), device="cuda")
    if settings["efficient"]:
        mapper.model.memory_efficient_inference = MemoryEfficientInference(
            chunk_tokens=settings["chunk_tokens"],
            host_offload_above_patches=0 if settings["offload"] else None,
        )
    sequence = load_image_sequence(frames, long_side=settings["resolution"])
    if cancel.is_set():
        raise InterruptedError()
    steps = settings["steps"]
    stop = (
        AdaptiveStoppingConfig(cutoff=settings["cutoff"], max_steps=steps)
        if settings["adaptive_stop"]
        else False
    )
    progress(0.32, f"LoopMap refining {len(frames)} views, up to {steps} passes")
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
    return Result(views, {"passes": run.executed_steps, "stop_step": run.stop_step})
