# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Legacy SDPA streaming with the balanced Robbyant checkpoint."""

from . import Result
from .geometry import checkpoint, image_size, resize, view


def check_imports():
    from lingbot_map.models.gct_stream import GCTStream
    from lingbot_map.utils.load_fn import load_and_preprocess_images


def reconstruct(frames, settings, cancel, progress):
    import torch
    from lingbot_map.models.gct_stream import GCTStream
    from lingbot_map.utils.load_fn import load_and_preprocess_images
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri

    progress(0.22, "Loading the LingBot 1 balanced checkpoint")
    weights = checkpoint(settings)
    if cancel.is_set():
        raise InterruptedError()
    model = GCTStream(
        img_size=518,
        patch_size=14,
        enable_3d_rope=True,
        max_frame_num=1024,
        kv_cache_sliding_window=64,
        kv_cache_scale_frames=8,
        kv_cache_cross_frame_special=True,
        kv_cache_include_scale_frames=True,
        use_sdpa=True,
        camera_num_iterations=settings["camera_iterations"],
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)
    del state
    model.aggregator.to(dtype=torch.bfloat16)
    model.cuda().eval()
    images = load_and_preprocess_images([str(p) for p in frames], mode="crop", image_size=518, patch_size=14)
    h, w = images.shape[-2:]
    interval = settings["keyframe_interval"] or ((len(frames) + 319) // 320)
    if cancel.is_set():
        raise InterruptedError()
    progress(0.32, f"Streaming {len(frames)} views with SDPA")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictions = model.inference_streaming(
            images, num_scale_frames=8, keyframe_interval=interval, output_device=torch.device("cpu")
        )
    poses, K = pose_encoding_to_extri_intri(predictions["pose_enc"].float(), (h, w))
    views = []
    for path, pose, k, depth, confidence in zip(
        frames, poses[0], K[0], predictions["depth"][0], predictions["depth_conf"][0], strict=True
    ):
        sw, sh = image_size(path)
        rh = round(sh * 518 / sw / 14) * 14
        content = min(518, rh)
        top = (h - content) // 2
        transform = resize(518 / sw, rh / sh, 0, top - (rh - content) // 2)
        v = view(path, transform, pose, k, depth, confidence, (w, h))
        if content != h:
            v.depth[:top] = 0
            v.depth[top + content :] = 0
        views.append(v)
    return Result(views, {"persistent_interval": interval})
