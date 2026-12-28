# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Model-independent orchestration. Heavy modules are imported by the worker only."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import re
from pathlib import Path
import tempfile
from time import monotonic

from .backends import Backend, CheckpointRequired, MODELS, Progress, estimate_gib, validate
from . import compute
from .privacy import redact
from .licensing import notice, require_ack, usage
from .extraction import extract_frames, IMAGE_EXTENSIONS


def is_link(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def signature(s):
    """Reuse only identical jobs. No source paths or credentials go into reports."""
    files = []
    for key in ("input_path", "checkpoint", "config", "mask_dir"):
        if not s.get(key):
            continue
        values = s[key] if key == "input_path" and isinstance(s[key], list) else [s[key]]
        for value in values:
            p = Path(value).expanduser()
            items = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS) if p.is_dir() else [p]
            for item in items:
                stat = item.stat()
                files.append((str(item.resolve()), stat.st_size, stat.st_mtime_ns))
    spec = MODELS[s["backend"]]
    payload = [
        {k: v for k, v in s.items() if k not in ("output_dir", "offline", "fresh")},
        files,
        spec.revision,
        spec.weights_revision,
        compute.preference() if spec.key == "loopmap" else 1,
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


PUBLIC_SETTINGS = frozenset("""
backend input_is_images max_frames fresh adaptive stride support voxel outliers tolerance refine
offline fps blur_filter blur_threshold blur_policy fastforks point_budget conf_threshold geometry_preset write_depth_maps auto_level
""".split())


SPARSE_FILES = ("cameras.txt", "images.txt", "points3D.txt")


def digest(path):
    state = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            state.update(block)
    return state.hexdigest()


def _intact(path, record, cancel):
    """Avoid silently reopening modified, truncated or mixed camera sets."""
    sparse = path / "sparse/0"
    if not record["frames"] or len(record["frames"]) != record["image_count"]:
        return False
    for name in SPARSE_FILES:
        if (sparse / name).with_suffix(".bin").exists() or digest(sparse / name) != record["sparse_hashes"][
            name
        ]:
            return False
    for index, row in enumerate(record["frames"], 1):
        if cancel is not None and cancel.is_set():
            raise InterruptedError()
        name = f"frame_{index:06d}.jpg"
        if record.get("settings", {}).get("panorama"):
            name = row["image"]
            from .panorama import VIDEO_FRAME_NAME
            match = VIDEO_FRAME_NAME.fullmatch(name)
            pano_clips = record["settings"].get("panorama_clips")
            if not match or bool(match[2]) != (pano_clips is None or int(match[1]) in pano_clips):
                return False
        if name != row["image"] or digest(path / "images" / name) != row["sha256"]:
            return False
        if record.get("masking"):
            mask = Path(name).stem + ".png"
            if digest(path / "masks" / mask) != record["mask_hashes"][mask]:
                return False
    return len(list((path / "depths").glob("*.tiff"))) == record["depth_maps"]


def destination(parent, name, fingerprint, fresh, cancel=None):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "reconstruction"
    if Path(name).is_reserved():
        name = "_" + name
    n = 1
    while True:
        path = parent / (name if n == 1 else f"{name}_{n:02d}")
        if not is_link(path):
            if not path.exists():
                return path
            if not fresh and (path / "images").is_dir():
                try:
                    record = json.loads((path / "feedforward.json").read_text(encoding="utf8"))
                    if record["signature"] == fingerprint and _intact(path, record, cancel):
                        return path
                except InterruptedError:
                    raise
                except (OSError, ValueError, TypeError, KeyError):
                    pass
        n += 1


def infer(frames, settings, cancel, progress, metrics):
    import torch

    spec = MODELS[settings["backend"]]
    target = compute.select(torch, spec.key)
    runtime = compute.Runtime(torch, target)
    estimate = estimate_gib(settings, len(frames)) if target == "cuda" else None
    metrics.update(device=target, estimated_gib=estimate, free_gib=runtime.free,
                   gpu=runtime.name if target != "cpu" else None)
    message = f"{spec.name} on {runtime.name} ({target})"
    if estimate is not None and runtime.free is not None:
        message += f". Estimated {estimate:.1f} GiB, {runtime.free:.1f} GiB free."
    elif target == "cpu":
        message += ". CPU reconstruction can be slow and needs substantial system memory."
    progress(0.20, message)
    settings = dict(settings, offline=settings.get("offline", False) if settings.get("fastforks") else True,
                    _target=target)
    reconstruct: Backend = importlib.import_module(f".backends.{spec.key}", __package__).reconstruct
    start = monotonic()
    try:
        result = reconstruct(frames, settings, cancel, progress)
        allocated, reserved = runtime.finish()
        metrics.update(
            inference_seconds=monotonic() - start,
            peak_allocated_gib=allocated,
            peak_reserved_gib=reserved,
            diagnostics=result.diagnostics,
            scale=result.scale,
        )
        return result
    except (torch.OutOfMemoryError, MemoryError):
        raise RuntimeError(
            f"{target.upper()} ran out of memory. Reduce frame count or resolution, or close other apps."
        ) from None
    finally:
        gc.collect()
        runtime.clear()


def trajectory(views):
    import numpy as np

    centers = np.stack([v.c2w[:3, 3] for v in views])
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    median = float(np.median(steps))
    return dict(
        median_step=median,
        max_step=float(steps.max()),
        possible_jumps=(np.flatnonzero(steps > max(1e-8, 10 * median)) + 2).tolist(),
        stationary=bool(steps.max() < 1e-8),
    )


def prepare_model(settings, cancel, progress):
    from .model_access import execute

    result = execute(dict(settings, setup_action="prepare"), None, cancel, lambda f, m: progress(0.04 * f, m))
    if not result["ready"]:
        if MODELS[settings["backend"]].gated:
            raise CheckpointRequired(result["message"])
        raise RuntimeError(result["message"])


def run_pipeline(settings, cancel, progress: Progress, *, staging=None, memory_peaks=None) -> Path:
    from .colmap import export_colmap, validate_views

    start = monotonic()
    validate(settings)
    if settings.get("blur_filter") and not settings.get("blur_threshold"):
        settings = dict(settings, blur_threshold=0.0, blur_policy="per-clip-median-0.6")
    if settings.get("fastforks"):
        from .backends.accelerator import VERSION, REVISION, LOOPMAP_BASE
        settings = dict(settings, fastforks_revision=REVISION)
        # Hidden native controls have no effect on this runner or its cache.
        for key in ("efficient", "offload", "chunk_tokens", "accelerate", "autocast"):
            settings.pop(key, None)
    if settings.get("auto_mask"):
        from .masking import metadata, validate as validate_masks
        validate_masks(settings["auto_mask"])
        settings = dict(settings, masking_revision=metadata(settings["auto_mask"]))
    panoramic = settings.get("panorama", False)
    mixed = "panorama_clips" in settings
    if panoramic:
        from .panorama import DEFAULTS, DEPTH_ALIGNMENT_VERSION, POLE_FOV, fit_rig, image_groups, split_frames, view_count

        # Include the full layout in the fingerprint so old ring-only jobs cannot be reused.
        settings = {**DEFAULTS, **settings, "pano_views_per_frame": view_count(settings),
                    "pano_pole_fov": POLE_FOV}
        if settings["pano_rig"]:
            settings["pano_depth_alignment"] = DEPTH_ALIGNMENT_VERSION
    spec = MODELS[settings["backend"]]
    require_ack(spec)
    source = settings["input_path"]
    if not source:
        raise ValueError("Choose an input first.")
    first = Path(source[0] if isinstance(source, list) else source).expanduser()
    parent = Path(settings["output_dir"]).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    fingerprint = signature(settings)
    name = first.name if settings["input_is_images"] else first.stem
    if isinstance(source, list) and (not panoramic or len(source) > 1):
        name += f"_combined_{len(source)}_clips"
    if panoramic:
        name += "_mixed" if mixed else "_360"
    output = destination(parent, name, fingerprint, settings.get("fresh", False), cancel)
    if output.exists():
        progress(0.99, "Opening matching reconstruction")
        return output
    # Public models retain first-run downloads. Gated downloads are explicit
    # Setup actions. No account is used by the inference process.
    prepare_model(settings, cancel, progress)
    ids = []
    with tempfile.TemporaryDirectory(prefix=".feedforward-", dir=staging or parent) as folder:
        stage = Path(folder)
        clips = [] if panoramic else None
        count = settings["pano_views_per_frame"] if panoramic else 1
        minimum = (spec.minimum + count - 1) // count
        frames = extract_frames(
            source,
            stage / ("panoramas" if panoramic else "images"),
            is_image_dir=settings["input_is_images"],
            fps=settings.get("fps", 3.0),
            blur_filter=settings.get("blur_filter", False),
            blur_threshold=settings.get("blur_threshold", 0.0),
            max_frames=settings["max_frames"],
            minimum=minimum,
            adaptive=settings.get("adaptive", False),
            source_ids=ids,
            clip_indices=clips,
            keep_each_clip=mixed,
            cancel=cancel,
            progress=(lambda f, m: progress(f * 0.8, m)) if panoramic else progress,
        )
        if cancel.is_set():
            raise InterruptedError()
        public_keys = PUBLIC_SETTINGS.union(spec.profiles)
        if panoramic:
            import shutil

            frames, ids = split_frames(frames, ids, clips, stage / "images", settings, cancel, progress)
            shutil.rmtree(stage / "panoramas")
            if len(frames) < spec.minimum:
                raise ValueError(f"{spec.name} needs at least {spec.minimum} usable images; found {len(frames)}.")
            public_keys = public_keys.union(DEFAULTS, {"panorama", "pano_views_per_frame", "pano_pole_fov"})
        settings_public = {
            k: redact(v) if isinstance(v, str) else v
            for k, v in settings.items()
            if k in public_keys and type(v) in (int, float, bool, str)
        }
        if mixed:
            settings_public["panorama_clips"] = settings["panorama_clips"]
        metrics = dict(
            signature=fingerprint,
            settings=settings_public,
            backend=spec.key,
            revision=spec.revision,
            weights_revision=spec.weights_revision,
            masked=bool(settings.get("mask_dir")),
            image_count=len(frames),
            refinement=None,
        )
        if settings.get("auto_mask"):
            from .runtime import run_worker
            # Separate process so neither a SAM runtime nor its memory survives into inference.
            job = dict(settings, mask_action="generate", output_dir=str(stage),
                       mask_frames=[p.name for p in frames],
                       mask_clips=[s.split(":", 1)[0] if isinstance(source, list) else "" for s in ids])
            masks = run_worker(job, cancel, lambda f, m: progress(0.20 + 0.10*f, m))
            settings = dict(settings, training_masks=str(masks), mask_dir="")
            metrics.update(masked=True, masking=metadata(settings["auto_mask"]),
                           mask_hashes={p.name: digest(p) for p in masks.glob("*.png")})
            original_progress = progress
            progress = lambda f, m: original_progress(0.30 + (f - 0.20)*0.875, m)
        result = infer(frames, settings, cancel, progress, metrics)
        if cancel.is_set():
            raise InterruptedError()
        views = result.views
        validate_views(views, frames)
        for v, identifier in zip(views, ids, strict=True):
            v.source_id = identifier
        if settings.get("refine"):
            from .refinement import refine

            metrics["refinement"] = refine(views, cancel, progress)
            validate_views(views, frames)
        if panoramic:
            groups = list(image_groups(frames, settings, count))
            rig_views = [v for group, is_rig in groups if is_rig for v in views[group]]
            metrics["rig"] = fit_rig(rig_views, settings, cancel, progress)
            validate_views(views, frames)
        trajectory_views = ([views[group.start] for group, _ in groups]
                            if panoramic and settings["pano_rig"] else views)
        metrics["trajectory"] = trajectory(trajectory_views) if len(trajectory_views) > 1 else dict(
            median_step=0.0, max_step=0.0, possible_jumps=[], stationary=True
        )
        export_start = monotonic()
        export_colmap(stage, result, settings, cancel, progress, metrics)
        metrics["export_seconds"] = monotonic() - export_start
        metrics["sparse_hashes"] = {n: digest(stage / "sparse/0" / n) for n in SPARSE_FILES}
        metrics["frames"] = [
            dict(
                image=v.path.name,
                source=redact(v.source_id),
                size=v.size,
                sha256=digest(v.path),
                source_to_depth=v.transform.tolist(),
                grid=list(v.depth.shape[::-1]),
            )
            for v in views
        ]
        metrics["model_usage"] = usage(spec, settings.get("checkpoint"))
        if settings.get("fastforks"):
            metrics["model_usage"].update(
                inference_engine=f"Fastforks {VERSION} (experimental CUDA kernels)",
                engine_source=f"https://github.com/kleinicke/fastforks/tree/{REVISION}",
                engine_model_base=LOOPMAP_BASE if spec.key == "loopmap" else spec.revision,
            )
        text = notice(metrics["model_usage"])
        if settings.get("auto_mask"):
            from .masking import usage_notice
            text += usage_notice(settings["auto_mask"])
        (stage / "MODEL_USAGE_NOTICE.txt").write_text(text, encoding="utf8")
        metrics["duration_seconds"] = monotonic() - start
        if memory_peaks:
            metrics["system_peak"] = memory_peaks.copy()
        (stage / "feedforward.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8"
        )
        if cancel.is_set():
            raise InterruptedError()
        if output.exists() or is_link(output):
            raise FileExistsError(f"Another job created {output.name}. Retry.")
        stage.rename(output)
    progress(0.99, f"Exported {metrics['points']:,} points from {len(frames)} images")
    return output
