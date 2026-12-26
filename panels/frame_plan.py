# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Video coverage and advisory memory limits. No host or GPU imports."""

import os
from math import ceil, floor

from ..backends import estimate_gib


def required_views(duration, fps, native):
    if not duration or not 0.1 <= fps <= 60:
        return None
    if isinstance(native, tuple):
        # Each clip is sampled and rounded separately before splitting panoramas.
        counts = [required_views(length, fps, rate) for length, rate in native]
        return sum(counts) if counts and all(counts) else None
    # Avoid an extra frame from floating point noise at exact boundaries.
    return max(1, ceil(duration * min(fps, native or fps) - 1e-8))


def matching_fps(duration, limit):
    # Round down to the precision of the Custom field.
    rate = floor(100 * limit / duration) / 100
    return rate if 0.1 <= rate <= 60 else None


def frame_budget(spec, baseline, target):
    """Use a larger named frame budget without changing the model's inference settings."""
    for budget in spec.budgets:
        if budget >= max(baseline, target):
            return budget, True
    return target, False


def uses_nvidia(key, hardware):
    if key != "loopmap":
        return True
    choice = os.getenv("FEEDFORWARD_LOOPMAP_DEVICE", "auto").strip().lower()
    return choice == "cuda" or (choice == "auto" and (
        hardware.get("detected") or hardware.get("cuda_driver_ready")
        or hardware.get("total_vram_gib") is not None or hardware.get("supported") is not False
    ))


def memory_warning(options, count, hardware):
    if not uses_nvidia(options["backend"], hardware):
        return ""
    total = hardware.get("total_vram_gib")
    free = hardware.get("free_vram_gib")
    if hardware.get("multiple_gpus"):
        return "Multiple GPUs detected. Available memory on the worker GPU is unverified."
    if total is None or free is None:
        return "Available NVIDIA memory could not be verified."
    # Leave headroom for the editor, transient allocations and estimate error.
    if estimate_gib(options, count) >= 0.90 * min(total, free):
        return "High risk of running out of GPU memory. Lower FPS, use Fast or split the clip."
    return ""


def suggested_rate(options, minimum, duration, native, fps, views_per_frame, hardware, *, count_images=None):
    """Find a lower rate using the same per-clip limits and projection count as the preview."""
    if not duration or not 0.1 < fps <= 60:
        return None
    def images_at(rate):
        if count_images:
            return count_images(rate, views_per_frame)
        return (required_views(duration, rate, native) or 0) * views_per_frame

    # Search in hundredths of an FPS, matching the Custom field's precision.
    low, high = 9, ceil(fps * 100)
    while low + 1 < high:
        mid = (low + high) // 2
        images = images_at(mid / 100)
        if not images or memory_warning(options, images, hardware):
            high = mid
        else:
            low = mid
    return low / 100 if low >= 10 and images_at(low / 100) >= minimum else None
