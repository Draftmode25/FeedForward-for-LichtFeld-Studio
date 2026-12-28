# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Opt-in Fastforks CUDA adapter. Keep optional packages outside native site-packages."""

import math
import os
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

VERSION = "0.5.1"
REVISION = "544ddc7141cdda5a1b57e2dccb5de0674a28e3d4"
LOOPMAP_BASE = "c9000a8307def5920f118fdb3dc70438f164d3f6"
PACKAGES = (
    f"fastforks-core=={VERSION}", f"fastforks-nc=={VERSION}",
    "isal==1.9.1", "laspy==2.7.0", "lazrs==0.9.0", "platformdirs==4.16.0",
)


def location(key):
    from ..installer import environment

    return environment(key) / "optional" / f"fastforks-{VERSION}"


def install(settings, cancel, progress, *, uv=None):
    from ..installer import _run, interpreter
    from ..licensing import require_ack
    from . import MODELS

    key = settings["backend"]
    require_ack(MODELS[key])
    dest = location(key)
    if dest.is_dir():
        return
    if settings.get("offline"):
        raise RuntimeError("Fastforks needs one online run first. Disable Cached weights only or Fastforks.")
    if uv is None:
        import lichtfeld as lf
        uv = lf.packages.uv_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    progress(0.01, f"Installing optional Fastforks {VERSION}")
    # Never upgrade the pinned torch stack. Publish the directory only on success.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "packages"
        _run([str(uv), "pip", "install", "--python", str(interpreter(key)),
              "--target", str(stage), "--no-deps", "--only-binary", ":all:",
              "--index-url", "https://pypi.org/simple", *PACKAGES],
             cwd=dest.parent, cancel=cancel, progress=progress, fraction=0.01, stage="Fastforks")
        if cancel.is_set():
            raise InterruptedError()
        stage.rename(dest)


def options(s, h, w):
    if s["backend"] == "omega":
        # The public runner uses a square patch budget. Approximate long-side
        # grids to the nearest budget. Output maps always match the input grid.
        side = s["resolution"] if s["resize_mode"] == "balanced" else max(1, round(math.sqrt(h*w)/16))*16
        return "vggt-omega-1b-512", dict(area_side=side)
    if s["backend"] == "loopmap":
        return "loopmap", dict(long_side=s["resolution"], max_steps=s["steps"],
                               cutoff=s["cutoff"] if s["adaptive_stop"] else 0.0)
    raise ValueError("Fastforks requires VGGT-Omega or LoopMap.")


def predict(batch, path, settings, cancel, progress):
    import torch

    if settings["_target"] != "cuda" or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Experimental Fastforks requires NVIDIA CUDA SM 8.0 or newer. Disable Fastforks.")
    if cancel.is_set():
        raise InterruptedError()
    key = settings["backend"]
    folder = location(key)
    if not folder.is_dir():
        raise RuntimeError("Missing Fastforks package. Disable Fastforks or try again online.")
    # This worker exits after one job. Pass only FeedForward's verified local
    # checkpoint. Fastforks may need its own kernel cache on first use.
    if settings.get("offline"):
        os.environ["FASTFORKS_OFFLINE"] = "1"
    sys.path.insert(0, str(folder))
    model_id, kwargs = options(settings, *batch.shape[-2:])
    progress(0.30, f"Loading Fastforks {VERSION} and CUDA kernels")
    try:
        import fastforks
        if fastforks.__version__ != VERSION:
            raise RuntimeError("Unexpected Fastforks version.")
        model = fastforks.load(model_id, weights=path, device="cuda", mode="kernels", **kwargs)
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except Exception as exc:
        raise RuntimeError(f"Fastforks could not load. Check the CUDA driver and kernel cache, "
                           f"or disable Fastforks. {exc}") from None
    if cancel.is_set():
        raise InterruptedError()
    progress(0.35, f"Fastforks {model_id} on {len(batch)} views")
    with torch.inference_mode():
        result = model(batch.cuda())
        if cancel.is_set():
            raise InterruptedError()
        # Fastforks returns OpenCV C2W. Only its Omega decoder shifts the
        # original principal point by -0.5. Match our native adapter exactly.
        K = result.intrinsics.clone()
        if key == "omega":
            K[:, :2, 2] += 0.5
        confidence = result.confidence if key == "omega" else [None] * len(batch)
        values = result.cam_to_world, K, result.depth, confidence
    return values, dict(engine="fastforks", version=VERSION, acceleration="kernels",
                        device="cuda", model=model_id, options=kwargs)
