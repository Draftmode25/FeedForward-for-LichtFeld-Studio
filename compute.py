# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Installation hints and worker runtime. Never import torch in LichtFeld."""

import json
import os
import platform
import sys
from pathlib import Path

GIB = 2**30
DEVICE_ENV = "FEEDFORWARD_LOOPMAP_DEVICE"


def preference():
    value = os.getenv(DEVICE_ENV, "auto").strip().lower()
    if value not in {"auto", "cuda", "rocm", "xpu", "mps", "mlx", "cpu"}:
        raise ValueError(f"Unknown {DEVICE_ENV}. Use auto, cuda, rocm, xpu, mps, mlx or cpu.")
    return value


def intel_gpu():
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\VIDEO") as video:
                for i in range(winreg.QueryInfoKey(video)[1]):
                    _, path, _ = winreg.EnumValue(video, i)
                    prefix = "\\registry\\machine\\"
                    if not isinstance(path, str) or not path.lower().startswith(prefix):
                        continue
                    try:
                        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path[len(prefix):]) as card:
                            if "intel" in str(winreg.QueryValueEx(card, "DriverDesc")[0]).lower():
                                return True
                    except OSError:
                        continue
        except OSError:
            return False
    for path in Path("/sys/class/drm").glob("renderD*/device/vendor"):
        try:
            if path.read_text().strip() == "0x8086":
                return True
        except OSError:
            continue
    return False


def wheel_target(report):
    """Select a wheel family before torch exists. Runtime availability is checked separately."""
    choice = preference()
    if choice != "auto":
        return choice
    if sys.platform == "darwin":
        return "mps" if platform.machine() == "arm64" else "cpu"
    if (report.get("detected") or report.get("cuda_driver_ready")
            or Path("/dev/nvidiactl").exists() or Path("/proc/driver/nvidia").is_dir()):
        return "cuda"
    if sys.platform == "linux" and Path("/dev/kfd").exists():
        return "rocm"
    if intel_gpu():
        return "xpu"
    return "cpu"


def torch_install(target, directory, *, vision=False):
    """Scope the vendor index to device wheels so uv can check dependency dates on PyPI."""
    args = ["--default-index", "https://pypi.org/simple"]
    if target in ("mps", "mlx") or sys.platform == "darwin":
        return args + ["torch==2.8.0"] + (["torchvision==0.23.0"] if vision else [])
    build = {"cuda": "cu128", "rocm": "rocm6.4", "cpu": "cpu", "xpu": "xpu"}[target]
    wheels = {"torch": f"2.8.0+{build}"}
    if vision:
        wheels["torchvision"] = f"0.23.0+{build}"
    if target in ("xpu", "rocm"):
        wheels[f"pytorch-triton-{target}"] = "3.4.0"

    # uv pip install -r reads explicit package sources from a pyproject.
    # Keep first-index resolution and the user's exclude-newer policy intact.
    manifest = directory / "pyproject.toml"
    pins = [f"{name}=={version}" for name, version in wheels.items()]
    sources = "\n".join(f'{name} = {{ index = "pytorch" }}' for name in wheels)
    manifest.write_text(
        '[project]\nname = "feedforward-worker"\nversion = "0"\n'
        f"dependencies = {json.dumps(pins)}\n\n"
        f"[tool.uv.sources]\n{sources}\n\n"
        '[[tool.uv.index]]\nname = "pytorch"\n'
        f'url = "https://download.pytorch.org/whl/{build}"\nexplicit = true\n',
        encoding="utf-8",
    )
    return args + ["-r", str(manifest)]


def select(torch, key):
    """Return the logical target. ROCm uses torch.cuda but has no NVIDIA SM check."""
    hip = bool(getattr(torch.version, "hip", None))
    if key != "loopmap":
        if hip or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            raise RuntimeError("This backend requires an NVIDIA CUDA GPU with native BF16.")
        if torch.cuda.get_device_properties(0).total_memory < 7.75 * GIB:
            raise RuntimeError("This backend needs at least 8 GiB nominal VRAM.")
        return "cuda"

    choice = preference()
    if choice == "mlx":
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError("MLX requires Apple Silicon macOS.")
        os.environ.setdefault("MLX_ENABLE_TF32", "0")
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("MLX Metal is unavailable.")
        return "mlx"
    if choice in ("auto", "cuda", "rocm") and torch.cuda.is_available():
        device = "rocm" if hip else "cuda"
        if choice in ("auto", device) and (hip or torch.cuda.get_device_capability()[0] >= 7):
            return device
    xpu = getattr(torch, "xpu", None)
    if choice in ("auto", "xpu") and xpu is not None and xpu.is_available():
        return "xpu"
    mps = getattr(torch.backends, "mps", None)
    if choice in ("auto", "mps") and mps is not None and mps.is_available():
        return "mps"
    if choice in ("auto", "cpu"):
        return "cpu"
    raise RuntimeError(f"LoopMap {choice} unavailable. Check drivers and repair the matching worker environment.")


def namespace(target):
    return "cuda" if target == "rocm" else target


class Runtime:
    """Synchronize and measure only the selected device, never a different installed GPU."""

    def __init__(self, torch, target):
        self.target = target
        self.api = getattr(torch, namespace(target)) if target not in ("cpu", "mlx") else None
        self.name = target.upper()
        self.free = None
        if target in ("cuda", "rocm", "xpu"):
            self.name = self.api.get_device_name(0)
            if hasattr(self.api, "mem_get_info"):
                self.free = self.api.mem_get_info()[0] / GIB
            self.api.reset_peak_memory_stats()
        elif target == "mlx":
            import mlx.core as mx
            self.api = mx
            mx.reset_peak_memory()

    def finish(self):
        if self.api is not None:
            self.api.synchronize()
        if self.target == "mlx":
            return self.api.get_peak_memory() / GIB, None
        if self.target in ("cpu", "mps"):
            return None, None
        return self.api.max_memory_allocated() / GIB, self.api.max_memory_reserved() / GIB

    def clear(self):
        if self.target == "mlx":
            self.api.clear_cache()
        elif self.api is not None:
            self.api.empty_cache()
