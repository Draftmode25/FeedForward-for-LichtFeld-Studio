# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Background installation of the plugin's isolated Windows dependencies."""

from __future__ import annotations

import os
import csv
import io
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from . import compute
from .backends import MODELS
from .privacy import redact


GIB = 1024**3
ESTIMATED_ENV_GIB = 12.0
MODEL_WEIGHTS_GIB = 4.5
RECOMMENDED_FREE_GIB = 20.0
MINIMUM_VRAM_GIB = 8.0  # Nominal board capacity, not a published upstream minimum.
MINIMUM_REPORTED_VRAM_GIB = 7.75  # Allow for memory reserved by the driver on 8 GiB cards.
LOW_FREE_VRAM_GIB = 6.0
Progress = Callable[[float, str], None]


class DependencyCheckError(RuntimeError):
    """Keep the failure summary and full subprocess output for different audiences."""

    def __init__(self, summary: str, details: str) -> None:
        super().__init__(f"{summary}\n{details}" if details else summary)
        self.summary = summary


def system_ram_gib():
    """Return (available, total) physical RAM, excluding swap. Never launch a subprocess on redraw."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("remaining", ctypes.c_ulonglong * 5)]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) and status.total:
                return status.available / GIB, status.total / GIB
        elif Path("/proc/meminfo").is_file():
            memory = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("MemAvailable", "MemTotal"):
                    memory[key] = int(value.split()[0]) * 1024 / GIB
            return memory["MemAvailable"], memory["MemTotal"]
    except (AttributeError, OSError, ValueError, IndexError, KeyError):
        pass
    return None


def system_commit_gib():
    """Windows system-wide commit charge and limit, including page file backing."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class PerformanceInfo(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("commit", ctypes.c_size_t),
                        ("limit", ctypes.c_size_t), ("other", ctypes.c_size_t * 7),
                        ("page_size", ctypes.c_size_t), ("counts", wintypes.DWORD * 3)]

        info = PerformanceInfo()
        info.cb = ctypes.sizeof(info)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb) and info.limit:
            return info.commit * info.page_size / GIB, info.limit * info.page_size / GIB
    except (OSError, AttributeError):
        pass
    return None


def hardware_report() -> dict[str, object]:
    """Check for usable NVIDIA hardware without importing PyTorch."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi and os.name == "nt":
        candidates = (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "NVIDIA Corporation"
            / "NVSMI"
            / "nvidia-smi.exe",
        )
        nvidia_smi = next((str(path) for path in candidates if path.is_file()), None)
    base: dict[str, object] = {
        "detected": False,
        "supported": None,
        "name": "Unknown",
        "total_vram_gib": None,
        "free_vram_gib": None,
        "compute_capability": None,
        "bf16": None,
        "message": "Hardware could not be queried. PyTorch will verify CUDA and BF16 before inference.",
    }
    if not nvidia_smi:
        if os.name == "nt":
            try:
                import ctypes

                driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)  # Search System32 only.
                status = driver.cuInit(0)
                base["cuda_driver_ready"] = status == 0
                if status == 100:  # CUDA_ERROR_NO_DEVICE
                    base.update(supported=False, message="The CUDA driver found no NVIDIA GPU.")
            except OSError:
                base.update(
                    supported=False,
                    message="The NVIDIA CUDA driver is missing or cannot load. Install a working NVIDIA driver for a compatible GPU.",
                )
        return base
    try:
        result = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=5,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        base["message"] = f"Could not query NVIDIA hardware: {exc}"
        return base
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        if "no devices were found" in details.lower():
            base.update(supported=False, message="The NVIDIA driver found no usable GPU.")
        else:
            base["message"] = f"NVIDIA hardware check unavailable. {details}"
        return base

    rows = list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))
    if not rows or len(rows[0]) < 3:
        base["message"] = "NVIDIA hardware was found, but the driver did not return GPU memory details."
        return base
    # The driver inventory is not necessarily ordered like CUDA or filtered by
    # CUDA_VISIBLE_DEVICES. Block installation only if every reported GPU fails.
    reports = [_gpu_report(row) for row in rows if len(row) >= 3]
    if not reports:
        return base
    report = next((item for item in reports if item["supported"] is True), None)
    if report is None:
        report = next((item for item in reports if item["supported"] is None), reports[0])
    return base | report | {"multiple_gpus": len(reports) > 1}


def _gpu_report(row: list[str]) -> dict[str, object]:
    report: dict[str, object] = {
        "detected": True,
        "supported": None,
        "name": row[0].strip(),
        "message": "NVIDIA GPU found. Its VRAM details are unavailable.",
    }
    try:
        total_gib = float(row[1].strip()) / 1024.0
    except ValueError:
        total_gib = None
    try:
        free_gib = float(row[2].strip()) / 1024.0
    except ValueError:
        free_gib = None
    try:
        capability = float(row[3].strip())
    except (IndexError, ValueError):
        capability = None
    bf16 = capability >= 8.0 if capability is not None else None
    supported: bool | None = None
    reasons: list[str] = []
    if total_gib is not None and total_gib < MINIMUM_REPORTED_VRAM_GIB:
        supported = False
        reasons.append(f"below the plugin's {MINIMUM_VRAM_GIB:.0f} GiB safety floor")
    if bf16 is False:
        supported = False
        reasons.append("the GPU does not advertise BF16 support")
    elif bf16 is True and total_gib is not None and total_gib >= MINIMUM_REPORTED_VRAM_GIB:
        supported = True
    if free_gib is not None and free_gib < LOW_FREE_VRAM_GIB:
        reasons.append(f"only {free_gib:.1f} GiB VRAM is currently free")
    if supported is True and not reasons:
        message = "Meets the detected CUDA, BF16 and VRAM checks."
    elif supported is True:
        message = "; ".join(reasons)
    elif supported is False:
        message = "Cannot run FeedForward: " + "; ".join(reasons) + "."
    else:
        message = "GPU found. PyTorch will verify its CUDA support, BF16 and available VRAM."
    report.update(
        {
            "supported": supported,
            "total_vram_gib": total_gib,
            "free_vram_gib": free_gib,
            "compute_capability": capability,
            "bf16": bf16,
            "message": message,
        }
    )
    return report


def _plugin_root() -> Path:
    return Path(__file__).resolve().parent


def environment(key):
    # Reuse a working 0.2.8 environment without installing into this checkout.
    old = Path.home() / ".lichtfeld/plugins/lingbot_map2_sfm/.venv"
    root = Path.home() / ".lichtfeld/feedforward/envs" / MODELS[key].key
    if key == "lingbot2" and not root.exists() and (old / "Lib/site-packages/lingbot_map2").is_dir():
        return old
    return root


def interpreter(key):
    return environment(key) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def missing_dependencies(key, refine=False):
    root = environment(key)
    if not interpreter(key).is_file():
        return ("Python environment",)
    site = (
        root / "Lib/site-packages"
        if os.name == "nt"
        else next((root / "lib").glob("python*/site-packages"), root)
    )
    spec = MODELS[key]
    modules = spec.imports + (["pycolmap"] if refine else [])
    if key == "loopmap" and os.getenv(compute.DEVICE_ENV, "").strip().lower() == "mlx":
        modules.append("mlx")
    missing = [name for name in modules if not (site / name).exists()]
    if "huggingface_hub" not in missing and not (site / "huggingface_hub-2.7.0.dist-info").is_dir():
        missing.append("Hugging Face Hub 2.7.0")
    if spec.module not in missing:
        revision = spec.revision
        files = site.glob(spec.module + "*.dist-info/direct_url.json")
        try:
            verified = any(revision in file.read_text(encoding="utf-8") for file in files)
        except (OSError, UnicodeError):
            verified = False
        if not verified:
            missing.append("pinned " + spec.name)
    return tuple(missing)


def _free_bytes(path: Path) -> int:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return shutil.disk_usage(candidate).free


def storage_report(output_path: str = "") -> dict[str, object]:
    """Return live free space for package, model-cache and dataset volumes."""
    plugin_root = Path.home() / ".lichtfeld/feedforward"
    cache_env = (
        os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HOME")
    )
    cache_path = Path(cache_env).expanduser() if cache_env else Path.home() / ".cache" / "huggingface"
    output = Path(output_path).expanduser() if output_path else plugin_root
    package_free = _free_bytes(plugin_root)
    cache_free = _free_bytes(cache_path)
    output_free = _free_bytes(output)
    return {
        "package_free_gib": package_free / GIB,
        "cache_free_gib": cache_free / GIB,
        "output_free_gib": output_free / GIB,
        "package_sufficient": package_free >= ESTIMATED_ENV_GIB * GIB,
        "cache_sufficient": cache_free >= MODEL_WEIGHTS_GIB * GIB,
        "output_sufficient": output_free >= 2 * GIB,
        "estimated_env_gib": ESTIMATED_ENV_GIB,
        "model_weights_gib": MODEL_WEIGHTS_GIB,
        "recommended_free_gib": RECOMMENDED_FREE_GIB,
    }


def _run(
    command: list[str],
    *,
    cwd: Path,
    cancel: threading.Event,
    progress: Progress,
    fraction: float,
    stage: str,
) -> None:
    """Run a command without a shell and stream output while allowing cancel."""
    env = os.environ.copy()
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_DEBUG", "HF_OIDC_RESOURCE"):
        env.pop(name, None)
    env.update(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    process = subprocess.Popen(
        command,
        env=env,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def collect() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    reader = threading.Thread(target=collect, name="feedforward-installer-output", daemon=True)
    reader.start()
    latest = ""
    finished_reading = False
    while process.poll() is None or not finished_reading:
        if cancel.is_set() and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        try:
            item = lines.get(timeout=0.15)
        except queue.Empty:
            continue
        if item is None:
            finished_reading = True
        elif item:
            latest = redact(item)[-240:]
            progress(fraction, f"{stage}: {latest}")
    reader.join(timeout=1)
    if cancel.is_set():
        raise InterruptedError("Dependency installation cancelled")
    if process.returncode:
        raise RuntimeError(
            f"{stage} failed (exit code {process.returncode}). Last output: {latest or 'no package-manager output'}"
        )


def install_dependencies(cancel, progress, key, refine=False, *, uv=None, host_python=None):
    """Install the selected backend only. uv reuses its local wheel cache."""
    from .licensing import require_ack

    spec = MODELS[key]
    require_ack(spec)
    report = hardware_report()
    target = compute.wheel_target(report) if key == "loopmap" else "cuda"
    if key == "loopmap":
        progress(0.01, f"Preparing LoopMap for {target}")
    else:
        progress(0.01, f"Checking {report['name']}. {report['message']}")
    if key != "loopmap" and report["supported"] is False:
        raise RuntimeError(report["message"])
    if uv is None:
        import lichtfeld as lf

        uv = lf.packages.uv_path()
        host_python = lf.packages.embedded_python_path()
    if not uv or not Path(uv).is_file():
        raise RuntimeError("Repair LichtFeld's bundled uv package manager.")
    python = interpreter(key)
    root = _plugin_root()

    def run(args, fraction, stage):
        if cancel.is_set():
            raise InterruptedError()
        progress(fraction, stage)
        _run([str(uv), *args], cwd=root, cancel=cancel, progress=progress, fraction=fraction, stage=stage)

    if not python.is_file():
        if not host_python or not Path(host_python).is_file():
            raise RuntimeError("LichtFeld's embedded Python was not found.")
        run(
            [
                "venv",
                str(environment(key)),
                "--python",
                str(host_python),
                "--no-managed-python",
                "--no-python-downloads",
            ],
            0.03,
            "Creating isolated environment",
        )
    pip = ["pip", "install", "--python", str(python)]
    with TemporaryDirectory(prefix="feedforward-torch-") as tmp:
        torch = compute.torch_install(target, Path(tmp), vision="torchvision" in spec.imports)
        run(pip + torch, 0.10, f"Installing PyTorch for {target}")
    cv = "opencv-python-headless" if key == "loopmap" else "opencv-python"
    deps = [
        "numpy<2" if key == "omega" else "numpy",
        "scipy>=1.11",
        "Pillow",
        "einops",
        cv + (">=4.8,<4.12" if key == "omega" else ">=4.8,<5"),
        "safetensors>=0.4.3",
        "huggingface_hub==2.7.0",
        "tqdm",
    ]
    if target == "mlx":
        deps.append("mlx==0.33.0")
    if refine:
        deps.append("pycolmap==3.13.0")
    if key == "lingbot2":
        deps.append("flashinfer-python==0.7.6.post1")
    run(pip + ["--index-url", "https://pypi.org/simple", *deps], 0.48, "Installing inference dependencies")
    if key == "loopmap" and target == "cuda" and os.name == "nt":
        # PyTorch 2.8 pairs with Triton 3.4. Linux CUDA wheels already depend on Triton.
        try:
            run(
                pip + ["--index-url", "https://pypi.org/simple", "triton-windows==3.4.0.post21"],
                0.68,
                "Installing optional LoopMap acceleration",
            )
        except RuntimeError as exc:
            progress(0.69, f"Triton unavailable. Auto can use PyTorch. {exc}")
    # LoopMap retained the same package version across the acceleration update.
    reinstall = ["--reinstall-package", spec.module] if key == "loopmap" else []
    run(pip + ["--no-deps", *reinstall, spec.archive], 0.78, "Installing pinned " + spec.name)
    progress(0.94, "Checking imports and compute device")
    _run(
        [
            str(python),
            "-I",
            "-X",
            "utf8",
            str(root / "worker.py"),
            "check",
            key,
            "refine" if refine else "basic",
        ],
        cwd=root,
        cancel=cancel,
        progress=progress,
        fraction=0.97,
        stage=spec.name + " import check",
    )
    progress(1.0, spec.name + " dependencies ready")
