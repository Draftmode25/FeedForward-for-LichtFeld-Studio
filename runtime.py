"""Host half of the worker protocol. Return only after the CUDA process exits."""

import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import sys
import tempfile
from collections import deque

from .installer import interpreter, DependencyCheckError


def run_worker(settings, cancel, progress):
    # Parent owns the staging area so even a cancelled CUDA call leaves no frames.
    parent = Path(settings["output_dir"]).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".feedforward-control-", dir=parent) as control:
        return _run(settings, cancel, progress, Path(control) / "cancel")


def run_setup(settings, cancel, progress, secret="", *, on_device=None):
    if "setup_action" not in settings:
        raise ValueError("Missing setup action.")
    with tempfile.TemporaryDirectory(prefix="feedforward-setup-") as control:
        return _run(settings, cancel, progress, Path(control) / "cancel", secret, on_device)


def _run(settings, cancel, progress, signal, secret="", on_device=None):
    private = "setup_action" in settings
    env = os.environ.copy()
    for name in (
        "HF_DEVICE_CODE_OAUTH_CLIENT_ID",
        "HF_OIDC_RESOURCE",
        "HF_DEBUG",
        "HUGGINGFACE_CO_STAGING",
        "HUGGINGFACE_HUB_VERBOSITY",
    ):
        env.pop(name, None)
    if not private or settings["setup_action"] in ("token", "browser", "logout"):
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.pop(name, None)
    env.update(
        HF_ENDPOINT="https://huggingface.co",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_XET="1",
    )

    cmd = [
        str(interpreter(settings["backend"])),
        "-I",
        "-u",
        "-X",
        "utf8",
        str(Path(__file__).with_name("worker.py")),
        str(signal),
    ]
    lines = queue.Queue()
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL if private else subprocess.STDOUT,
        env=env,
        text=True,
        encoding="utf8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:

        def read():
            try:
                for line in proc.stdout:
                    lines.put(line.rstrip())
            finally:
                lines.put(None)

        threading.Thread(target=read, daemon=True).start()
        tail = deque(maxlen=24)
        failure = result = deadline = None
        try:
            proc.stdin.write(json.dumps(settings) + "\n")
            if private:
                # Secrets never enter the job dictionary, command line or diagnostics.
                proc.stdin.write(json.dumps(secret) + "\n")
                secret = None
            proc.stdin.close()
            while True:
                if cancel.is_set() and proc.poll() is None:
                    if deadline is None:
                        deadline = time.monotonic() + 8
                        signal.touch()
                    elif time.monotonic() > deadline:
                        if sys.platform == "win32" and proc.poll() is None:
                            subprocess.run(
                                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                                capture_output=True,
                                creationflags=subprocess.CREATE_NO_WINDOW,
                            )
                        else:
                            proc.kill()
                try:
                    line = lines.get(timeout=0.15)
                except queue.Empty:
                    continue
                if line is None:
                    break
                if not line.startswith("FF_EVENT "):
                    if line and not private:
                        tail.append(line[-500:])
                    continue
                kind, *values = json.loads(line[9:])
                if kind == "progress":
                    progress(*values)
                elif kind == "device" and private and on_device is not None:
                    on_device(*values)
                elif kind == "error":
                    failure = values[0]
                elif kind == "setup" and private:
                    result = values[0]
                elif kind == "done":
                    result = Path(values[0])
        finally:
            if proc.poll() is None:
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if cancel.is_set():
            raise InterruptedError()
        if proc.returncode or failure or result is None:
            if private:
                raise RuntimeError("Model setup worker stopped. Repair dependencies or retry.")
            raise DependencyCheckError(
                failure or f"Worker exited ({proc.returncode}). Check the LichtFeld log.", "\n".join(tail)
            )
        return result
