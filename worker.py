# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Isolated entry point for a single job. No LichtFeld imports or scene access."""

import contextlib
import json
from pathlib import Path
import sys
import threading
import types


def bootstrap():
    # Load the wrapper under a stable name even for a renamed marketplace ZIP.
    package = types.ModuleType("feedforward")
    package.__path__ = [str(Path(__file__).resolve().parent)]
    sys.modules["feedforward"] = package
    from feedforward.native_runtime import load_windows_python_forwarder

    load_windows_python_forwarder()


def check(key, refine):
    import importlib
    from feedforward.backends import MODELS
    import torch

    from feedforward.compute import select

    target = select(torch, key)
    for module in MODELS[key].imports + (["pycolmap"] if refine else []):
        importlib.import_module(module)
    importlib.import_module("feedforward.backends." + key).check_imports()
    print(MODELS[key].name, torch.__version__, target, "ready")


def main():
    bootstrap()
    if sys.argv[1:2] in (["probe"], ["probe-size"]):
        from feedforward.extraction import probe_video

        size = [] if sys.argv[1] == "probe-size" else None
        duration, fps = probe_video(Path(json.load(sys.stdin)), dimensions=size)
        print(json.dumps([duration, fps, size] if size is not None else [duration, fps]))
        return
    if sys.argv[1:2] == ["check"]:
        check(sys.argv[2], sys.argv[3] == "refine")
        return

    settings = json.loads(sys.stdin.readline())
    signal = Path(sys.argv[1])
    cancel = threading.Event()
    peaks = {}

    def listen():
        from feedforward.installer import system_ram_gib, system_commit_gib
        import time
        next_sample = 0
        while not cancel.wait(0.2):
            if signal.exists():
                cancel.set()
            if time.monotonic() >= next_sample and "setup_action" not in settings:
                next_sample = time.monotonic() + 1
                for label, reading in (("used_ram_gib", system_ram_gib()), ("commit_gib", system_commit_gib())):
                    if reading:
                        value = reading[1] - reading[0] if label == "used_ram_gib" else reading[0]
                        peaks[label] = max(value, peaks.get(label, 0))

    threading.Thread(target=listen, daemon=True).start()
    pipe = sys.stdout

    def send(*values):
        print("FF_EVENT " + json.dumps(values), flush=True, file=pipe)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            if "mask_action" in settings:
                from feedforward.masking import execute
                result = execute(settings, cancel, lambda f, m: send("progress", f, m), signal.parent)
                send("done", str(result))
                return
            if "setup_action" in settings:
                from feedforward.model_access import execute

                report = execute(
                    settings,
                    json.loads(sys.stdin.readline()),
                    cancel,
                    lambda f, m: send("progress", f, m),
                    on_device=lambda code, url: send("device", code, url),
                )
                send("setup", report)
                return
            from feedforward.pipeline import run_pipeline

            output = run_pipeline(
                settings, cancel, lambda f, m: send("progress", f, m), staging=signal.parent, memory_peaks=peaks
            )
        send("done", str(output))
    except Exception as exc:
        if "setup_action" in settings:
            sys.exit(1)
        from feedforward.backends import CheckpointRequired
        from feedforward.privacy import redact
        kind = "checkpoint_required" if isinstance(exc, CheckpointRequired) else "error"
        send(kind, redact(str(exc)) or type(exc).__name__)
        sys.exit(1)


if __name__ == "__main__":
    main()
