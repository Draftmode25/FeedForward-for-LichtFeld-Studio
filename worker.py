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

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Select a CUDA device with native BF16 support.")
    if torch.cuda.get_device_properties(0).total_memory < 7.75 * 1024**3:
        raise RuntimeError("Select a GPU with at least 8 GiB VRAM.")
    for module in MODELS[key].imports + (["pycolmap"] if refine else []):
        importlib.import_module(module)
    importlib.import_module("feedforward.backends." + key).check_imports()
    print(MODELS[key].name, torch.__version__, torch.cuda.get_device_name(0), "ready")


def main():
    bootstrap()
    if sys.argv[1:2] == ["check"]:
        check(sys.argv[2], sys.argv[3] == "refine")
        return

    settings = json.loads(sys.stdin.readline())
    signal = Path(sys.argv[1])
    cancel = threading.Event()

    def listen():
        while not cancel.wait(0.2):
            if signal.exists():
                cancel.set()

    threading.Thread(target=listen, daemon=True).start()
    pipe = sys.stdout

    def send(*values):
        print("FF_EVENT " + json.dumps(values), flush=True, file=pipe)

    try:
        with contextlib.redirect_stdout(sys.stderr):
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
                settings, cancel, lambda f, m: send("progress", f, m), staging=signal.parent
            )
        send("done", str(output))
    except Exception as exc:
        if "setup_action" in settings:
            sys.exit(1)
        from feedforward.privacy import redact
        send("error", redact(str(exc)) or type(exc).__name__)
        sys.exit(1)


if __name__ == "__main__":
    main()
