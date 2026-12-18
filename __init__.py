# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""LichtFeld Studio integration for FeedForward."""

from __future__ import annotations

import lichtfeld as lf

from .native_runtime import load_windows_python_forwarder
from .panels.main_panel import FeedForwardPanel


def on_load() -> None:
    """Register the plugin panel with LichtFeld Studio."""
    try:
        load_windows_python_forwarder()
    except OSError as exc:
        lf.log.warn(f"FeedForward could not preload LichtFeld's python3.dll: {exc}")
    try:
        lf.register_class(FeedForwardPanel)
        lf.log.info("FeedForward plugin loaded")
    except Exception as exc:  # Keep plugin errors out of the host C++ boundary.
        lf.log.error(f"FeedForward could not register its panel: {exc}")


def on_unload() -> None:
    """Stop background work and unregister the panel."""
    try:
        FeedForwardPanel.shutdown()
        lf.unregister_class(FeedForwardPanel)
        lf.log.info("FeedForward plugin unloaded")
    except Exception as exc:
        lf.log.warn(f"FeedForward unload cleanup reported: {exc}")
