# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline tests for the LoopMap adapter and the isolated environment upgrade."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import worker

worker.bootstrap()
from feedforward import installer
from feedforward.backends import LOOPMAP_ACCELERATION, MODELS, validate
from feedforward.backends.loopmap import _memory_options


class LoopMapTests(TestCase):
    def setUp(self):
        self.spec = MODELS["loopmap"]
        self.settings = self.spec.options()
        self.memory = Mock(side_effect=SimpleNamespace)
        self.memory.from_preset.return_value = SimpleNamespace(chunk_tokens=16384)

    def test_auto_and_legacy_settings_keep_chunk_and_offload(self):
        self.assertEqual(self.settings.pop("accelerate"), "auto")
        validate(self.settings)
        result = _memory_options(self.settings, self.memory)
        self.assertTrue(result.quantize_weights)
        self.assertEqual(result.chunk_tokens, 32768)
        self.assertEqual(result.host_offload_above_patches, 0)

    def test_low_vram_respects_smaller_chunks(self):
        self.settings.update(accelerate="low_vram", offload=False)
        result = _memory_options(self.settings, self.memory)
        self.assertEqual(result.chunk_tokens, 16384)
        self.assertIsNone(result.host_offload_above_patches)
        self.settings["chunk_tokens"] = 8192
        self.assertEqual(_memory_options(self.settings, self.memory).chunk_tokens, 8192)

    def test_off_disables_quantization_and_respects_memory_toggle(self):
        self.settings.update(accelerate="off")
        self.assertFalse(_memory_options(self.settings, self.memory).quantize_weights)
        self.settings.update(efficient=False)
        self.assertEqual(_memory_options(self.settings, self.memory), "off")

    def test_preset_validation(self):
        for mode in LOOPMAP_ACCELERATION:
            validate(dict(self.settings, accelerate=mode))
        with self.assertRaisesRegex(ValueError, "acceleration"):
            validate(dict(self.settings, accelerate="invalid"))

    def test_upgrade_checks_source_even_when_package_versions_match(self):
        with TemporaryDirectory() as tmp, patch.object(installer, "environment", return_value=Path(tmp)):
            exe = installer.interpreter("loopmap")
            exe.parent.mkdir()
            exe.touch()
            site = Path(tmp) / ("Lib/site-packages" if os.name == "nt" else "lib/python3.12/site-packages")
            for folder in [*self.spec.imports, "huggingface_hub-2.7.0.dist-info", "loopmap-1.0.0.dist-info"]:
                (site / folder).mkdir(parents=True, exist_ok=True)
            source = site / "loopmap-1.0.0.dist-info/direct_url.json"
            source.write_text('{"url":"old.zip"}')
            self.assertIn("pinned LoopMap", installer.missing_dependencies("loopmap"))
            source.write_text('{"url":"' + self.spec.archive + '"}')
            self.assertEqual(installer.missing_dependencies("loopmap"), ())

    def test_optional_compiler_failure_still_installs_pinned_backend(self):
        def run(command, **kwargs):
            if "triton-windows==3.4.0.post21" in command:
                raise RuntimeError("no compatible wheel")

        with (
            patch("feedforward.licensing.require_ack"),
            patch.object(installer, "hardware_report", return_value=dict(name="test", message="", supported=True, detected=True)),
            patch.object(installer, "interpreter", return_value=Path(__file__)),
            patch.object(installer, "_run", side_effect=run) as runner,
        ):
            installer.install_dependencies(Event(), Mock(), "loopmap", uv=__file__)
        commands = [call.args[0] for call in runner.call_args_list]
        self.assertEqual(any("triton-windows==3.4.0.post21" in cmd for cmd in commands), os.name == "nt")
        self.assertIn("--reinstall-package", commands[-2])
        self.assertIn(self.spec.archive, commands[-2])
        self.assertIn("check", commands[-1])
