# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Panel choices and private device prompts without an active LichtFeld window."""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import worker

worker.bootstrap()
host = SimpleNamespace(ui=SimpleNamespace(Panel=object, open_url=Mock(), set_clipboard_text=Mock()))
with patch.dict(sys.modules, {"lichtfeld": host}):
    from feedforward.panels import main_panel
    from feedforward.panels.main_panel import FeedForwardPanel


class SetupPanelTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.preferences = Path(tmp) / "model-selection.json"
        self.enterContext(patch.object(main_panel, "MODEL_PREFERENCES", self.preferences))
        self.panel = FeedForwardPanel()
        self.panel.tab = "Setup"
        self.ui = MagicMock()
        self.ui.get_content_region_avail.return_value = (200, 500)
        self.ui.get_dpi_scale.return_value = 1
        self.ui.button_styled.return_value = False
        host.ui.open_url.reset_mock()
        host.ui.set_clipboard_text.reset_mock()

    def test_custom_quality_reopens_advanced_without_resetting_values(self):
        spec = main_panel.MODELS["loopmap"]
        self.panel.options["steps"] = 5
        self.ui.combo.side_effect = [(True, 3), (False, 3), (True, 1), (True, 3)]
        self.ui.collapsing_header.side_effect = [True, False, False, True]
        with (
            patch.object(self.panel, "_draw_frame_limit"),
            patch.object(self.panel, "_draw_model_options") as fields,
        ):
            self.panel._draw_quality(self.ui, spec)
            self.assertEqual(self.ui.combo.call_args.args[0], "Model quality")
            self.assertIn("advanced settings", self.ui.combo.call_args.args[2][3])
            self.ui.collapsing_header.assert_called_once_with("Advanced model settings", True)
            first = self.ui.push_id.call_args
            self.panel._draw_quality(self.ui, spec)
            self.assertEqual(self.ui.push_id.call_args, first)
            fields.assert_called_once()
            self.assertEqual(self.panel.options["steps"], 5)
            self.panel._draw_quality(self.ui, spec)
            self.assertEqual(self.panel.options, spec.options(1))
            self.panel._draw_quality(self.ui, spec)
            self.assertNotEqual(self.ui.push_id.call_args, first)
            self.assertEqual(fields.call_count, 2)

    def test_loopmap_acceleration_only_changes_selected_option(self):
        original = self.panel.options.copy()
        self.ui.combo.return_value = True, 2
        self.ui.checkbox.side_effect = lambda label, value: (False, value)
        self.ui.input_int.side_effect = lambda label, value, *args: (False, value)
        self.ui.input_float.side_effect = lambda label, value, *args: (False, value)
        with patch.object(self.panel, "_checkpoint_fields"):
            self.panel._draw_model_options(self.ui)
        self.assertEqual(self.panel.options, dict(original, accelerate="low_vram"))
        self.assertEqual(self.panel.quality, 3)

    def test_default_models_and_method_switch(self):
        self.assertEqual(self.panel.key, "loopmap")
        self.assertTrue(self.panel.options["offload"])
        self.panel.tab = "Reconstruct"
        self.ui.combo.side_effect = [(False, 1), (False, 0), (False, 0)]
        self.assertEqual(self.panel._choose_model(self.ui).key, "loopmap")
        self.ui.combo.assert_called_with("Feedforward model", 0, ["VGGT-Omega"])
        self.ui.text_wrapped.assert_not_called()
        self.assertFalse(self.preferences.exists())
        self.ui.combo.side_effect = [(True, 0), (False, 2)]
        self.assertEqual(self.panel._choose_model(self.ui).key, "omega")
        self.assertEqual(FeedForwardPanel().key, "omega")
        self.ui.combo.side_effect = [(True, 1), (False, 0), (False, 0)]
        self.assertEqual(self.panel._choose_model(self.ui).key, "loopmap")
        self.assertEqual(self.panel.options["backend"], "loopmap")

    def test_setup_only_lists_the_active_method(self):
        self.ui.combo.side_effect = [(False, 1), (False, 0)]
        self.panel._choose_model(self.ui)
        self.ui.combo.assert_called_with("Model", 0, ["LoopMap"])
        self.ui.combo.side_effect = [(True, 0), (False, 2)]
        self.panel._choose_model(self.ui)
        self.ui.combo.assert_called_with("Model", 2, ["LingBot-Map 1.0", "LingBot-Map 2.0", "VGGT-Omega"])
        self.assertEqual(self.ui.combo.call_count, 4)

    def test_loopmap_keeps_its_backbone_and_preserves_feedforward_choice(self):
        self.panel.tab = "Reconstruct"
        self.ui.combo.side_effect = [(True, 0), (True, 1)]
        self.assertEqual(self.panel._choose_model(self.ui).key, "lingbot2")
        self.ui.combo.assert_called_with("Model", 2, ["LingBot-Map 1.0", "LingBot-Map 2.0", "VGGT-Omega"])
        self.ui.combo.side_effect = [(True, 1), (False, 0), (False, 0)]
        self.assertEqual(self.panel._choose_model(self.ui).key, "loopmap")
        self.ui.combo.assert_called_with("Feedforward model", 0, ["VGGT-Omega"])
        self.assertEqual(self.panel.options["backend"], "loopmap")
        self.assertEqual(FeedForwardPanel()._last_model["Feed-forward"], "lingbot2")
        self.ui.combo.side_effect = [(True, 0), (False, 1)]
        self.assertEqual(self.panel._choose_model(self.ui).key, "lingbot2")
        self.ui.combo.assert_called_with("Model", 1, ["LingBot-Map 1.0", "LingBot-Map 2.0", "VGGT-Omega"])

    def test_custom_frame_limit_and_return_to_automatic(self):
        spec = main_panel.MODELS["loopmap"]
        self.ui.combo.side_effect = [(True, 1), (True, 0)]
        self.ui.input_int.return_value = (True, 42)
        self.panel._draw_frame_limit(self.ui, spec)
        self.ui.combo.assert_called_with("Maximum processed frames", 0, ["Automatic", "Custom"])
        self.assertFalse(self.panel.auto_frame_count)
        self.assertEqual(self.panel.options["max_frames"], 42)
        self.panel._draw_frame_limit(self.ui, spec)
        self.assertTrue(self.panel.auto_frame_count)
        self.assertEqual(self.panel.options["max_frames"], spec.budgets[1])
        self.ui.input_int.assert_called_once()

    def test_coverage_keeps_custom_value_and_budget(self):
        self.assertEqual(self.panel.fps, 3)
        self.ui.input_float.return_value = (True, 2.75)
        for index, expected in [(0, 1.0), (1, 3.0), (2, 6.0), (3, 2.75), (1, 3.0), (3, 2.75)]:
            self.ui.combo.return_value = (True, index)
            self.panel._draw_coverage(self.ui)
            self.assertEqual(self.panel.fps, expected)
            self.assertEqual(self.panel.options["max_frames"], 120)
        self.ui.input_float.assert_called_with("Frames per second", 2.75, 0.25, 1.0, "%.2f")

    def test_coverage_shows_limit_and_ignores_image_folders(self):
        self.panel.coverage = 2
        self.panel.video_path = "input.mp4"
        self.panel._video_info = ("input.mp4", 60, 30)
        spec = main_panel.MODELS["loopmap"]
        self.panel._coverage_preview(self.ui, spec, 120)
        self.assertIn("120 views at 2 FPS", str(self.ui.text_wrapped.call_args_list))
        self.assertIn("limit caps coverage", str(self.ui.text_wrapped.call_args_list))
        self.ui.reset_mock()
        self.panel.use_image_dir = True
        self.panel._coverage_preview(self.ui, spec, 120)
        self.ui.text_wrapped.assert_not_called()

    def test_prompt_is_separate_and_copy_is_explicit(self):
        prompt = ("TEST-1234", "https://hf.co/oauth/device")
        label = self.panel._device_label = Mock()
        card = self.panel._device_card = Mock()
        card.is_class_set.return_value = False
        self.assertTrue(self.panel._draw_device_prompt(self.ui, prompt))
        label.set_text.assert_called_with(prompt[0])
        card.set_class.assert_any_call("narrow", True)
        host.ui.set_clipboard_text.assert_not_called()
        host.ui.open_url.assert_not_called()
        self.ui.button_styled.side_effect = lambda name, *_: name == "Copy code"
        self.panel._draw_device_prompt(self.ui, prompt)
        host.ui.set_clipboard_text.assert_called_once_with(prompt[0])
        self.ui.button_styled.side_effect = lambda name, *_: name == "Open Hugging Face"
        self.panel._draw_device_prompt(self.ui, prompt)
        host.ui.open_url.assert_called_once_with(prompt[1])
        self.assertNotIn(prompt[0], self.panel._status)
        card.is_class_set.return_value = True
        self.assertFalse(self.panel._draw_device_prompt(self.ui, None))
        label.set_text.assert_called_with("")

    def test_restricted_review_is_explicit_persistent_and_reversible(self):
        with patch.object(Path, "home", return_value=self.preferences.parent):
            panel = FeedForwardPanel()
            self.ui.row.return_value.__enter__.return_value.button_styled.return_value = False
            for spec in main_panel.MODELS.values():
                self.ui.checkbox.return_value = (False, False)
                if spec.key == "lingbot1":
                    self.assertTrue(panel._draw_access(self.ui, spec))
                    continue
                self.assertFalse(panel._draw_access(self.ui, spec))
                self.assertIn(spec.name, str(self.ui.text_wrapped.call_args_list))
                self.ui.checkbox.return_value = (True, True)
                self.assertTrue(panel._draw_access(self.ui, spec))
                reopened = FeedForwardPanel()
                self.assertIn(spec.key, reopened._acknowledged)
                self.ui.checkbox.return_value = (True, False)
                self.assertFalse(reopened._draw_access(self.ui, spec))
                self.assertNotIn(spec.key, FeedForwardPanel()._acknowledged)
            host.ui.open_url.assert_not_called()
