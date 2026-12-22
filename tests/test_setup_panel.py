# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Panel choices and private device prompts without an active LichtFeld window."""

import os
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
        self.assertEqual(self.panel.fps, 10)
        self.ui.input_float.return_value = (True, 2.75)
        for index, expected in [(0, 3), (1, 10), (2, 20), (3, 24), (4, 2.75), (1, 10), (4, 2.75)]:
            self.ui.combo.return_value = (True, index)
            self.panel._draw_coverage(self.ui)
            self.assertEqual(self.panel.fps, expected)
            self.assertEqual(self.panel.options["max_frames"], 120)
        self.ui.input_float.assert_called_with("Frames per second", 2.75, 0.25, 1.0, "%.2f")
        self.assertEqual(self.ui.input_float.call_count, 2)

    def test_ultra_coverage_respects_source_rate(self):
        self.panel.coverage = 3
        self.panel.video_path = "input.mp4"
        self.panel._video_info = ("input.mp4", 4, 15)
        self.panel._coverage_preview(self.ui, main_panel.MODELS["loopmap"], 120)
        self.assertIn("60 views at 15 FPS", str(self.ui.text_wrapped.call_args_list))
        self.assertIn("Higher targets cannot add new views", str(self.ui.text_wrapped.call_args_list))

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

    def _clip(self, seconds=60, native=30, free=15):
        panel = self.panel
        self.enterContext(patch.dict(os.environ, {"FEEDFORWARD_LOOPMAP_DEVICE": "auto"}))
        panel.video_path = str(self.preferences.with_suffix(".mp4"))
        Path(panel.video_path).touch()
        panel._video_info = (panel.video_path, seconds, native)
        panel._hardware = dict(name="test GPU", detected=True, supported=True,
                               total_vram_gib=16, free_vram_gib=free)
        self.ui.combo.side_effect = lambda label, selected, choices: (False, selected)
        self.ui.input_int.side_effect = lambda label, value, *args: (False, value)
        panel._draw_frame_limit(self.ui, main_panel.MODELS[panel.key])
        return panel

    def test_automatic_limit_uses_next_budget_then_exact_custom_and_back(self):
        panel = self._clip(20)
        spec = main_panel.MODELS["loopmap"]
        self.assertEqual(panel.options, dict(spec.options(), max_frames=240))
        self.assertTrue(panel.auto_frame_count)
        self.assertIn("120 to 240", panel._frame_notice)
        self.assertEqual(panel._planned_count(), 200)
        panel.coverage = 3
        panel._draw_frame_limit(self.ui, spec)
        self.assertEqual(panel.options, dict(spec.options(), max_frames=480))
        self.assertFalse(panel.auto_frame_count)
        self.assertIn("Custom", panel._frame_notice)
        panel.coverage = 0
        panel._draw_frame_limit(self.ui, spec)
        self.assertEqual(panel.options, spec.options())
        self.assertTrue(panel.auto_frame_count)
        self.assertFalse(panel._frame_notice)

    def test_video_rows_keep_both_actions_in_the_same_columns(self):
        panel = self.panel
        panel.video_paths = ["a.mov", "b.mov"]
        row = self.ui.row.return_value.__enter__.return_value
        with patch.object(host.ui, "open_slam_capture_files_dialog", create=True):
            row.button_styled.side_effect = [True, False, False, False]
            panel._draw_video_sequence(self.ui)
            self.assertEqual(panel.video_paths, ["a.mov", "b.mov"])
            row.begin_disabled.assert_called_once()
            row.end_disabled.assert_called_once()
            self.assertEqual(
                [call.args for call in row.button_styled.call_args_list],
                [(label, "clip", (-1.0, 0.0)) for label in ("Move up", "Remove")] * 2,
            )
            row.button_styled.side_effect = [False, False, True, False]
            panel._draw_video_sequence(self.ui)
            self.assertEqual(panel.video_paths, ["b.mov", "a.mov"])
            row.button_styled.side_effect = [False, True, False, False]
            panel._draw_video_sequence(self.ui)
            self.assertEqual(panel.video_paths, ["a.mov"])

    def test_multiple_videos_use_each_clip_rate_for_one_frame_budget(self):
        panel = self._clip()
        panel.multi_video = True
        panel.video_paths = ["first.mp4", "second.mp4"]
        panel._video_info = (tuple(panel.video_paths), 60, ((30, 6), (30, 30)))
        panel._sync_frame_limit(main_panel.MODELS[panel.key])
        self.assertEqual(panel._target_views(), 480)
        self.assertEqual(panel.options["max_frames"], 480)
        self.assertFalse(panel.auto_frame_count)
        panel.video_paths.reverse()
        self.assertIn("Checking video", panel._start_block())

    def test_custom_fractional_and_source_fps_and_model_change(self):
        panel = self._clip(60.01, 15)
        panel.coverage = 3
        panel._sync_frame_limit(main_panel.MODELS[panel.key])
        self.assertEqual(panel.options["max_frames"], 901)
        panel.coverage, panel.custom_fps = 4, 2.75
        for spec in main_panel.MODELS.values():
            panel.key = spec.key
            panel.options = spec.options()
            panel._reset_frame_limit()
            panel._sync_frame_limit(spec)
            self.assertEqual(panel._planned_count(), 166)
            self.assertGreaterEqual(panel.options["max_frames"], 166)
        panel.use_image_dir = True
        panel._sync_frame_limit(spec)
        self.assertEqual(panel.options, spec.options())
        self.assertIsNone(panel._target_views())

    def test_manual_mismatch_survives_redraw_and_can_lower_fps(self):
        panel = self._clip()
        spec = main_panel.MODELS[panel.key]
        self.ui.input_int.side_effect = [(True, 120), (False, 120)]
        panel._draw_frame_limit(self.ui, spec)
        panel._draw_frame_limit(self.ui, spec)
        self.assertEqual(panel.options["max_frames"], 120)
        self.assertIn("mismatch", panel._start_block())
        self.ui.button_styled.side_effect = lambda label, *_: label.startswith("Lower to")
        panel._coverage_preview(self.ui, spec, 120)
        panel._sync_frame_limit(spec)
        self.assertEqual(panel.fps, 2)
        self.assertEqual(panel.options["max_frames"], 120)
        self.assertFalse(panel._start_block())

    def test_probe_wait_and_manual_edit_before_result(self):
        panel = self._clip(None)
        spec = main_panel.MODELS[panel.key]
        panel._video_info = ("other.mp4", 50, 30)
        self.assertIn("Checking video", panel._start_block())
        self.ui.combo.side_effect = [(True, 1)]
        self.ui.input_int.side_effect = [(True, 80)]
        panel._draw_frame_limit(self.ui, spec)
        panel._video_info = (panel.video_path, 20, 30)
        panel._sync_frame_limit(spec)
        self.assertEqual(panel.options["max_frames"], 80)
        self.assertIn("mismatch", panel._start_block())
        self.ui.button_styled.side_effect = lambda label, *_: label.startswith("Match limit")
        panel._coverage_preview(self.ui, spec, 80)
        self.assertEqual(panel.options["max_frames"], 200)
        self.assertFalse(panel._start_block())

    def test_memory_estimate_and_scoped_override(self):
        panel = self._clip(60)
        self.assertIn("High risk", panel._start_block())
        panel._draw_coverage(self.ui)
        labels = self.ui.combo.call_args.args[2]
        self.assertNotIn("risk", labels[0])
        self.assertIn("VRAM risk", labels[3])
        self.ui.button_styled.side_effect = lambda label, *_: label.startswith("Override")
        self.assertFalse(panel._draw_memory_guard(self.ui))
        self.assertFalse(panel._start_block())
        panel.options["resolution"] = 768
        self.assertIn("High risk", panel._start_block())
        self.assertIsNone(panel._memory_override)
        panel._hardware.update(total_vram_gib=8, free_vram_gib=7.5)
        panel.coverage = 0
        panel._sync_frame_limit(main_panel.MODELS[panel.key])
        self.assertIn("High risk", panel._start_block())
        with patch.dict(os.environ, {"FEEDFORWARD_LOOPMAP_DEVICE": "cpu"}):
            self.assertFalse(panel._start_block())

    def test_unknown_memory_and_hard_requirements(self):
        panel = self._clip(5)
        panel._hardware["free_vram_gib"] = None
        self.assertIn("verified", panel._start_block())
        panel.key = "omega"
        panel._hardware.update(supported=False, message="BF16 required")
        panel._memory_override = panel._memory_key()
        self.assertEqual(panel._start_block(), "BF16 required")

    def test_memory_suggestion_fits_and_does_not_override(self):
        panel = self._clip(60)
        self.ui.button_styled.side_effect = lambda label, *_: label.startswith("Reduce coverage")
        self.assertFalse(panel._draw_memory_guard(self.ui))
        self.assertLess(panel.fps, 10)
        self.assertGreater(panel.fps, 3)
        self.assertEqual(panel.options["max_frames"], panel._target_views())
        self.assertIsNone(panel._memory_override)
        self.assertFalse(panel._start_block())
        panel.custom_fps += 0.01
        panel._sync_frame_limit(main_panel.MODELS[panel.key])
        self.assertIn("High risk", panel._start_block())

    def test_no_duration_fallback_uses_worker_then_keeps_limit_if_unknown(self):
        panel = self._clip(None)
        panel._video_info = ("", None, None)
        with (patch.object(main_panel, "probe_video", return_value=(None, None)),
              patch.object(main_panel, "probe_worker_video", return_value=(None, None)) as probe):
            panel._draw_coverage(self.ui)
            panel._video_probe.join(5)
            probe.assert_called_once()
        spec = main_panel.MODELS[panel.key]
        panel._sync_frame_limit(spec)
        self.assertEqual(panel._planned_count(), 120)
        panel._coverage_preview(self.ui, spec, 120)
        self.assertIn("Duration unavailable", str(self.ui.text_wrapped.call_args_list))

    def test_start_rechecks_memory_and_consumes_override_once(self):
        panel = self._clip(10)
        panel._setup_reports[panel._selection()] = {"ready": True}
        low = dict(panel._hardware, free_vram_gib=4)
        with (patch.object(main_panel.licensing, "acknowledged", return_value=True),
              patch.object(panel, "_training_active", return_value=False),
              patch.object(panel, "_missing_dependencies", return_value=()),
              patch.object(panel, "_start_job") as start,
              patch.object(main_panel, "hardware_report", return_value=low),
              patch.object(main_panel, "run_worker") as run):
            panel._start_reconstruction()
            with self.assertRaisesRegex(RuntimeError, "VRAM check changed"):
                start.call_args.args[1](Mock())
            run.assert_not_called()
            start.reset_mock()
            panel._start_reconstruction()
            start.assert_not_called()
            panel._memory_override = panel._memory_key()
            panel._start_reconstruction()
            start.call_args.args[1](Mock())
            run.assert_called_once()
            self.assertIsNone(panel._memory_override)
            self.assertIn("High risk", panel._start_block())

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
