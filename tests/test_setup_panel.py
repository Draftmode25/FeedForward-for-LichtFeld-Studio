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

    def test_blur_auto_custom_and_disabled(self):
        panel, ui = self.panel, self.ui
        ui.checkbox.return_value = False, False
        panel._draw_blur_filter(ui)
        ui.combo.assert_not_called()
        ui.checkbox.return_value = True, True
        ui.combo.return_value = False, 0
        panel._draw_blur_filter(ui)
        ui.combo.assert_called_once_with("Blur threshold", 0, ["Auto", "Custom"])
        ui.input_float.assert_not_called()
        self.assertEqual(panel.blur_threshold, 0)

        ui.combo.return_value = True, 1
        ui.input_float.return_value = True, 7.5
        panel._draw_blur_filter(ui)
        self.assertEqual(panel.blur_threshold, 7.5)
        ui.combo.return_value = True, 0
        panel._draw_blur_filter(ui)
        self.assertEqual(panel.blur_threshold, 0)
        self.assertEqual(ui.input_float.call_count, 1)
        ui.combo.return_value = True, 1
        ui.input_float.return_value = True, 0
        panel._draw_blur_filter(ui)
        self.assertEqual(ui.input_float.call_args.args[1], 7.5)
        self.assertEqual(panel.blur_threshold, 0.1)
        ui.checkbox.return_value = True, False
        panel._draw_blur_filter(ui)
        self.assertEqual(panel.blur_threshold, 0)
        ui.text_wrapped.assert_not_called()

    def test_mask_defaults_and_training_mode(self):
        self.assertFalse(self.panel.auto_mask)
        self.assertNotIn("operator", self.panel._mask_settings())
        self.panel.panorama = True
        self.assertNotIn("radius", self.panel._mask_settings())
        root = self.preferences.parent
        params = SimpleNamespace(invert_masks=True)
        with patch.object(host, "optimization_params", return_value=params, create=True), \
                patch.object(host, "MaskMode", SimpleNamespace(IGNORE=7), create=True):
            self.panel._configure_masks(root)
            self.assertTrue(params.invert_masks)
            (root / "masks").mkdir()
            (root / "feedforward.json").write_text("{}")
            self.panel._configure_masks(root)
            self.assertFalse(params.invert_masks)
            self.assertEqual(params.mask_mode, 7)

    def test_cpu_allocation_error_is_not_reported_as_cuda(self):
        message = main_panel._error_message(RuntimeError("DefaultCPUAllocator: not enough memory"))
        self.assertIn("System memory", message)
        self.assertNotIn("CUDA", message)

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

    def test_source_order_and_picker_routing(self):
        panel = self.panel
        labels = ["Single video", "Multiple videos", "360 videos", "Mixed videos (regular + 360)", "Image folder"]
        with (patch.object(panel, "_draw_single_source") as single,
              patch.object(panel, "_draw_video_sequence") as multiple,
              patch.object(panel, "_draw_panorama") as panorama,
              patch.object(panel, "_draw_coverage") as coverage):
            for i in range(5):
                self.ui.combo.return_value = (True, i)
                panel._draw_source(self.ui)
                self.ui.combo.assert_called_with("Source", max(i - 1, 0), labels)
                self.assertEqual(panel.multi_video, i in (1, 2, 3))
                self.assertEqual(panel.panorama, i in (2, 3))
                self.assertEqual(panel.mixed_video, i == 3)
                self.assertEqual(panel.use_image_dir, i == 4)
            self.assertEqual(single.call_count, 2)
            self.assertEqual(multiple.call_count, 3)
            self.assertEqual(panorama.call_count, 2)
            self.assertEqual(coverage.call_count, 4)

    def _source_picker(self):
        panel = self.panel
        self.enterContext(patch.object(panel, "_draw_panorama"))
        self.enterContext(patch.object(panel, "_draw_coverage"))
        self.enterContext(patch.object(host.ui, "open_slam_capture_files_dialog", create=True))
        self.enterContext(patch.object(host.ui, "open_video_file_dialog", create=True))
        self.enterContext(patch.object(host.ui, "open_folder_dialog", create=True))
        row = self.ui.row.return_value.__enter__.return_value
        row.button_styled.return_value = False

        def switch(kind):
            self.ui.combo.return_value = (True, kind)
            panel._draw_source(self.ui)
            return panel.image_dir if panel.use_image_dir else panel._video_source()

        return switch

    def test_source_switch_filters_both_types_and_restores_mixed_order(self):
        switch = self._source_picker()
        panel = self.panel
        switch(3)
        panel._add_sequence_videos(["sky.mp4"], True)
        panel._add_sequence_videos(["walk.mov", "detail.mp4"], False)
        panel._add_sequence_videos(["street.mp4"], True)
        self.assertEqual(switch(2), ("sky.mp4", "street.mp4"))
        self.assertEqual(switch(0), "walk.mov")
        self.assertEqual(switch(1), ("walk.mov", "detail.mp4"))
        panel.image_dir = "photos"
        self.assertEqual(switch(4), "photos")
        self.assertEqual(switch(3), ("sky.mp4", "walk.mov", "detail.mp4", "street.mp4"))
        self.assertEqual(panel._panorama_settings()["panorama_clips"], [1, 4])
        self.assertEqual(switch(4), "photos")
        self.assertEqual(switch(2), ("sky.mp4", "street.mp4"))
        self.assertEqual(FeedForwardPanel().video_paths, [])
        self.assertFalse(self.preferences.exists())

    def test_single_and_360_pickers_populate_mixed_source(self):
        switch = self._source_picker()
        self.ui.button_styled.side_effect = lambda name, *_: name in ("Select video", "Add videos")
        host.ui.open_video_file_dialog.return_value = "walk.mov"
        host.ui.open_slam_capture_files_dialog.return_value = ["sky.mp4"]
        self.assertEqual(switch(0), "walk.mov")
        self.assertEqual(switch(2), ("sky.mp4",))
        self.assertEqual(switch(3), ("walk.mov", "sky.mp4"))
        self.ui.button_styled.side_effect = None
        row = self.ui.row.return_value.__enter__.return_value
        host.ui.open_video_file_dialog.return_value = "replacement.mov"
        row.button_styled.side_effect = lambda name, *_: name == "Replace"
        self.assertEqual(switch(0), "replacement.mov")
        self.assertEqual(switch(1), ("replacement.mov",))
        self.assertEqual(switch(3), ("replacement.mov", "sky.mp4"))
        row.button_styled.side_effect = lambda name, *_: name == "Remove"
        self.assertEqual(switch(0), "")
        row.button_styled.side_effect = None
        self.assertEqual(switch(1), ())
        self.assertEqual(switch(2), ("sky.mp4",))
        self.assertEqual(switch(3), ("sky.mp4",))

    def test_filtered_move_and_remove_preserve_hidden_slots(self):
        switch = self._source_picker()
        panel = self.panel
        panel._add_sequence_videos(["a.mp4"], False)
        panel._add_sequence_videos(["sky.mp4"], True)
        panel._add_sequence_videos(["b.mp4"], False)
        row = self.ui.row.return_value.__enter__.return_value
        row.button_styled.side_effect = [False, False, True, False]
        self.assertEqual(switch(1), ("b.mp4", "a.mp4"))
        row.button_styled.side_effect = None
        self.assertEqual(switch(3), ("b.mp4", "sky.mp4", "a.mp4"))
        row.button_styled.side_effect = [False, True]
        self.assertEqual(switch(2), ())
        row.button_styled.side_effect = None
        self.assertEqual(switch(3), ("b.mp4", "a.mp4"))
        self.assertEqual(panel._panorama_clips(), [])
        self.assertEqual(switch(0), "b.mp4")

    def test_masking_defaults_only_reset_on_source_change(self):
        panel = self.panel
        for method in ("_draw_single_source", "_draw_video_sequence", "_draw_panorama", "_draw_coverage"):
            self.enterContext(patch.object(panel, method))
        ready = self.enterContext(patch.object(main_panel.mask_models, "ready", return_value=False))
        self.ui.checkbox.side_effect = lambda label, value: (False, value)
        self.ui.input_float.side_effect = self.ui.input_int.side_effect = lambda label, value, *args: (False, value)
        self.ui.collapsing_header.side_effect = lambda label, default=False: default

        def draw(kind, changed=True):
            self.ui.combo.side_effect = lambda label, i, items: (changed, kind) if label == "Source" else (False, i)
            panel._draw_source(self.ui)
            panel._draw_masking(self.ui)
            return self.ui.push_id.call_args

        draw(0, False)
        self.assertFalse(panel.auto_mask)
        self.assertFalse(panel._mask_expanded)
        first = draw(2)
        self.assertTrue(panel.auto_mask)
        self.ui.collapsing_header.assert_called_with("Automatic masking", True)
        self.assertNotIn("operator", panel._mask_settings())
        self.assertNotIn("radius", panel._mask_settings(existing=True))
        ready.assert_called_once()
        self.ui.checkbox.side_effect = lambda label, value: (True, False)
        self.assertEqual(draw(2, False), first)
        self.assertFalse(panel.auto_mask)
        self.ui.collapsing_header.side_effect = lambda *args: False
        self.assertEqual(draw(2, False), first)
        self.assertFalse(panel._mask_expanded)
        self.ui.checkbox.side_effect = lambda label, value: (False, value)
        self.ui.collapsing_header.side_effect = lambda label, default=False: default
        for kind in (1, 0, 4):
            panel.auto_mask = panel._mask_expanded = True
            self.assertNotEqual(draw(kind), first)
            self.ui.collapsing_header.assert_called_with("Automatic masking", False)
            self.assertFalse(panel.auto_mask)
            self.assertNotEqual(draw(2), first)
            self.assertTrue(panel.auto_mask and panel._mask_expanded)

    def test_masking_uses_installed_preset_and_precedes_model(self):
        panel = self.panel
        panel._refresh_hardware_pending = False
        panel.blur_filter = False
        for method in ("_draw_video_sequence", "_draw_panorama", "_draw_coverage", "_draw_quality",
                       "_draw_memory_guard", "_button", "_coverage_preview"):
            self.enterContext(patch.object(panel, method, return_value=False))
        self.enterContext(patch.object(panel, "_choose_model", return_value=main_panel.MODELS["loopmap"]))
        self.enterContext(patch.object(main_panel.mask_models, "ready", return_value=True))
        self.ui.combo.side_effect = [(True, 2), (False, 0)]
        self.ui.path_input.return_value = False, panel.output_dir
        self.ui.checkbox.side_effect = lambda label, value: (False, value)
        self.ui.collapsing_header.return_value = False
        panel._draw_reconstruct(self.ui)
        self.assertEqual(panel._mask_settings()["model"], "balanced")
        labels = [c.args[0] for c in self.ui.method_calls if c[0] in ("checkbox", "collapsing_header", "heading")]
        self.assertLess(labels.index("Skip blurry frames"), labels.index("Automatic masking"))
        self.assertLess(labels.index("Automatic masking"), labels.index("Reconstruction model"))

    def test_masking_setup_is_separate_from_reconstruction_method(self):
        panel = self.panel
        self.ui.combo.side_effect = [(True, 2), (True, 2)]
        with patch.object(panel, "_setup_button", return_value=False) as button:
            panel._draw_setup(self.ui)
            self.assertIn("SAM 2.1 Tiny model and license", [c.args[1] for c in button.call_args_list])
        self.assertEqual(self.ui.combo.call_args_list[0].args[2], ["Feed-forward", "Iterative", "Masking"])
        self.assertEqual(self.ui.combo.call_args_list[1].args[2], [
            "Lightweight (PP-HumanSeg INT8 BQ)", "Balanced (PP-HumanSeg FP32)",
            "Detailed (SAM 2.1 Tiny + PP-HumanSeg)"])
        self.assertEqual(panel.key, "loopmap")
        self.assertEqual(panel.mask_options["model"], "sam")
        self.assertFalse(self.preferences.exists())
        self.ui.combo.side_effect = [(True, 1), (False, 0)]
        self.assertEqual(panel._choose_model(self.ui, setup=True).key, "loopmap")
        self.assertFalse(panel._setup_masking)

    def test_single_video_and_image_folder_use_full_width_native_pickers(self):
        panel = self.panel
        row = self.ui.row.return_value.__enter__.return_value
        self.ui.button_styled.return_value = True
        for folder, dialog, attr, label, path in (
            (False, "open_video_file_dialog", "video_path", "Select video", "clips/example.MOV"),
            (True, "open_folder_dialog", "image_dir", "Select image folder", "photos/room"),
        ):
            panel.use_image_dir = folder
            with patch.object(host.ui, dialog, create=True, side_effect=[path, "", "new/" + path]) as picker:
                panel._draw_single_source(self.ui)
                self.ui.button_styled.assert_called_with(label, "clip", (-1.0, 0.0))
                self.assertEqual(getattr(panel, attr), path)
                row.button_styled.side_effect = [True, False, True, False, False, True]
                panel._draw_single_source(self.ui)
                self.assertEqual(getattr(panel, attr), path)
                row.button_styled.assert_any_call("Replace", "clip", (-1.0, 0.0))
                row.button_styled.assert_any_call("Remove", "clip", (-1.0, 0.0))
                panel._draw_single_source(self.ui)
                self.assertEqual(getattr(panel, attr), "new/" + path)
                panel._draw_single_source(self.ui)
                self.assertEqual(getattr(panel, attr), "")
                self.assertEqual(picker.call_count, 3)
        self.ui.path_input.assert_not_called()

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

    def test_mixed_mode_counts_only_360_frames_as_rigs(self):
        panel = self._clip()
        panel.panorama = panel.multi_video = panel.mixed_video = True
        panel.coverage = 0
        panel._add_sequence_videos(["regular.mp4"], False)
        self.assertIn("at least one regular video and one stitched 360 video", panel._start_block())
        panel._add_sequence_videos(["pano.mp4"], True)
        panel._video_info = (panel._video_source(), 30, ((20, 30), (10, 30)))
        self.assertEqual(panel._target_views(), 30)
        self.assertEqual(panel._planned_count(), 20 + 10 * 8)
        self.assertEqual(panel._panorama_settings()["panorama_clips"], [2])
        panel.video_paths.reverse()
        self.assertEqual(panel._panorama_settings()["panorama_clips"], [1])

    def test_360_coverage_defaults_and_custom_are_separate_from_ordinary_video(self):
        panel = self._clip(20)
        panel.coverage, panel.custom_fps = 4, 12.5
        panel.panorama = panel.multi_video = True
        panel._add_sequence_videos([panel.video_path], True)
        panel._video_info = (tuple(panel.video_paths), 20, ((20, 30),))
        panel._draw_coverage(self.ui)
        labels = self.ui.combo.call_args.args[2]
        self.assertEqual([name.split(" (VRAM")[0] for name in labels],
                         ["Low (1 FPS)", "Medium (2 FPS)", "Dense (3 FPS)", "Ultra detailed (4 FPS)", "Custom"])
        self.assertEqual(panel.fps, 2)
        self.assertEqual(panel._planned_count(), 320)
        panel.coverage = 2
        self.assertEqual(panel.fps, 3)
        self.assertEqual(panel._planned_count(), 480)
        panel.coverage, panel.custom_fps = 4, 0.75
        panel.panorama = False
        self.assertEqual(panel.fps, 12.5)
        panel.panorama = True
        self.assertEqual(panel.fps, 0.75)

    def test_ram_monitor_refreshes_and_warns_without_blocking(self):
        panel = self.panel
        with (patch.object(main_panel, "monotonic", side_effect=[10., 10.5, 11., 12.]),
              patch.object(main_panel, "system_ram_gib", side_effect=[(20, 32), (2, 32), None]) as read):
            panel._draw_system_ram(self.ui)
            panel._draw_system_ram(self.ui)
            read.assert_called_once()
            self.ui.text_colored.assert_not_called()
            panel._draw_system_ram(self.ui)
            self.assertEqual(self.ui.text_colored.call_args.args[0], "Low system RAM")
            panel._draw_system_ram(self.ui)
            self.assertIn("unavailable", self.ui.text_wrapped.call_args.args[0])

    def test_long_inference_reports_time_since_update_without_guessing_progress(self):
        panel = self.panel
        panel._begin_stage("Reconstruction")
        panel._progress = 0.35
        with (patch.object(panel, "_busy", return_value=True),
              patch.object(main_panel, "monotonic", return_value=panel._job_started_at + 45),
              patch.object(main_panel, "system_ram_gib", return_value=(17, 32))):
            panel._draw_status(self.ui)
        self.ui.progress_bar.assert_called_once_with(0.35, "35%")
        self.assertIn("45s ago", str(self.ui.text_wrapped.call_args_list))
        self.assertIn("17.0 of 32.0 GiB", str(self.ui.text_wrapped.call_args_list))

    def test_panorama_presets_update_view_budget_and_vram_without_changing_fps(self):
        panel = self._clip(7)
        panel.panorama = panel.multi_video = True
        panel._add_sequence_videos(["a.mp4"], True)
        panel._video_info = (tuple(panel.video_paths), 27, ((27, 30),))
        original_model = panel.options.copy()
        self.ui.checkbox.side_effect = lambda label, value: (False, value)
        self.ui.combo.side_effect = [(False, 1), (True, 2), (True, 0), (True, 1)]
        panel._draw_panorama(self.ui)
        label, selected, choices = self.ui.combo.call_args.args
        self.assertEqual((label, selected), ("360 extraction", 1))
        self.assertEqual(choices, ["Fast (6 views)", "Balanced (8 views)", "Detailed (10 views) (VRAM risk)", "Custom"])
        self.assertEqual(panel.pano_options, main_panel.PANORAMA_DEFAULTS)
        self.assertEqual(panel._planned_count(), 432)
        self.assertFalse(panel._start_block())
        panel._draw_panorama(self.ui)
        self.assertEqual(panel._planned_count(), 540)
        self.assertEqual(panel.pano_options["pano_size"], 768)
        self.assertIn("High risk", panel._start_block())
        panel._memory_override = panel._memory_key()
        panel._draw_panorama(self.ui)
        self.assertEqual(panel._planned_count(), 324)
        self.assertEqual(panel.pano_options["pano_size"], 384)
        self.assertEqual(panel.pano_options["pano_fov"], 110)
        self.assertFalse(panel._start_block())
        self.assertIsNone(panel._memory_override)
        panel._draw_panorama(self.ui)
        self.assertEqual(panel.pano_options, main_panel.PANORAMA_DEFAULTS)
        self.ui.input_int.assert_not_called()
        self.ui.input_float.assert_not_called()
        self.assertEqual(panel.options, original_model)
        self.assertEqual(panel.fps, 2)

    def test_custom_panorama_starts_from_preset_and_remembers_edits(self):
        panel = self.panel
        panel.panorama = panel.multi_video = True
        self.ui.combo.side_effect = [(True, 0), (True, 3), (True, 1), (True, 3)]
        self.ui.checkbox.side_effect = [(False, True), (False, True), (True, False), (False, False)]
        self.ui.input_int.side_effect = [(True, 9), (True, 0), (True, 3), (True, 640),
                                         (False, 9), (False, 0), (False, 3), (False, 640)]
        self.ui.input_float.side_effect = [(True, 85.), (True, 12.), (False, 85.), (False, 12.)]
        panel._draw_panorama(self.ui)
        panel._draw_panorama(self.ui)
        self.assertEqual([call.args[:2] for call in self.ui.input_int.call_args_list],
                         [("Side views", 4), ("Top views", 1), ("Bottom views", 1), ("View size (px)", 384)])
        self.assertEqual([call.args[:2] for call in self.ui.input_float.call_args_list],
                         [("Side FOV (degrees)", 110.), ("Side pitch (degrees)", 0.)])
        self.assertTrue(panel.pano_options["pano_rig"])
        panel._draw_panorama(self.ui)
        self.ui.checkbox.assert_called_with("Constrain 360 rig", True)
        self.assertEqual(panel.pano_options, dict(main_panel.PANORAMA_DEFAULTS, pano_rig=False))
        self.assertIn("Rig off", str(self.ui.text_wrapped.call_args_list))
        panel._draw_panorama(self.ui)
        self.assertEqual(panel._view_multiplier(), 12)
        self.assertIn("12 views per frame (9 side, 0 top, 3 bottom)", str(self.ui.text_wrapped.call_args_list))
        self.assertEqual(self.ui.input_int.call_args.args[1], 640)
        self.assertEqual(self.ui.input_float.call_args.args[1], 12.)
        self.assertEqual(panel.pano_options, dict(pano_count=9, pano_top=0, pano_bottom=3, pano_size=640, pano_fov=85.,
                                                  pano_pitch=12., pano_rig=False))

    def test_panorama_preview_and_memory_override(self):
        panel = self._clip(free=6)
        panel.panorama = panel.multi_video = True
        panel._add_sequence_videos(["a.mp4", "b.mp4"], True)
        panel._video_info = (panel._video_source(), 15, ((5, 30), (10, 30)))
        panel._clip_sizes = ((1920, 960), (1920, 1080))
        self.ui.input_float.side_effect = lambda label, value, *args: (False, value)
        self.ui.checkbox.side_effect = lambda label, value: (False, value)
        panel._draw_panorama(self.ui)
        self.assertTrue(panel.pano_options["pano_rig"])
        self.assertEqual(panel._planned_count(), 240)
        self.assertIn("memory", panel._start_block())
        with patch.object(panel, "_button", return_value=False):
            self.assertFalse(panel._draw_memory_guard(self.ui))
        text = " ".join(call.args[0] for call in self.ui.text_wrapped.call_args_list)
        self.assertIn("clip 2 is 1920 x 1080", text)
        self.assertIn("30 frames x 8 views = 240 images", text)
        panel._memory_override = panel._memory_key()
        self.assertFalse(panel._start_block())
        panel.pano_options["pano_count"] = 8
        self.assertIn("memory", panel._start_block())
        panel._add_sequence_videos(["regular.mp4"], False)
        panel.panorama = False
        panel._video_info = (("regular.mp4",), 15, ((15, 30),))
        self.assertEqual(panel._planned_count(), 150)

    def test_zero_bottom_views_never_silently_switch_to_side_detection(self):
        panel = self._clip()
        panel.panorama = panel.multi_video = panel.auto_mask = True
        panel.pano_options.update(pano_top=0, pano_bottom=0)
        panel.mask_options["ground_only"] = True
        self.assertEqual(panel._view_multiplier(), 6)
        self.assertIn("bottom view", panel._start_block())
        self.assertTrue(panel._mask_settings()["ground_only"])

    def test_panorama_expansion_triggers_vram_warning_and_suggests_safe_rate(self):
        panel = self._clip()
        panel.multi_video = True
        panel.video_paths = ["a.mp4", "b.mp4"]
        panel._video_info = (tuple(panel.video_paths), 30, ((10, 1), (20, 30)))
        spec = main_panel.MODELS[panel.key]
        panel._sync_frame_limit(spec)
        self.assertEqual(panel._planned_count(), 210)
        self.assertFalse(panel._start_block())
        panel.panorama = True
        panel._add_sequence_videos(["pano1.mp4", "pano2.mp4"], True)
        panel._video_info = (("pano1.mp4", "pano2.mp4"), 30, ((10, 1), (20, 30)))
        panel.coverage, panel.custom_fps = 4, 10
        self.ui.input_float.side_effect = lambda label, value, *args: (False, value)
        self.assertEqual(panel._planned_count(), 1680)
        self.assertIn("High risk", panel._start_block())
        panel._draw_coverage(self.ui)
        labels = self.ui.combo.call_args.args[2]
        self.assertNotIn("risk", labels[0])
        self.assertIn("VRAM risk", labels[3])
        self.assertIn("VRAM risk", labels[4])
        self.ui.button_styled.side_effect = lambda label, *_: label.startswith("Reduce coverage")
        self.assertFalse(panel._draw_memory_guard(self.ui))
        self.assertEqual(panel.fps, 2.35)
        self.assertEqual(panel._planned_count(), 57 * 8)
        self.assertFalse(panel._start_block())
        self.assertIsNone(panel._memory_override)
        panel.custom_fps += 0.01
        self.assertIn("High risk", panel._start_block())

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

    def test_restart_and_checkpoint_changes_do_not_require_a_setup_visit(self):
        panel = self._clip(3)
        panel.tab = "Reconstruct"
        panel._acknowledged.update(("loopmap", "omega"))
        with (patch.object(main_panel.licensing, "acknowledged", return_value=True),
              patch.object(panel, "_training_active", return_value=False),
              patch.object(panel, "_missing_dependencies", return_value=()),
              patch.object(panel, "_start_job") as start,
              patch.object(main_panel, "hardware_report", return_value=panel._hardware),
              patch.object(main_panel, "run_worker") as run):
            for key in ("loopmap", "omega"):
                panel.key = key
                spec = main_panel.MODELS[key]
                panel.options = spec.options()
                for offline, path in ((False, ""), (True, ""), (True, panel.video_path)):
                    with self.subTest(backend=key, offline=offline, manual=bool(path)):
                        panel.offline, panel.local_checkpoint = offline, path
                        self.assertFalse(panel._setup_reports)
                        self.assertFalse(panel._needs_model_setup(spec))
                        panel._start_reconstruction()
                        start.assert_called_once_with("Reconstruction", unittest.mock.ANY)
                        start.call_args.args[1](Mock())
                        run.assert_called_once()
                        self.assertEqual(run.call_args.args[0]["checkpoint"], path)
                        self.assertEqual(run.call_args.args[0]["offline"], offline)
                        self.assertEqual(panel.tab, "Reconstruct")
                        start.reset_mock()
                        run.reset_mock()

    def test_checkpoint_failure_returns_to_setup_and_clears_stale_report(self):
        panel = self._clip(3)
        panel.tab = "Reconstruct"
        selection = panel._selection()
        panel._setup_reports[selection] = {"ready": True}
        with (patch.object(main_panel.licensing, "acknowledged", return_value=True),
              patch.object(panel, "_training_active", return_value=False),
              patch.object(panel, "_missing_dependencies", return_value=()),
              patch.object(panel, "_start_job") as start,
              patch.object(main_panel, "hardware_report", return_value=panel._hardware),
              patch.object(main_panel, "run_worker", side_effect=main_panel.CheckpointRequired("Cache incomplete")),
              patch.object(panel, "_refresh_hardware"), patch.object(panel, "_draw_setup"),
              patch.object(panel, "_apply_import_viewport"), patch.object(panel, "_draw_status"),
              patch.object(panel, "_draw_section_picker")):
            panel._start_reconstruction()
            start.call_args.args[1](Mock())
            self.assertIsNone(panel._finished_dataset)
            self.assertEqual(panel._status, "Cache incomplete")
            panel.draw(self.ui)
            self.assertEqual(panel.tab, "Setup")
            self.assertNotIn(selection, panel._setup_reports)

    def test_missing_receipt_or_worker_still_requires_setup(self):
        panel = self._clip(3)
        panel._setup_reports[panel._selection()] = {"ready": True}
        with (patch.object(panel, "_refresh_hardware"), patch.object(panel, "_start_job") as start,
              patch.object(main_panel.licensing, "acknowledged") as ack,
              patch.object(panel, "_missing_dependencies") as missing):
            for reviewed, packages in ((False, ()), (True, ("Python environment",))):
                ack.return_value = reviewed
                missing.return_value = packages
                panel.tab = "Reconstruct"
                panel._start_reconstruction()
                self.assertEqual(panel.tab, "Setup")
                start.assert_not_called()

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

    def test_panorama_launch_recheck_uses_all_projected_views(self):
        panel = self._clip(25)
        panel.multi_video = panel.panorama = True
        panel._add_sequence_videos([panel.video_path], True)
        panel._video_info = (tuple(panel.video_paths), 25, ((25, 30),))
        panel._setup_reports[panel._selection()] = {"ready": True}
        # 50 source frames still fit after free VRAM falls. 400 projected views do not.
        low = dict(panel._hardware, free_vram_gib=11)
        self.assertFalse(main_panel.memory_warning(panel.options, 50, low))
        self.assertFalse(panel._start_block())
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
