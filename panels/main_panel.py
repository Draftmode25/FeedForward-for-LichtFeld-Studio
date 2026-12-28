# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Panel for creating or opening a FeedForward dataset."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import re
import threading
from collections.abc import Callable
from html import escape
from pathlib import Path
from time import monotonic
from typing import Any

import lichtfeld as lf

from .. import licensing, masking, mask_models
from ..panorama import DEFAULTS as PANORAMA_DEFAULTS, POLE_FOV, validate_panorama, view_count
from ..privacy import redact
from ..backends import CheckpointRequired, LOOPMAP_ACCELERATION, MODELS, QUALITY, Progress, estimate_gib, validate
from ..extraction import VIDEO_EXTENSIONS, probe_video, sample_rate
from ..installer import (
    DependencyCheckError,
    ESTIMATED_ENV_GIB,
    LOW_FREE_VRAM_GIB,
    MINIMUM_VRAM_GIB,
    RECOMMENDED_FREE_GIB,
    hardware_report,
    install_dependencies,
    storage_report,
    system_ram_gib,
    system_commit_gib,
    missing_dependencies,
)
from ..runtime import probe_worker_video, run_setup, run_worker
from .frame_plan import frame_budget, matching_fps, memory_warning, required_views, suggested_rate, uses_nvidia

COVERAGE = (("Low", 3.0), ("Medium", 10.0), ("Dense", 20.0), ("Ultra detailed", 24.0), ("Custom", None))
PANORAMA_COVERAGE = (("Low", 1.0), ("Medium", 2.0), ("Dense", 3.0), ("Ultra detailed", 4.0), ("Custom", None))
PANORAMA_PRESETS = (
    ("Fast", dict(PANORAMA_DEFAULTS, pano_count=4, pano_fov=110.0, pano_size=384)),
    ("Balanced", PANORAMA_DEFAULTS),
    ("Detailed", dict(PANORAMA_DEFAULTS, pano_count=8, pano_size=768)),
)
MODEL_PREFERENCES = Path.home() / ".lichtfeld/feedforward/model-selection.json"


def _model_selection():
    """Restore only known model IDs. No credentials, inputs or checkpoint paths."""
    preferred = {"Feed-forward": "omega", "Iterative": "loopmap"}
    try:
        saved = json.loads(MODEL_PREFERENCES.read_text(encoding="utf8"))
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        saved = {}
    for method in preferred:
        key = saved.get(method)
        if isinstance(key, str) and key in MODELS and MODELS[key].method == method:
            preferred[method] = key
    return preferred["Feed-forward" if saved.get("active") == "Feed-forward" else "Iterative"], preferred


DEPTH_MARKER = ".lingbot_depth"
GEOMETRY_PRESETS = ("Balanced", "Nearby surfaces", "Distant surfaces")
LINGBOT_REVISION = MODELS["lingbot2"].revision
MIN_POINT_SIZE = 0.001
MIN_FRUSTUM_SCALE = 0.01
TABS = ("Reconstruct", "Open Dataset", "Setup")
DEPTH_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
LINGBOT_NOTICES_URL = (
    f"https://github.com/Robbyant/lingbot-map-v2/blob/{LINGBOT_REVISION}/LICENSES/THIRD_PARTY.md"
)


def _generated_dataset(path: Path) -> bool:
    sparse = path / "sparse" / "0"
    return (path / "images").is_dir() and all(
        (sparse / name).is_file() for name in ("cameras.txt", "images.txt", "points3D.txt")
    )


def _dataset_root(path: Path) -> Path:
    """Accept the dataset root or a common COLMAP folder selected inside it."""
    if path.name.lower() == "0" and path.parent.name.lower() == "sparse":
        return path.parent.parent
    if path.name.lower() in {"images", "sparse"}:
        parent = path.parent
        if any(
            (parent / folder / name).is_file()
            for folder in (Path(), Path("sparse"), Path("sparse/0"))
            for name in ("cameras.txt", "cameras.bin")
        ):
            return parent
    return path


def _short_message(message: str) -> str:
    line = " ".join(redact(message).split())
    return line if len(line) <= 180 else line[:177] + "..."


def _error_message(exc: Exception) -> str:
    message = exc.summary if isinstance(exc, DependencyCheckError) else str(exc).strip() or type(exc).__name__
    if "defaultcpuallocator" in message.lower() or "alloc_cpu.cpp" in message.lower():
        return "System memory allocation failed. Close other apps, lower FPS or select Fast model quality. Check committed memory and page file space."
    if "Ninja build failed" in message:
        return "FlashInfer could not build a CUDA kernel. Check your CUDA compiler and Visual Studio tools."
    if "out of memory" in message.lower():
        return "CUDA ran out of memory. Close other GPU apps or use fewer frames and lower resolution where available."
    return _short_message(message)


class FeedForwardPanel(lf.ui.Panel):
    id = "lingbot_map2_sfm.panel"
    label = "Feed Forward"
    order = 80
    template = "rmlui/im_mode_panel.rml"
    style = """
        #feedforward-navigation {
            display: flex;
            gap: 8dp;
            width: 100%;
            margin-bottom: 4dp;
        }
        #feedforward-navigation.compact { display: none; }
        #feedforward-navigation button { white-space: nowrap; }
        #feedforward-device {
            display: none;
            margin: 10dp 0;
            padding: 12dp 6dp;
            border: 1dp #558dd0;
            border-radius: 5dp;
            background-color: #1c3048;
            color: #e1edff;
            text-align: center;
        }
        #feedforward-device.visible { display: block; }
        #feedforward-code {
            margin-top: 6dp;
            color: #ffffff;
            font-size: 32dp;
            font-weight: bold;
            line-height: 40dp;
            word-break: break-word;
        }
        #feedforward-device.narrow #feedforward-code { font-size: 22dp; line-height: 30dp; }
        #im-root .setting-row > .prop-label {
            width: 84dp;
            min-width: 0;
            max-width: 224dp;
            white-space: normal;
            word-break: break-word;
            overflow: visible;
            text-overflow: clip;
            line-height: 16dp;
        }
        #im-root.labels-medium .setting-row > .prop-label { width: 132dp; }
        #im-root.labels-large .setting-row > .prop-label { width: 176dp; }
        #im-root.labels-wide .setting-row > .prop-label { width: 224dp; }
        #im-root .im-line > .btn--clip {
            text-align: center;
            line-height: 20dp;
            padding: 3dp 6dp;
            margin-top: 2dp;
            margin-bottom: 6dp;
            white-space: nowrap;
        }
        #im-root .btn--success {
            text-align: center;
            line-height: 20dp;
            padding: 3dp 12dp;
            white-space: normal;
        }
    """
    update_policy = "interval"
    update_interval_ms = 250

    _active_panel: "FeedForwardPanel | None" = None

    def __init__(self) -> None:
        self.tab = "Reconstruct"
        self._form_root = None
        self._navigation = None
        self._tab_buttons: dict[str, Any] = {}
        self._device_prompt = None
        self._device_card = self._device_label = None
        self._code_copied = False
        self.video_path = ""
        self.multi_video = False
        self.panorama = False
        self.mixed_video = False
        self.pano_preset = 1
        self.pano_options = PANORAMA_DEFAULTS.copy()
        self._custom_panorama = None
        self._clip_sizes = ()
        # One session-only sequence. Source modes filter it without losing order.
        self.video_paths = []
        self.panorama_paths = set()
        self._pending_video_path = ""
        self.mixed_add_panorama = False
        self.image_dir = ""
        previous = Path.home() / "LingBotMap2_Output"
        self.output_dir = str(previous if previous.is_dir() else Path.home() / "FeedForward_Output")
        self.dataset_path = ""
        self.use_image_dir = False
        self.force_new_dataset = False
        self.key, self._last_model = _model_selection()
        self.quality = 1
        self._advanced_epoch = 0
        self.options = MODELS[self.key].options()
        self.adaptive = self.refine = self.outliers = False
        self.stride, self.support, self.voxel, self.tolerance = 1, 0, 0.0, 0.05
        self.mask_dir = ""
        self.auto_mask = False
        self._mask_expanded = False
        self._mask_epoch = 0
        self._setup_masking = False
        self.mask_options = masking.DEFAULTS.copy()
        self._remove_mask_key = None
        self._preview_ready = None
        self._report = None
        self._refresh_hardware_pending = True
        self.local_checkpoint = ""
        self.local_config = ""
        self.offline = False
        # Keep normal video and 360 choices independent, even when returning to Custom.
        self._coverage = {False: 1, True: 1}
        self._custom_fps = {False: COVERAGE[1][1], True: PANORAMA_COVERAGE[1][1]}
        self._video_info = ("", None, None)
        self._probe_backend = None
        self._video_probe = None
        self.blur_filter = False
        self.custom_blur = False
        self.custom_sharpness = 5.0
        self._reset_frame_limit()
        self.point_budget = 100_000
        self.conf_threshold = 1.5
        self.geometry_preset = 0
        self.write_depth_maps = True
        self.use_normals = True
        self.auto_level = True
        self.use_existing_depth = True

        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._cancel = threading.Event()
        self._job = ""
        self._status = ""
        self._progress = 0.0
        self._job_started_at = 0.0
        self._last_progress_at = 0.0
        self._job_elapsed: float | None = None
        self._failed = False
        self._pending_error: str | None = None
        self._finished_dataset: tuple[Path, bool, bool] | None = None
        self._pending_viewport: tuple[Path, int] | None = None
        self._viewport_subscription: int | None = None

        self._dependencies_cache = None
        self._setup_reports = {}
        self._pending_checkpoint = None
        self._acknowledged = {
            key for key, spec in MODELS.items() if licensing.restricted(spec) and self._receipt(spec).is_file()
        }
        self._hardware: dict[str, object] | None = None
        self._ram = None
        self._commit = None
        self._next_ram_check = 0.0
        self._hardware_thread: threading.Thread | None = None
        self._storage: dict[str, object] | None = None
        self._storage_checked_at = 0.0
        self._recent_datasets: list[Path] = []
        FeedForwardPanel._active_panel = self

    def on_mount(self, doc: Any) -> None:
        root = doc.get_element_by_id("im-root")
        if root is None:
            return
        self._form_root = root
        parent = root.parent()
        if parent is None:
            return
        navigation = parent.insert_before("div", root)
        if navigation is None:
            return
        navigation.set_id("feedforward-navigation")
        navigation.set_class("compact", True)
        self._navigation = navigation
        for tab in TABS:
            button = navigation.append_child("button")
            button.set_class("btn", True)
            button.set_text(tab)
            button.add_event_listener("click", lambda _event, name=tab: self._select_tab(name))
            self._tab_buttons[tab] = button
        self._sync_tab_buttons()

        # A retained element can use a larger font than immediate-mode labels.
        card = parent.insert_before("div", root)
        if card is not None:
            card.set_id("feedforward-device")
            card.append_child("div").set_text("Hugging Face sign-in code")
            self._device_label = card.append_child("div")
            self._device_label.set_id("feedforward-code")
            self._device_card = card

    def on_unmount(self, _doc: Any) -> None:
        self._device_card = self._device_label = None
        self._tab_buttons.clear()
        self._navigation = None
        self._form_root = None

    @classmethod
    def shutdown(cls) -> None:
        panel = cls._active_panel
        if panel is not None:
            with panel._lock:
                panel._cancel.set()

            panel._clear_import_viewport()
            cls._active_panel = None

    def _status_changed(self, message: str, *, failed: bool = False) -> None:
        with self._lock:
            self._status = message
            self._failed = failed

    def _missing_dependencies(self) -> tuple[str, ...]:
        if self._dependencies_cache is not None:
            return self._dependencies_cache
        self._dependencies_cache = missing_dependencies(self.key, self.refine)
        return self._dependencies_cache

    def _busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _begin_stage(self, name: str) -> None:
        with self._lock:
            self._job = name
            self._status = "Starting " + name.lower() + "..."
            self._progress = 0.0
            self._failed = False
            self._job_started_at = monotonic()
            self._last_progress_at = self._job_started_at
            self._job_elapsed = None

    def _start_job(self, name: str, work: Callable[[Progress], None]) -> None:
        self._report = None
        self._cancel.clear()
        self._begin_stage(name)

        def progress(fraction: float, message: str) -> None:
            with self._lock:
                self._progress = max(self._progress, min(1.0, fraction))
                self._last_progress_at = monotonic()
                self._status = _short_message(message)

        def worker() -> None:
            try:
                work(progress)
            except InterruptedError:
                self._status_changed(f"{self._job} cancelled.")
            except Exception as exc:
                with self._lock:
                    self._pending_error = (
                        f"FeedForward {self._job.lower()} failed: {type(exc).__name__}: {exc}"
                    )
                    self._status = _error_message(exc)
                    self._failed = True
            finally:
                with self._lock:
                    self._job_elapsed = monotonic() - self._job_started_at

        self._worker = threading.Thread(target=worker, name=f"feedforward-{name.lower()}", daemon=True)
        self._worker.start()

    def _training_active(self) -> bool:
        state = str(lf.trainer_state()).lower()
        return state in {"training", "running", "paused", "starting", "stopping", "initializing"}

    def _needs_model_setup(self, spec, *, launching=False):
        # Setup reports are session-local. The worker verifies cached or manual
        # weights before inference, including on the first run after a restart.
        if licensing.restricted(spec):
            reviewed = licensing.acknowledged(spec) if launching else spec.key in self._acknowledged
            if not reviewed:
                return True
        if not spec.gated:
            return False
        return any(name != "pycolmap" for name in self._missing_dependencies())

    def _start_reconstruction(self) -> None:
        if self._busy():
            return
        spec = MODELS[self.key]
        if self._needs_model_setup(spec, launching=True):
            self._select_tab("Setup")
            self._status_changed("Complete model setup first. Your reconstruction settings are preserved.")
            return
        source = self.image_dir.strip() if self.use_image_dir else self._video_source()
        output = self.output_dir.strip()
        if not source or not output:
            self._status_changed("Choose your input and an output folder.", failed=True)
            return
        try:
            source_paths = [Path(path).expanduser() for path in (source if isinstance(source, tuple) else (source,))]
            if not all(path.is_dir() if self.use_image_dir else path.is_file() for path in source_paths):
                self._status_changed("The source folder or video could not be found.", failed=True)
                return
            if isinstance(source, tuple) and len({path.resolve() for path in source_paths}) != len(source):
                self._status_changed("Remove duplicate videos from the sequence.", failed=True)
                return

        except (OSError, ValueError, RuntimeError) as exc:
            self._status_changed(f"Check the source and output paths. {_error_message(exc)}", failed=True)
            return
        if self._training_active():
            self._status_changed("Stop training before starting reconstruction.", failed=True)
            return
        reason = self._start_block()
        if reason:
            self._status_changed(reason, failed=True)
            return
        needs_install = bool(self._missing_dependencies())
        if needs_install and not self._check_install_storage():
            return

        settings = {
            "input_path": list(source) if isinstance(source, tuple) else source,
            "input_is_images": self.use_image_dir,
            **self.options,
            "output_dir": output,
            "fresh": self.force_new_dataset,
            "adaptive": self.adaptive,
            "stride": self.stride,
            "support": self.support,
            "voxel": self.voxel,
            "outliers": self.outliers,
            "mask_dir": self.mask_dir.strip(),
            "tolerance": self.tolerance,
            "refine": self.refine,
            "checkpoint": self.local_checkpoint.strip(),
            "config": self.local_config.strip(),
            "offline": self.offline,
            "fps": 3.0 if self.use_image_dir else self.fps,
            "blur_filter": self.blur_filter,
            "blur_threshold": self.blur_threshold,
            "point_budget": self.point_budget,
            "conf_threshold": self.conf_threshold,
            "geometry_preset": GEOMETRY_PRESETS[self.geometry_preset],
            "write_depth_maps": self.write_depth_maps,
            "auto_level": self.auto_level,
        }
        if self.panorama:
            settings.update(self._panorama_settings())
        if self.auto_mask:
            settings["auto_mask"] = self._mask_settings()

        try:
            validate(settings)
        except (ValueError, OSError) as exc:
            self._status_changed(str(exc), failed=True)
            return
        use_depth = self.write_depth_maps
        use_normals = self.use_normals
        selection = self._selection()
        target = self._target_views()
        count = self._planned_count()
        overridden = self._memory_override == self._memory_key()
        self._memory_override = None

        def reconstruct(progress: Progress) -> None:
            if needs_install:
                self._install_for_session(progress, settings["backend"], settings["refine"])
                self._begin_stage("Reconstruction")
                # Check again on the UI thread after a long installation.
                ready = threading.Event()
                active = []

                def check():
                    try:
                        active.append(self._training_active())
                    finally:
                        ready.set()

                schedule = getattr(lf.ui, "schedule_on_ui_thread", None)
                if schedule:
                    schedule(check)
                else:
                    check()  # Older hosts expose trainer_state directly.
                while not ready.wait(0.2):
                    if self._cancel.is_set():
                        raise InterruptedError()
                if not active or active[0]:
                    raise RuntimeError("Stop training before starting reconstruction.")
                if not settings["input_is_images"] and target is None and isinstance(source, str):
                    duration, native = probe_worker_video(settings["backend"], source_paths[0].resolve())
                    if duration:
                        self._video_info = (source, duration, native)
                        if required_views(duration, settings["fps"], native) > settings["max_frames"]:
                            raise RuntimeError("Video duration is now available. Review the updated frame limit.")
            if self._cancel.is_set():
                raise InterruptedError()
            # Installation or other applications may have changed free memory.
            if uses_nvidia(settings["backend"], self._hardware or {}):
                hardware = hardware_report()
                self._hardware = hardware
                if settings["backend"] != "loopmap" and hardware.get("supported") is False:
                    raise RuntimeError(str(hardware["message"]))
                warning = memory_warning(settings, count, hardware)
                if warning and not overridden:
                    raise RuntimeError("VRAM check changed. Review the memory warning before starting again.")
            if self._cancel.is_set():
                raise InterruptedError()
            if settings.get("fastforks"):
                from ..backends.accelerator import install
                install(settings, self._cancel, progress)
            try:
                dataset = run_worker(settings, self._cancel, progress)
            except CheckpointRequired as exc:
                with self._lock:
                    self._pending_checkpoint = selection
                    self._status = str(exc)
                    self._failed = True
                return
            if self._cancel.is_set():
                raise InterruptedError()
            with self._lock:
                self._finished_dataset = (dataset, use_depth, use_normals)
                self._status = "Dataset ready. Opening in LichtFeld..."
                self._progress = 1.0

        self._start_job("Installation" if needs_install else "Reconstruction", reconstruct)

    def _install_for_session(self, progress: Progress, key, refine) -> None:
        install_dependencies(self._cancel, progress, key, refine)
        with self._lock:
            if self._cancel.is_set():
                raise InterruptedError("Dependency installation cancelled")
            self._dependencies_cache = None
            if not self._video_info[1]:
                self._probe_backend = None

    def _check_install_storage(self) -> bool:
        if not self._check_storage(force=True):
            self._status_changed("Could not check free disk space.", failed=True)
            return False
        if self._storage and not self._storage["package_sufficient"]:
            self._status_changed(
                f"Free about {ESTIMATED_ENV_GIB:g} GiB on the plugin drive before installing.", failed=True
            )
            return False
        return True

    def _start_install(self) -> None:
        if self._busy() or not self._check_install_storage():
            return

        key, refine = self.key, self.refine

        def install(progress: Progress) -> None:
            self._install_for_session(progress, key, refine)
            self._setup_reports.clear()
            self._status_changed("Dependencies verified. Checking model setup next.")

        self._start_job("Installation", install)

    def _refresh_hardware(self) -> None:
        if self._hardware_thread and self._hardware_thread.is_alive():
            return
        self._memory_override = None

        def probe() -> None:
            try:
                self._hardware = hardware_report()
            except Exception as exc:
                self._hardware = {"message": "Could not check NVIDIA hardware."}
                with self._lock:
                    self._pending_error = f"FeedForward hardware check failed: {exc}"

        self._hardware_thread = threading.Thread(target=probe, name="feedforward-hardware-check", daemon=True)
        self._hardware_thread.start()

    def _check_storage(self, *, force: bool = False) -> bool:
        if force or monotonic() - self._storage_checked_at >= 10.0:
            self._storage_checked_at = monotonic()
            try:
                self._storage = storage_report(self.output_dir)
            except OSError:
                self._storage = None
        return self._storage is not None

    def _refresh_datasets(self) -> None:
        try:
            parent = Path(self.output_dir).expanduser()
            self._recent_datasets = sorted(
                (path for path in parent.iterdir() if _generated_dataset(path)),
                key=lambda path: (-path.stat().st_mtime, path.name.casefold()),
            )[:20]
        except OSError:
            self._recent_datasets = []

    def _open_dataset(self, path: str | Path, *, use_depth: bool, use_normals: bool) -> None:
        if not str(path).strip():
            self._status_changed("Choose a dataset folder.", failed=True)
            return
        try:
            dataset = _dataset_root(Path(path).expanduser().resolve())
            validator = getattr(getattr(lf, "io", None), "is_dataset_path", None) or getattr(
                lf, "is_dataset_path", None
            )
            valid = validator(str(dataset)) if validator else _generated_dataset(dataset)
            if not valid:
                self._status_changed(
                    "Choose the dataset folder that contains the images and camera data.", failed=True
                )
                return
            if self._training_active():
                self._status_changed("Stop the current training run before opening a dataset.", failed=True)
                return

            depth_detail = self._configure_training_depth(dataset, use_depth)
            mask_detail = self._configure_masks(dataset)
            normal_detail = self._configure_training_normals(use_normals)
            self._watch_import_viewport(dataset)
            lf.load_file(str(dataset), is_dataset=True)
            self.dataset_path = str(dataset)
            self._read_report(dataset)
            self._status_changed(
                " ".join(
                    part
                    for part in (f"Opening {dataset.name} in LichtFeld.", depth_detail, normal_detail, mask_detail)
                    if part
                )
            )
            lf.log.info("FeedForward requested dataset import")
        except Exception as exc:
            self._clear_import_viewport()
            self._status_changed(f"Could not open dataset. {_error_message(exc)}", failed=True)
            lf.log.error(redact(f"FeedForward could not open dataset: {exc}"))

    def _configure_masks(self, dataset):
        if not (dataset / "masks").is_dir() or not (dataset / "feedforward.json").is_file():
            return ""
        try:
            params = lf.optimization_params()
            params.mask_mode = lf.MaskMode.IGNORE
            params.invert_masks = False
            return "Training masks set to Ignore."
        except (AttributeError, RuntimeError, ValueError, TypeError):
            return "Set mask mode to Ignore and turn off Invert masks before training."

    def _watch_import_viewport(self, dataset: Path) -> None:
        self._clear_import_viewport()
        generation = getattr(lf, "get_scene_generation", None)
        if generation is None:
            return
        self._pending_viewport = (dataset, generation())
        try:
            self._viewport_subscription = lf.ui.store.subscribe(
                "import_overlay_state", self._import_state_changed
            )
        except (AttributeError, RuntimeError, ValueError):
            # Older hosts can still apply the settings on the next panel draw.
            pass

    def _clear_import_viewport(self) -> None:
        subscription = self._viewport_subscription
        self._viewport_subscription = None
        self._pending_viewport = None
        if subscription is not None:
            lf.ui.store.unsubscribe(subscription)

    def _import_state_changed(self, state: dict[str, Any]) -> None:
        pending = self._pending_viewport
        if pending is None or state["active"] or state["path"] != pending[0].name:
            return
        if state["success"] and state["progress"] >= 1.0:
            self._apply_import_viewport()
        elif state["error"]:
            self._clear_import_viewport()

    def _apply_import_viewport(self) -> None:
        if self._pending_viewport is None:
            return
        dataset, previous_generation = self._pending_viewport
        try:
            if lf.get_scene_generation() == previous_generation:
                return
            current = lf.dataset_params().data_path
            if not current or Path(current).resolve() != dataset:
                self._clear_import_viewport()
                return
            # LichtFeld resets the point size when it finishes dataset import.
            self._configure_masks(dataset)
            # Adjust the new scene only after that reset has happened.
            settings = lf.get_render_settings()
            if settings is None:
                return
            settings.voxel_size = MIN_POINT_SIZE
            settings.camera_frustum_scale = MIN_FRUSTUM_SCALE
        except Exception as exc:
            lf.log.warn(f"FeedForward could not adjust the imported dataset's viewport: {exc}")
        self._clear_import_viewport()

    def _configure_training_depth(self, dataset: Path, use_depth: bool) -> str:
        lingbot_depth = (dataset / "depths" / DEPTH_MARKER).is_file()
        has_depth = any(
            file.is_file() and file.suffix.lower() in DEPTH_EXTENSIONS
            for folder in (dataset / "depths", dataset / "depth")
            if folder.is_dir()
            for file in folder.rglob("*")
        )
        if not has_depth and not _generated_dataset(dataset):
            return ""
        try:
            optimization = lf.optimization_params()
            if not hasattr(optimization, "use_depth_loss"):
                return "This LichtFeld build lacks depth training support." if has_depth and use_depth else ""
            if lingbot_depth and use_depth and has_depth:
                if hasattr(optimization, "depth_loss_mode"):
                    optimization.depth_loss_mode = "ssi-depth"
                if hasattr(optimization, "depth_auto_generate"):
                    optimization.depth_auto_generate = False
            optimization.use_depth_loss = use_depth and has_depth
            if use_depth and has_depth:
                if getattr(optimization, "depth_loss_weight", 1.0) <= 0:
                    return "Set Depth Loss Weight above zero to use the depth maps."
                return "Depth supervision enabled."
        except Exception as exc:
            lf.log.warn(f"FeedForward could not configure depth supervision: {exc}")
            return "Check Use Depth Loss in the training settings." if has_depth and use_depth else ""
        return ""

    def _configure_training_normals(self, enabled: bool) -> str:
        try:
            optimization = lf.optimization_params()
            if not hasattr(optimization, "normal_auto_generate") or not hasattr(
                optimization, "use_normal_loss"
            ):
                return "This LichtFeld build lacks automatic normals." if enabled else ""
            optimization.normal_auto_generate = enabled
            if enabled and optimization.normal_loss_weight <= 0:
                optimization.normal_loss_weight = 0.005  # LichtFeld's default normal loss weight.
            optimization.use_normal_loss = enabled
        except Exception as exc:
            lf.log.warn(f"FeedForward could not configure normal supervision: {exc}")
            return "Check normal supervision in the training settings." if enabled else ""
        return "Missing normals will be generated at training start." if enabled else ""

    @staticmethod
    def _tooltip(ui: Any, message: str) -> None:
        if hasattr(ui, "set_tooltip"):
            ui.set_tooltip(message)

    @staticmethod
    def _button(ui: Any, label: str, style: str = "secondary", *, full_width: bool = False) -> bool:
        styled = getattr(ui, "button_styled", None)
        if full_width:
            size = (-1.0, 0.0)
            return styled(label, style, size) if styled else ui.button(label, size)
        return styled(label, style) if styled else ui.button(label)

    def _select_tab(self, tab: str) -> None:
        if tab == self.tab:
            return
        self.tab = tab
        self._setup_masking = False
        self._remove_mask_key = None
        self._sync_tab_buttons()
        if tab == "Open Dataset":
            self._refresh_datasets()
        elif tab == "Setup":
            self._refresh_hardware()

    def _sync_tab_buttons(self) -> None:
        # Update existing elements so selection and keyboard focus survive clicks.
        for name, button in self._tab_buttons.items():
            active = name == self.tab
            button.set_class("btn--primary", active)
            button.set_class("btn--secondary", not active)
            button.set_attribute("aria-pressed", "true" if active else "false")

    def _draw_section_picker(self, ui: Any) -> None:
        available = getattr(ui, "get_content_region_avail", lambda: (0.0, 0.0))
        line_height = getattr(ui, "get_text_line_height", lambda: 0.0)
        width = available()[0]
        if self._form_root is not None:
            dpi = getattr(ui, "get_dpi_scale", lambda: 1.0)()
            label_width = width / (dpi or 1.0)
            self._form_root.set_class("labels-medium", 244 <= label_width < 350)
            self._form_root.set_class("labels-large", 350 <= label_width < 450)
            self._form_root.set_class("labels-wide", label_width >= 450)
        compact = width < max(320.0, 22 * line_height())
        if self._navigation is not None:
            self._navigation.set_class("compact", compact)
        if compact or self._navigation is None:
            changed, index = ui.combo("Section", TABS.index(self.tab), list(TABS))
            if changed and 0 <= index < len(TABS):
                self._select_tab(TABS[index])

    def _save_selection(self):
        try:
            MODEL_PREFERENCES.parent.mkdir(parents=True, exist_ok=True)
            content = dict(self._last_model, active=MODELS[self.key].method)
            temp = MODEL_PREFERENCES.with_suffix(".tmp")
            temp.write_text(json.dumps(content), encoding="utf8")
            temp.replace(MODEL_PREFERENCES)
        except OSError:
            self._status_changed(
                "Model choices are available only for this session. Check folder permissions."
            )

    def _model_picker(self, ui, method, label):
        keys = [spec.key for spec in MODELS.values() if spec.method == method]
        selected = self._last_model.get(method, keys[0])
        ui.push_id(method)
        try:
            changed, index = ui.combo(label, keys.index(selected), [MODELS[k].name for k in keys])
        finally:
            ui.pop_id()
        return keys[index] if changed and not self._busy() and 0 <= index < len(keys) else selected

    def _choose_model(self, ui, *, setup=False):
        current = MODELS[self.key].method
        methods = list(dict.fromkeys(spec.method for spec in MODELS.values()))
        if setup:
            methods.append("Masking")
            if self._setup_masking:
                current = "Masking"
        changed, index = ui.combo("Method", methods.index(current), methods)
        method = methods[index] if changed and not self._busy() and 0 <= index < len(methods) else current
        if setup:
            self._setup_masking = method == "Masking"
            if self._setup_masking:
                return None
        self._remove_mask_key = None
        with ui.column():
            key = self._model_picker(ui, method, "Model")
        if key != self.key:
            self.key = key
            self._last_model[method] = key
            self.quality = 1
            self.options = MODELS[key].options()
            self._reset_frame_limit()
            self.local_checkpoint = self.local_config = ""
            self._dependencies_cache = None
            self._status_changed("")
            self.conf_threshold = 1.5
            self._save_selection()
        spec = MODELS[self.key]
        if self.tab == "Reconstruct" and spec.key == "loopmap":
            # This is the fixed backbone, independent of the saved standalone choice.
            ui.combo("Feedforward model", 0, [MODELS["omega"].name])
            self._tooltip(ui, "Built into the LoopMap checkpoint.")
        else:
            ui.text_wrapped(spec.description)
        return spec

    def _draw_quality(self, ui, spec):
        choices = [*QUALITY[:3], "Custom (edit advanced settings)"]
        if self._hardware and (self.use_image_dir or self._target_views()):
            for index in range(3):
                settings = spec.options(index)
                count = self._target_views() or settings["max_frames"]
                if memory_warning(settings, count * self._view_multiplier(), self._hardware):
                    choices[index] += " (VRAM risk)"
        changed, idx = ui.combo("Model quality", self.quality, choices)
        if changed:
            self.quality = idx
            if idx < 3:
                self.options = spec.options(idx)
                self._reset_frame_limit()
            else:
                # LichtFeld only reads default_open when creating a header.
                # Recreate just this header on explicit selection, never while typing.
                self._advanced_epoch += 1
        with ui.column():
            self._draw_frame_limit(ui, spec)
        with ui.column():
            ui.push_id(f"advanced-{self._advanced_epoch}")
            try:
                expanded = ui.collapsing_header("Advanced model settings", self.quality == 3)
            finally:
                ui.pop_id()
        with ui.column():
            if expanded:
                self._draw_model_options(ui)

    def _draw_model_options(self, ui):
        s = self.options

        def control(key, label):
            value = s[key]
            if isinstance(value, bool):
                changed, val = ui.checkbox(label, value)
            elif isinstance(value, int):
                changed, val = ui.input_int(label, value, 1, 10)
            else:
                changed, val = ui.input_float(label, value, 0.01, 0.1, "%.3f")
            if changed:
                s[key] = val
                self.quality = 3

        if self.key in ("omega", "loopmap"):
            changed, enabled = ui.checkbox("Fastforks (experimental)", s.get("fastforks", False))
            if changed:
                self.quality = 3
                if enabled:
                    s["fastforks"] = True
                else:
                    s.pop("fastforks", None)
            if enabled:
                ui.text_wrapped("NVIDIA CUDA only. First use downloads optional packages and kernels. "
                                "Meta research terms still apply. Results and memory use may vary.")
                if self.key == "loopmap":
                    ui.text_wrapped("No RAM offload or token chunking. Start with a short clip.")
        if self.key in ("lingbot1", "lingbot2"):
            control("keyframe_interval", "Persistent frame interval")
            self._tooltip(ui, "0 selects cache frames automatically. This does not skip training images.")
            if self.key == "lingbot2":
                with ui.column():
                    if not s["keyframe_interval"]:
                        control("cache_frames", "Automatic cache budget")
                control("compact_weights", "BF16 backbone weights")
            else:
                control("camera_iterations", "Camera head iterations")
        if self.key in ("omega", "loopmap"):
            control("resolution", "Inference resolution")
            self._tooltip(ui, "Multiple of 16. Long side unless using Omega's balanced pixel budget.")
        if self.key == "omega":
            modes = ["max_size", "balanced"]
            changed, idx = ui.combo(
                "Resize policy", modes.index(s["resize_mode"]), ["Long side", "Balanced pixels"]
            )
            if changed:
                s["resize_mode"] = modes[idx]
                self.quality = 3
            if not s.get("fastforks"):
                control("autocast", "BF16 mixed precision")
        if self.key == "loopmap" and not s.get("fastforks"):
            changed, idx = ui.combo(
                "Acceleration",
                LOOPMAP_ACCELERATION.index(s.get("accelerate", "auto")),
                ["Auto", "Balanced", "Low VRAM", "Sparse", "Off"],
            )
            self._tooltip(ui, "Auto uses available acceleration. Sparse may affect accuracy. Off disables acceleration.")
            if changed:
                s["accelerate"] = LOOPMAP_ACCELERATION[idx]
                self.quality = 3
        if self.key == "loopmap":
            control("steps", "Maximum passes")
            control("adaptive_stop", "Adaptive stopping")
            with ui.column():
                if s["adaptive_stop"]:
                    control("cutoff", "Latent RMSE cutoff")
        if self.key == "loopmap" and not s.get("fastforks"):
            control("efficient", "Memory-efficient inference")
            with ui.column():
                if s["efficient"]:
                    control("offload", "Offload to system RAM")
                    control("chunk_tokens", "Tokens per chunk")
                    self._tooltip(ui, "Use 8192 or more. Smaller chunks reduce working memory.")
        self._checkpoint_fields(ui)

    def _checkpoint_fields(self, ui):
        _, self.offline = ui.checkbox("Cached weights only", self.offline)
        _, self.local_checkpoint = ui.path_input(
            "Official checkpoint", self.local_checkpoint, folder_mode=False
        )
        self._tooltip(
            ui, "Leave blank to use the pinned Hugging Face checkpoint. Use only trusted official files."
        )
        if self.key == "lingbot2" and self.local_checkpoint:
            _, self.local_config = ui.path_input("Matching config JSON", self.local_config, folder_mode=False)

    @property
    def coverage_choices(self):
        return PANORAMA_COVERAGE if self.panorama else COVERAGE

    @property
    def coverage(self):
        return self._coverage[self.panorama]

    @coverage.setter
    def coverage(self, index):
        self._coverage[self.panorama] = index

    @property
    def custom_fps(self):
        return self._custom_fps[self.panorama]

    @custom_fps.setter
    def custom_fps(self, value):
        self._custom_fps[self.panorama] = value

    @property
    def fps(self):
        rate = self.coverage_choices[self.coverage][1]
        return self.custom_fps if rate is None else rate

    def _video_source(self):
        if self.multi_video:
            return tuple(self._sequence_paths())
        return self.video_path.strip()

    def _sequence_paths(self):
        if self.mixed_video:
            return self.video_paths
        return [path for path in self.video_paths if (path in self.panorama_paths) == self.panorama]

    def _panorama_clips(self):
        return [i for i, path in enumerate(self.video_paths, 1) if path in self.panorama_paths]

    def _change_single_video(self, path):
        previous = self.video_path
        if path == previous:
            return
        if path in self.panorama_paths:
            self._status_changed("This clip is already selected as a 360 video.", failed=True)
            return
        if previous in self.video_paths:
            index = self.video_paths.index(previous)
            if not path:
                self.video_paths.pop(index)
            elif path in self.video_paths:
                # Choosing another selected regular clip puts it first without duplicating it.
                other = self.video_paths.index(path)
                self.video_paths[index], self.video_paths[other] = path, previous
            else:
                self.video_paths[index] = path
        elif path:
            # Single video may be empty after removing just one of several regular clips.
            if path in self.video_paths:
                self.video_paths.remove(path)
            first = next((i for i, clip in enumerate(self.video_paths) if clip not in self.panorama_paths),
                         len(self.video_paths))
            self.video_paths.insert(first, path)
        self.video_path = path

    def _panorama_settings(self):
        settings = dict(self.pano_options, panorama=True)
        if self.mixed_video:
            settings["panorama_clips"] = self._panorama_clips()
        return settings

    def _view_multiplier(self):
        return max(1, view_count(self.pano_options)) if self.panorama else 1

    def _draw_single_source(self, ui):
        folder = self.use_image_dir
        path = self.image_dir if folder else self.video_path
        picker = getattr(lf.ui, "open_folder_dialog" if folder else "open_video_file_dialog", None)
        if picker is None:
            # Older hosts can still browse through the legacy path control.
            _, path = ui.path_input("Image folder" if folder else "Video file", path, folder_mode=folder)
        else:
            if path:
                ui.text_wrapped(Path(path).name or path)
                self._tooltip(ui, path)
                with ui.row() as row:
                    browse = self._button(row, "Replace", "clip", full_width=True)
                    if self._button(row, "Remove", "clip", full_width=True):
                        path = ""
            else:
                label = "Select image folder" if folder else "Select video"
                browse = self._button(ui, label, "clip", full_width=True)
            if browse:
                selected = picker("Select image folder", path) if folder else picker()
                if selected:
                    if folder or Path(selected).suffix.lower() in VIDEO_EXTENSIONS:
                        path = selected
                    else:
                        self._status_changed("Choose an MP4, MOV, MKV or AVI video.", failed=True)
        if folder:
            self.image_dir = path
        else:
            self._change_single_video(path.strip())

    def _draw_panorama(self, ui):
        options = self.pano_options
        ui.text_wrapped("Use stitched 2:1 clips. More views per frame increase VRAM and system RAM use.")
        custom = len(PANORAMA_PRESETS)
        choices = [*PANORAMA_PRESETS, ("Custom", self._custom_panorama or options)]
        labels = []
        frames = self._target_views() or self.options["max_frames"]
        for name, preset in choices:
            views = max(1, view_count(preset))
            label = name if name == "Custom" else f"{name} ({views} views)"
            images = self._mixed_image_count(self.fps, views) if self.mixed_video else frames * views
            if self._hardware and self._sequence_paths() and memory_warning(self.options, images, self._hardware):
                label += " (VRAM risk)"
            labels.append(label)
        changed, index = ui.combo("360 extraction", self.pano_preset, labels)
        if changed and 0 <= index <= custom:
            self.pano_preset = index
            # Rig fitting happens after inference and is independent of extraction.
            options.update(choices[index][1], pano_rig=options["pano_rig"])
        with ui.column():
            if self.pano_preset == custom:
                before = options.copy()
                _, options["pano_count"] = ui.input_int("Side views", options["pano_count"], 1, 2)
                _, options["pano_top"] = ui.input_int("Top views", options["pano_top"], 1, 2)
                _, options["pano_bottom"] = ui.input_int("Bottom views", options["pano_bottom"], 1, 2)
                ui.text_wrapped("Choose 0 to 6 per end. One points straight up or down. Multiple views tilt 60° from horizontal.")
                _, options["pano_fov"] = ui.input_float("Side FOV (degrees)", options["pano_fov"], 1., 5., "%.1f")
                _, options["pano_pitch"] = ui.input_float("Side pitch (degrees)", options["pano_pitch"], 1., 5., "%.1f")
                _, options["pano_size"] = ui.input_int("View size (px)", options["pano_size"], 64, 128)
                if options != before:
                    self._custom_panorama = options.copy()
            size = options["pano_size"]
            ui.text_wrapped(f"{view_count(options)} views per frame ({options['pano_count']} side, "
                            f"{options['pano_top']} top, {options['pano_bottom']} bottom). {size} x {size} px each.")
            if options["pano_count"] > 0:
                ui.text_wrapped(f"Side FOV {options['pano_fov']:g}°, {360 / options['pano_count']:g}° apart. "
                                f"Top and bottom FOV {POLE_FOV:g}°.")
        _, options["pano_rig"] = ui.checkbox("Constrain 360 rig", options["pano_rig"])
        self._tooltip(ui, "Share one center per frame and use the known orientations and pinhole intrinsics.")
        with ui.column():
            if not options["pano_rig"]:
                ui.text_wrapped("Rig off. Each view keeps its estimated pose and intrinsics. Views can drift apart.")
        if self._video_info[0] == self._video_source():
            for i, size in enumerate(self._clip_sizes, 1):
                if self.mixed_video and i not in self._panorama_clips():
                    continue
                if not size or not all(size):
                    ui.text_wrapped(f"Clip {i}: cannot verify the 2:1 aspect ratio.")
                elif size[0] != 2 * size[1]:
                    ui.text_wrapped(f"Warning: clip {i} is {size[0]} x {size[1]}. Expected a 2:1 panorama.")

    def _draw_video_sequence(self, ui):
        ui.text_wrapped("Add overlapping clips in the order you want them reconstructed.")
        has_picker = hasattr(lf.ui, "open_slam_capture_files_dialog")
        if has_picker:
            if self.mixed_video:
                with ui.row() as row:
                    if self._button(row, "Add regular videos", "clip", full_width=True):
                        self._add_sequence_videos(lf.ui.open_slam_capture_files_dialog(), False)
                    if self._button(row, "Add 360 videos", "clip", full_width=True):
                        self._add_sequence_videos(lf.ui.open_slam_capture_files_dialog(), True)
            elif self._button(ui, "Add videos", "clip", full_width=True):
                self._add_sequence_videos(lf.ui.open_slam_capture_files_dialog(), self.panorama)
        paths = self._sequence_paths()
        action = None
        with ui.column():
            for index, path in enumerate(paths):
                ui.push_id(str(index))
                try:
                    kind = " [360]" if path in self.panorama_paths else " [Regular]"
                    ui.text_wrapped(f"{index + 1}. {Path(path).name}" + (kind if self.mixed_video else ""))
                    with ui.row() as row:
                        if index == 0:
                            row.begin_disabled()
                        try:
                            if self._button(row, "Move up", "clip", full_width=True) and index:
                                action = ("move", index)
                        finally:
                            if index == 0:
                                row.end_disabled()
                        if self._button(row, "Remove", "clip", full_width=True):
                            action = ("remove", index)
                finally:
                    ui.pop_id()
        # Keep every row in place until the retained layout has finished drawing.
        if action:
            operation, index = action
            clip = paths[index]
            if operation == "move":
                # Swap the visible neighbors, keeping any hidden clips in their slots.
                previous = paths[index - 1]
                before, current = self.video_paths.index(previous), self.video_paths.index(clip)
                self.video_paths[before], self.video_paths[current] = clip, previous
            else:
                self.video_paths.remove(clip)
                self.panorama_paths.discard(clip)
        with ui.column():
            if not has_picker:
                _, path = ui.path_input("Video to add", self._pending_video_path, folder_mode=False)
                self._pending_video_path = path
                if self.mixed_video:
                    _, kind = ui.combo("Clip type", int(self.mixed_add_panorama), ["Regular", "360"])
                    self.mixed_add_panorama = kind == 1
                if self._button(ui, "Add this video", "clip", full_width=True) and path.strip():
                    panoramic = self.mixed_add_panorama if self.mixed_video else self.panorama
                    self._add_sequence_videos([path.strip()], panoramic)

    def _add_sequence_videos(self, selected, panoramic):
        for path in selected:
            if Path(path).suffix.lower() not in VIDEO_EXTENSIONS:
                self._status_changed("Choose MP4, MOV, MKV or AVI clips.", failed=True)
            elif path not in self.video_paths:
                self.video_paths.append(path)
                if panoramic:
                    self.panorama_paths.add(path)
            elif (path in self.panorama_paths) != panoramic:
                self._status_changed("Remove the clip from its current video type before adding it here.", failed=True)

    def _draw_coverage(self, ui):
        choices = self.coverage_choices
        labels = [f"{name} ({value:g} FPS)" if value else name for name, value in choices]
        source = self._video_source()
        path, duration, native = self._video_info
        if self._hardware and source == path and duration:
            for index, (_, rate) in enumerate(choices):
                count = required_views(duration, rate or self.custom_fps, native)
                images = (self._mixed_image_count(rate or self.custom_fps, self._view_multiplier())
                          if count and self.mixed_video else (count or 0) * self._view_multiplier())
                if images and memory_warning(self.options, images, self._hardware):
                    labels[index] += " (VRAM risk)"
        changed, index = ui.combo("Camera coverage", self.coverage, labels)
        if changed and 0 <= index < len(choices):
            self.coverage = index
        self._tooltip(
            ui, "Higher rates help with quick turns. Source FPS and Maximum processed frames limit the views kept."
        )
        if choices[self.coverage][1] is None:
            _, self.custom_fps = ui.input_float("Frames per second", self.custom_fps, 0.25, 1.0, "%.2f")
        if (
            not source
            or (source == path and (duration or self._probe_backend == self.key))
            or (self._video_probe and self._video_probe.is_alive())
        ):
            return

        key = self.key

        def inspect():
            duration = native = None
            sizes = []
            try:
                clips = source if isinstance(source, tuple) else (source,)
                info = []
                for clip in clips:
                    path = Path(clip).expanduser()
                    length = rate = None
                    size = []
                    if path.is_file():
                        length, rate = probe_video(path.resolve(), allow_opencv=False, dimensions=size)
                        if not length:
                            length, rate = probe_worker_video(key, path.resolve(), dimensions=size)
                    sizes.append(size)
                    info.append((length, rate))
                if isinstance(source, tuple):
                    duration = sum(length for length, _ in info) if all(length for length, _ in info) else None
                    native = tuple(info)
                else:
                    duration, native = info[0]
            except (OSError, ValueError, RuntimeError):
                pass
            self._probe_backend = key
            self._clip_sizes = tuple(sizes)
            self._video_info = (source, duration, native)

        self._video_probe = threading.Thread(target=inspect, name="feedforward-clip-info", daemon=True)
        self._video_probe.start()

    def _reset_frame_limit(self):
        self.auto_frame_count = True
        self._base_limit = self.options["max_frames"]
        self._linked_custom = False
        self._frame_context = None
        self._frame_notice = ""
        self._memory_override = None

    def _target_views(self):
        source, duration, native = self._video_info
        if self.use_image_dir or not source or source != self._video_source():
            return None
        return required_views(duration, self.fps, native) if duration else None

    def _sync_frame_limit(self, spec, *, force=False):
        """Only a new source, FPS or preset can replace a user's manual edit."""
        source = "" if self.use_image_dir else self._video_source()
        context = (self.key, source, self.fps, self.mixed_video)
        target = self._target_views()
        if not force and self._frame_context == (context, target):
            return
        same_request = self._frame_context and self._frame_context[0] == context
        self._frame_context = (context, target)
        self._frame_notice = ""
        self._memory_override = None
        old = self.options["max_frames"]
        if not force and not self.auto_frame_count and not self._linked_custom:
            # A manual limit entered during a background probe wins on completion.
            if same_request or not target or target <= old:
                return
        limit, automatic = frame_budget(spec, self._base_limit, target or 0)
        self.options["max_frames"] = limit
        self.auto_frame_count = automatic
        self._linked_custom = not automatic
        if target and (limit > self._base_limit or limit > old):
            label = QUALITY[spec.budgets.index(limit)] if automatic else "Custom"
            change = f"raised from {old:,} to" if limit > old else "set to"
            units = "source frames" if self.panorama else "views"
            self._frame_notice = (
                f"Frame limit {change} {limit:,} ({label} frame budget) for {target:,} requested {units}. "
                "Check VRAM before starting."
            )

    def _planned_count(self):
        limit = max(1, self.options["max_frames"])
        if self.mixed_video:
            return self._mixed_image_count(self.fps, self._view_multiplier(), limit)
        return min(limit, self._target_views() or limit) * self._view_multiplier()

    def _mixed_image_count(self, fps, multiplier, limit=None):
        source, _, native = self._video_info
        panoramic = set(self._panorama_clips())
        regular = len(self.video_paths) - len(panoramic)
        counts = ([required_views(duration, fps, rate) for duration, rate in native]
                  if source == self._video_source() and isinstance(native, tuple) else [])
        budget = max(1, limit if limit is not None else self.options["max_frames"])
        if counts and all(counts):
            target = sum(counts)
            budget = target if limit is None else min(budget, target)
            # Use the 360 clips' share before any adaptive or blur rejection.
            pano_max = sum(n for i, n in enumerate(counts, 1) if i in panoramic)
        else:
            pano_max = budget if panoramic else 0
        pano_count = min(max(0, budget - regular), pano_max)
        return budget + pano_count * (multiplier - 1)

    def _memory_key(self):
        return (self.image_dir if self.use_image_dir else self._video_source(), self.use_image_dir,
                self._target_views(), self.coverage, self.fps, self.adaptive, self.quality,
                tuple(self.options.items()), self.refine, self.point_budget, self.write_depth_maps,
                self.blur_filter, self.blur_threshold, self._hardware,
                tuple(self.pano_options.items()) if self.panorama else None,
                tuple(self._panorama_clips()) if self.mixed_video else None)

    def _start_block(self):
        if self._memory_override != self._memory_key():
            self._memory_override = None
        if self.options.get("fastforks") and not uses_nvidia(self.key, self._hardware or {}):
            return "Fastforks requires NVIDIA CUDA. Disable it to use this device."
        if self.mixed_video and not 0 < len(self._panorama_clips()) < len(self.video_paths):
            return "Add at least one regular video and one stitched 360 video."
        if self.auto_mask:
            if self.panorama and self.mask_options["ground_only"] and self.pano_options["pano_bottom"] == 0:
                return "Add a bottom view or disable bottom-only detection."
            try:
                masking.validate(self._mask_settings())
            except ValueError as exc:
                return str(exc)
        if self.panorama:
            try:
                validate_panorama(self.pano_options)
            except ValueError as exc:
                return str(exc)
            if not self._sequence_paths():
                return "Add one or more stitched 360 videos."
        if not self.use_image_dir and self._video_source():
            if self._video_info[0] != self._video_source():
                return "Checking video duration and frame rate..."
            if self.multi_video and self.options["max_frames"] < len(self._sequence_paths()):
                return "Allow at least one frame per clip."
            target = self._target_views()
            if target and target > self.options["max_frames"]:
                return "Frame mismatch. Lower the FPS or raise Maximum frames to match the clip."
        if self._hardware is None or (self._hardware_thread and self._hardware_thread.is_alive()):
            return "Checking GPU memory..."
        if self.key != "loopmap" and self._hardware.get("supported") is False:
            return str(self._hardware["message"])
        warning = memory_warning(self.options, self._planned_count(), self._hardware)
        if not warning:
            self._memory_override = None
        return warning if self._memory_override is None else ""

    def _coverage_preview(self, ui, spec, limit):
        """Offer explicit fixes instead of overwriting a manual limit on redraw."""
        if self.use_image_dir or not self._video_source() or limit * self._view_multiplier() < spec.minimum:
            return
        if not 0.1 <= self.fps <= 60:
            ui.text_wrapped("Enter a frame rate from 0.1 to 60 FPS.")
            return
        source, duration, native = self._video_info
        if not duration or source != self._video_source():
            ui.text_wrapped(
                "Reading clip information..." if source != self._video_source() else
                f"Duration unavailable. Cannot match FPS automatically. Keeping the {limit:,}-frame limit."
            )
            return
        if self._frame_notice:
            ui.text_colored("Frame limit updated", (1.0, 0.65, 0.2, 1.0))
            ui.text_wrapped(self._frame_notice)
        pool = limit * 3 if self.adaptive else limit
        multiple = isinstance(native, tuple)
        rate = min(self._target_views() or 0, pool) / duration if multiple else sample_rate(self.fps, duration, pool, native)
        views = min(limit, round(duration * rate))
        if self.mixed_video:
            ui.text_wrapped(f"About {views:,} sampled source frames across {len(native)} clips before filtering.")
        elif self.panorama:
            ui.text_wrapped(f"Up to {self._planned_count() // self._view_multiplier():,} sampled panoramas.")
        elif multiple:
            ui.text_wrapped(f"About {views:,} total views across {len(native)} clips before filtering.")
        elif self.adaptive:
            ui.text_wrapped(f"Adaptive selection samples at {rate:.3g} FPS and keeps up to {views} views.")
        else:
            ui.text_wrapped(f"About {views} views at {rate:.3g} FPS before blur filtering.")
        if (self._planned_count() if self.mixed_video else views * self._view_multiplier()) < spec.minimum:
            ui.text_wrapped(f"{spec.name} needs {spec.minimum} views. Increase FPS or choose a longer clip.")
        elif (target := self._target_views()) and target > limit:
            ui.text_colored("FPS / frame limit mismatch", (1.0, 0.45, 0.25, 1.0))
            units = "source frames" if self.panorama else "views"
            ui.text_wrapped(
                f"The {limit:,}-frame limit caps coverage. This clip needs {target:,} {units}. "
                "Lower the FPS, raise Maximum frames or split the clip."
            )
            if self._button(ui, f"Match limit to {target:,} frames", full_width=True):
                self.options["max_frames"] = target
                self.auto_frame_count = False
                self._linked_custom = False
            rate = matching_fps(duration, limit - len(native) + 1 if multiple else limit)
            if rate is not None and self._button(ui, f"Lower to {rate:g} FPS", full_width=True):
                self.coverage = len(self.coverage_choices) - 1
                self.custom_fps = rate
        elif not multiple and native and self.fps > native:
            ui.text_wrapped(f"Source video averages {native:.3g} FPS. Higher targets cannot add new views.")

    def _draw_frame_limit(self, ui, spec):
        self._sync_frame_limit(spec)
        changed, mode = ui.combo(
            "Maximum processed frames", int(not self.auto_frame_count), ["Automatic", "Custom"]
        )
        if changed:
            self.auto_frame_count = mode == 0
            self._linked_custom = False
            self._frame_notice = ""
            if self.auto_frame_count:
                self._sync_frame_limit(spec, force=True)
        self._tooltip(
            ui, "Automatic matches the clip and FPS to a frame budget. Custom lets you edit the limit."
        )
        if not self.auto_frame_count:
            edited, limit = ui.input_int("Maximum frames", self.options["max_frames"], 1, 20)
            if edited:
                self.options["max_frames"] = limit
                self._linked_custom = False
                self._frame_notice = ""

    def _draw_system_ram(self, ui):
        now = monotonic()
        if now >= self._next_ram_check:
            self._ram = system_ram_gib()
            self._commit = system_commit_gib()
            self._next_ram_check = now + 1.0
        if self._ram is None:
            ui.text_wrapped("System RAM reading unavailable.")
            return
        available, total = self._ram
        ui.text_wrapped(f"System RAM available: {available:.1f} of {total:.1f} GiB.")
        if self._commit:
            used, limit = self._commit
            ui.text_wrapped(f"Windows committed: {used:.1f} of {limit:.1f} GiB.")
            if used >= 0.9 * limit or limit - used < 4:
                ui.text_colored("Near Windows memory limit", (1.0, 0.45, 0.25, 1.0))
                ui.text_wrapped("New allocations can fail. Close other apps or use fewer views.")
        if (not self._busy() and self.key == "loopmap" and self.options.get("offload")
                and not self.options.get("fastforks") and self._target_views()):
            # Rough planning allowance based on local CUDA offload runs, not a hard limit.
            need = 3 + 0.05 * self._planned_count() * (self.options["resolution"] / 512)**2
            ui.text_wrapped(f"Rough additional RAM allowance for LoopMap offload: {need:.1f} GiB.")
            if need > 0.85 * available or (self._commit and need > limit - used):
                ui.text_colored("System memory risk", (1.0, 0.45, 0.25, 1.0))
                ui.text_wrapped("Try Fast model quality or reduce coverage before starting.")
        if available < min(4.0, max(2.0, total * 0.1)):
            ui.text_colored("Low system RAM", (1.0, 0.45, 0.25, 1.0))
            ui.text_wrapped("Paging can slow reconstruction. Close unused apps or retry with fewer views.")

    def _draw_memory_guard(self, ui):
        hardware = self._hardware
        block = self._start_block()
        with ui.column():
            if not self._busy() or self._job != "Reconstruction":
                self._draw_system_ram(ui)
        if self.mixed_video and self.video_paths:
            ui.text_wrapped(f"Up to {self._planned_count():,} images before filtering. Each regular frame adds one "
                            f"image. Each 360 frame adds {self._view_multiplier()}. More views increase memory use.")
        elif self.panorama and self._sequence_paths() and self._video_info[0] == self._video_source():
            total = self._planned_count()
            per_frame = self._view_multiplier()
            ui.text_wrapped(f"Up to {total // per_frame:,} frames x {per_frame} views = {total:,} images "
                            "before filtering. More views increase GPU and system memory use.")
        if hardware is None or not uses_nvidia(self.key, hardware):
            if block:
                ui.text_wrapped(block)
            return not block
        count = self._planned_count()
        estimate = estimate_gib(self.options, count)
        free, total = hardware.get("free_vram_gib"), hardware.get("total_vram_gib")
        ui.text_wrapped(f"Estimated VRAM for up to {count:,} views: {estimate:.1f} GiB.")
        if free is not None and total is not None:
            ui.text_wrapped(f"{hardware.get('name', 'GPU')}: {free:.1f} GiB free of {total:.1f} GiB at last check.")
        risk = memory_warning(self.options, count, hardware)
        if block and block != risk:
            ui.text_wrapped(block)
        elif risk:
            ui.text_colored("VRAM warning", (1.0, 0.45, 0.25, 1.0))
            ui.text_wrapped(risk)
            if block:
                ui.text_wrapped("Reconstruction is disabled for these settings.")
                if self._target_views():
                    _, duration, native = self._video_info
                    rate = suggested_rate(self.options, MODELS[self.key].minimum, duration, native,
                                          self.fps, self._view_multiplier(), hardware,
                                          count_images=self._mixed_image_count if self.mixed_video else None)
                    if rate and self._button(ui, f"Reduce coverage to {rate:g} FPS", full_width=True):
                        self.coverage = len(self.coverage_choices) - 1
                        self.custom_fps = rate
                        self._sync_frame_limit(MODELS[self.key])
                        return False
                if self._button(ui, "Override VRAM warning for one run", full_width=True):
                    self._memory_override = self._memory_key()
            else:
                ui.text_wrapped("Override active for the next run. Reconstruction may fail.")
                if self._button(ui, "Cancel VRAM override", full_width=True):
                    self._memory_override = None
            if self._button(ui, "Recheck VRAM", full_width=True):
                self._refresh_hardware()
        return not block

    def _draw_source(self, ui):
        current = 4 if self.use_image_dir else 3 if self.mixed_video else 2 if self.panorama else 1 if self.multi_video else 0
        _, kind = ui.combo("Source", current,
                           ["Single video", "Multiple videos", "360 videos", "Mixed videos (regular + 360)", "Image folder"])
        self.mixed_video = kind == 3
        self.panorama = kind in (2, 3)
        self.multi_video = kind in (1, 2, 3)
        self.use_image_dir = kind == 4
        if kind != current:
            self._pending_video_path = ""
            if kind == 0:
                self.video_path = next(iter(self._sequence_paths()), "")
            self.auto_mask = self._mask_expanded = self.panorama
            self._mask_epoch += 1
            self._remove_mask_key = None
        with ui.column():
            # Keep the coverage controls in a stable slot when a picker changes height.
            with ui.column():
                if self.multi_video:
                    self._draw_video_sequence(ui)
                else:
                    self._draw_single_source(ui)
            with ui.column():
                if self.panorama:
                    self._draw_panorama(ui)
            if not self.use_image_dir:
                self._draw_coverage(ui)

    @property
    def blur_threshold(self):
        return self.custom_sharpness if self.blur_filter and self.custom_blur else 0.0

    def _draw_blur_filter(self, ui):
        _, self.blur_filter = ui.checkbox("Skip blurry frames", self.blur_filter)
        if not self.blur_filter:
            return
        _, mode = ui.combo("Blur threshold", int(self.custom_blur), ["Auto", "Custom"])
        self.custom_blur = mode == 1
        if self.custom_blur:
            _, score = ui.input_float("Min. sharpness score", self.custom_sharpness, 0.1, 1.0, "%.1f")
            self.custom_sharpness = max(0.1, score)

    def _draw_reconstruct(self, ui):
        if self._refresh_hardware_pending:
            self._refresh_hardware_pending = False
            self._refresh_hardware()
        # Retained UI slots are positional. Each variable-length group owns
        # a permanent column so inserting a row never shifts another section.
        ui.heading("Input and frame extraction")
        self._draw_source(ui)
        _, selection = ui.combo("Frame selection", int(self.adaptive), ["Fixed interval", "Adaptive"])
        self.adaptive = selection == 1
        self._tooltip(
            ui,
            "Adaptive favors sharp views across motion and parallax. Fixed interval is reproducible for comparisons.",
        )
        _, self.output_dir = ui.path_input("Output folder", self.output_dir, folder_mode=True)
        with ui.column():
            self._draw_blur_filter(ui)

        with ui.column():
            self._draw_masking(ui)

        ui.heading("Reconstruction model")
        with ui.column():
            spec = self._choose_model(ui)
        with ui.column():
            ui.push_id(self.key)
            try:
                self._draw_quality(ui, spec)
                with ui.column():
                    count = self.options["max_frames"]
                    self._coverage_preview(ui, spec, count)
                    ui.text_wrapped(f"Maximum processed frames: {self.options['max_frames']:,}.")
                with ui.column():
                    if self._needs_model_setup(spec):
                        if self._button(ui, "Set up " + spec.name, full_width=True):
                            self._select_tab("Setup")
            finally:
                ui.pop_id()
        with ui.column():
            if ui.collapsing_header("Point cloud processing"):
                _, self.geometry_preset = ui.combo(
                    "Seed distribution", self.geometry_preset, list(GEOMETRY_PRESETS)
                )
                _, self.point_budget = ui.input_int("Maximum points", self.point_budget, 1000, 10000)
                with ui.column():
                    if spec.confidence:
                        _, self.conf_threshold = ui.input_float(
                            "Depth confidence", self.conf_threshold, 0.1, 0.5, "%.2f"
                        )
                        self._tooltip(
                            ui,
                            "Filters both initial points and training depth maps. Values are model-specific.",
                        )
                _, self.mask_dir = ui.path_input("Exclusion masks", self.mask_dir, folder_mode=True)
                self._tooltip(
                    ui,
                    "Use a full-size PNG matching each image name. In mixed mode, regular views omit the _view suffix. "
                    "White excludes pixels."
                    if self.panorama else
                    "Optional full-size frame_000001.png etc. White excludes sky or moving objects in points and depth maps.",
                )
                _, self.stride = ui.input_int("Pixel stride", self.stride, 1, 4)
                _, self.voxel = ui.input_float("Voxel size", self.voxel, 0.001, 0.01, "%.5f")
                self._tooltip(ui, "One point per voxel in relative scene units. 0 disables downsampling.")
                _, self.outliers = ui.checkbox("Remove isolated points", self.outliers)
                _, self.support = ui.input_int("Minimum supporting views", self.support, 1, 2)
                self._tooltip(
                    ui,
                    "0 disables testing. Up to 4 temporal neighbors. Occluded and out-of-frame views are ignored.",
                )
                if self.support:
                    _, self.tolerance = ui.input_float(
                        "Relative depth tolerance", self.tolerance, 0.01, 0.05, "%.3f"
                    )
        with ui.column():
            if ui.collapsing_header("COLMAP export and training"):
                _, self.auto_level = ui.checkbox("Auto-level cameras", self.auto_level)
                _, self.force_new_dataset = ui.checkbox("Force a separate dataset", self.force_new_dataset)
                self._tooltip(
                    ui,
                    "Matching completed runs are reused unless this is checked. Different settings get separate folders.",
                )
                _, self.write_depth_maps = ui.checkbox("Save training depths", self.write_depth_maps)
                self._draw_normal_option(ui)
        with ui.column():
            if ui.collapsing_header("Optional camera refinement"):
                changed, self.refine = ui.checkbox("COLMAP pose refinement", self.refine)
                if changed:
                    self._dependencies_cache = None
                self._tooltip(
                    ui,
                    "Adds processing time. Uses verified feature matches to adjust existing camera poses. Requires a successful model run.",
                )
        with ui.column():
            allowed = self._draw_memory_guard(ui)
        with ui.row() as row:
            row.enabled = not self._busy() and allowed
            if self._button(row, "Extract, Reconstruct & Load", "success", full_width=True):
                if allowed:
                    self._start_reconstruction()
            self._tooltip(
                row,
                f"Installs missing dependencies for {spec.name}. Opens COLMAP for inspection before training.",
            )

    def _read_report(self, dataset):
        self._report = None
        try:
            m = json.loads((dataset / "feedforward.json").read_text(encoding="utf8"))
            ba = m.get("refinement")
            stat = m.get("consistency")
            detail = f"{MODELS[m['backend']].name} | {m['image_count']} images | {m['points']:,} points | {m['inference_seconds']:.1f}s inference"
            if m.get("device"):
                detail += f" | {m['device']}"
            if m.get("peak_allocated_gib") is not None:
                detail += f" | {m['peak_allocated_gib']:.1f} GiB peak"
            if rig := m.get("rig"):
                fx, fy, cx, cy = rig["mean_abs_error_px"]
                mode = "constrained" if rig["applied"] else "predicted"
                detail += (f" | 360 rig {mode}. Mean absolute prediction error (px) "
                           f"fx {fx:.2f}, fy {fy:.2f}, cx {cx:.2f}, cy {cy:.2f}")
            if stat and stat.get("agreement") is not None:
                detail += f" | {stat['agreement']:.1%} agreement on visible tests"
            if ba:
                detail += (
                    f" | BA {ba['before_px']:.2f} to {ba['after_px']:.2f} px"
                    if ba["applied"]
                    else " | BA skipped. " + ba["reason"]
                )
            if m["trajectory"]["possible_jumps"] or m["trajectory"]["stationary"]:
                detail += " | Inspect trajectory before training."
            self._report = detail
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def _mask_settings(self, existing=False):
        return dict(self.mask_options, ground_only=self.mask_options["ground_only"] and (existing or self.panorama))

    def _start_mask_job(self, existing, preview):
        if self._busy():
            return
        if existing:
            source = str(_dataset_root(Path(self.dataset_path).expanduser()).resolve()) if self.dataset_path else ""
        elif self.use_image_dir:
            source = self.image_dir.strip()
        else:
            source = self._video_source()
            if isinstance(source, tuple):
                source = list(source)
        if not source:
            self._status_changed("Select a source first.", failed=True)
            return
        from ..installer import interpreter
        if not interpreter(self.key).is_file():
            self._status_changed("Install the selected backend's worker in Setup first.", failed=True)
            return
        options = self._mask_settings(existing)
        try:
            masking.validate(options)
            if self.panorama and not existing:
                validate_panorama(self.pano_options)
                if self.mixed_video and not self._panorama_clips():
                    raise ValueError("Add a 360 video to preview automatic masking.")
        except ValueError as exc:
            self._status_changed(str(exc), failed=True)
            return
        output = Path.home()/".lichtfeld/feedforward/previews" if preview else Path(source).parent
        job = dict(mask_action="preview" if preview else "copy", existing=existing, backend=self.key,
                   auto_mask=options, input_path=source, output_dir=str(output), input_is_images=self.use_image_dir)
        if self.panorama and not existing:
            job.update(self._panorama_settings(), pano_views_per_frame=self._view_multiplier())

        def work(progress):
            result = run_worker(job, self._cancel, progress)
            with self._lock:
                if preview:
                    self._preview_ready = result
                    self._status = "Preview ready. Red areas will be ignored."
                else:
                    self.dataset_path = str(result)
                    self._status = "Masked copy ready. Choose Open Dataset to load it."
                self._progress = 1.0

        self._start_job("Mask preview" if preview else "Masking dataset", work)

    def _draw_masking(self, ui, existing=False):
        if existing:
            if not ui.collapsing_header("Automatic masking"):
                return
        else:
            # The host applies default_open only when creating a header.
            ui.push_id(f"masking-{self._mask_epoch}")
            try:
                self._mask_expanded = ui.collapsing_header("Automatic masking", self._mask_expanded)
            finally:
                ui.pop_id()
            if not self._mask_expanded:
                return
            _, self.auto_mask = ui.checkbox("Enable masking", self.auto_mask)
            if not self.auto_mask:
                return
        o = self.mask_options
        key = self._mask_picker(ui)
        with ui.column():
            if not mask_models.ready(key) and self._setup_button(ui, "Set up masking", "primary"):
                self._select_tab("Setup")
                self._setup_masking = True
        if existing or not self.use_image_dir:
            _, o["temporal"] = ui.checkbox("Temporal smoothing", o["temporal"])
            self._tooltip(ui, "For videos, fill brief misses where adjacent frames agree in the same direction.")
        if existing or (self.panorama and (self.pano_options["pano_bottom"] > 0 or o["ground_only"])):
            _, o["ground_only"] = ui.checkbox("Detect only in bottom views", o["ground_only"])
            self._tooltip(ui, "For 360 clips, detect people below and project into side views. "
                          "Regular clips still use full-frame detection.")
        _, o["expansion"] = ui.input_int("Expansion (px)", o["expansion"], 1, 4)
        ui.text_wrapped("Masks filter training, points and depths. Original photos remain visible in the dataset.")
        if self._setup_button(ui, "Preview masks"):
            self._start_mask_job(existing, True)
        if existing:
            ui.text_wrapped("Make a separate copy of an intact FeedForward dataset. Without saved depth, the seed cloud stays unchanged.")
            if self._setup_button(ui, "Create masked copy", "primary"):
                self._start_mask_job(True, False)

    def _mask_picker(self, ui):
        keys = list(mask_models.LABELS)
        current = self.mask_options["model"]
        changed, idx = ui.combo("Mask model", keys.index(current), [mask_models.PICKER[k] for k in keys])
        if changed and not self._busy() and 0 <= idx < len(keys):
            self.mask_options["model"] = keys[idx]
            self._remove_mask_key = None
        return self.mask_options["model"]

    def _draw_mask_setup(self, ui):
        key = self._mask_picker(ui)
        ui.heading("Person masking")
        ui.text_wrapped(mask_models.DETAILS[key])
        ui.text_wrapped("Apache 2.0. Runs locally on CPU and unloads before reconstruction.")
        if key == "sam":
            ui.text_wrapped("Slower. Refines detected people with box prompts. About 275 MB installed including runtime, plus package caches.")
        if self._setup_button(ui, "PP-HumanSeg model and license"):
            lf.ui.open_url("https://huggingface.co/" + mask_models.PP)
        if key == "sam" and self._setup_button(ui, "SAM 2.1 Tiny model and license"):
            lf.ui.open_url("https://huggingface.co/" + mask_models.SAM)
        if mask_models.ready(key):
            ui.text_wrapped("Installed. Switching models keeps downloaded files.")
        if (mask_models.folder(key)/".installed").is_file():
            if self._remove_mask_key == key:
                if self._setup_button(ui, "Confirm removal from disk"):
                    self._remove_mask_key = None
                    def remove(progress):
                        mask_models.remove(key)
                        progress(1.0, "Masking preset removed. Datasets are unchanged.")
                    self._start_job("Removing masking preset", remove)
                if self._setup_button(ui, "Keep installed"):
                    self._remove_mask_key = None
            elif self._setup_button(ui, "Remove selected model from disk"):
                self._remove_mask_key = key
        elif self.offline:
            ui.text_wrapped("Turn off Cached weights only to download this model.")
        elif self._setup_button(ui, "Download " + mask_models.LABELS[key], "primary"):
            uv = lf.packages.uv_path() if key == "sam" else None
            python = lf.packages.embedded_python_path() if key == "sam" else None
            self._start_job("Mask model download", lambda progress:
                            mask_models.install(key, uv, python, self._cancel, progress))

    def _draw_datasets(self, ui: Any) -> None:
        ui.heading("Open a reconstruction")
        if self._recent_datasets:
            selected = next(
                (i for i, path in enumerate(self._recent_datasets, 1) if str(path) == self.dataset_path), 0
            )
            choices = [
                "Choose a saved reconstruction",
                *[escape(path.name) for path in self._recent_datasets],
            ]
            changed, index = ui.combo("Saved reconstructions", selected, choices)
            if changed and 0 < index <= len(self._recent_datasets):
                self.dataset_path = str(self._recent_datasets[index - 1])
            self._tooltip(ui, "Completed reconstructions in the selected output folder.")
        _, self.dataset_path = ui.path_input("Dataset folder", self.dataset_path, folder_mode=True)
        self._tooltip(
            ui,
            "Browse to a dataset folder containing images and camera data, or select a saved reconstruction above.",
        )
        _, self.use_existing_depth = ui.checkbox("Use saved depth maps", self.use_existing_depth)
        self._draw_normal_option(ui)
        with ui.column():
            self._draw_masking(ui, existing=True)
        with ui.row() as row:
            row.enabled = not self._busy()
            if self._button(row, "Open Dataset", "primary"):
                self._open_dataset(
                    self.dataset_path, use_depth=self.use_existing_depth, use_normals=self.use_normals
                )

    def _draw_normal_option(self, ui: Any) -> None:
        _, self.use_normals = ui.checkbox("Use normals", self.use_normals)
        self._tooltip(
            ui, "LichtFeld uses saved normal maps or generates missing maps when you start training."
        )

    _receipt = staticmethod(licensing.receipt)

    def _selection(self):
        return (self.key, self.local_checkpoint.strip(), self.local_config.strip(), self.offline)

    def _setup_action(self, action, secret=""):
        if self._busy():
            return
        selection = self._selection()
        key, checkpoint, config, offline = selection
        if action != "logout" and not licensing.acknowledged(MODELS[key]):
            self._status_changed("Review the model restrictions in Setup first.", failed=True)
            return
        settings = dict(
            backend=key, checkpoint=checkpoint, config=config, offline=offline, setup_action=action
        )
        previous = self._setup_reports.get(selection, {})
        settings["account_only"] = bool(previous.get("ready"))
        if action in ("browser", "token", "logout", "existing"):
            # Access checks belong to one account. Never reuse them after a switch.
            self._setup_reports.clear()
        self._setup_reports[selection] = dict(previous, retry=True) if action == "download" else {}

        self._code_copied = False

        def on_device(code, url):
            with self._lock:
                self._device_prompt = (code, url) if code else None

        def work(progress):
            try:
                result = run_setup(settings, self._cancel, progress, secret, on_device=on_device)
            finally:
                on_device("", "")
            if action in ("logout", "account", "browser", "token", "existing") and previous.get("ready"):
                result["ready"] = True
            result["retry"] = action == "download" and not result["ready"]
            with self._lock:
                self._setup_reports[selection] = result
                self._failed = result["state"] not in (
                    "granted",
                    "ready",
                    "signed_out",
                    "missing",
                    "pending",
                    "account",
                )
                self._status = "" if self.tab == "Setup" else result["message"]
                self._progress = 1.0

        names = {
            "download": "Model download",
            "browser": "Browser sign-in",
            "token": "Token validation",
            "logout": "Sign out",
            "inspect": "Model check",
        }
        self._start_job(names.get(action, "Access check"), work)

    def _draw_device_prompt(self, ui, prompt):
        visible = bool(prompt and self.tab == "Setup" and not self._cancel.is_set())
        if self._device_card is not None:
            if self._device_card.is_class_set("visible") != visible:
                self._device_card.set_class("visible", visible)
                self._device_label.set_text(prompt[0] if visible else "")
                if visible:
                    self._device_card.parent().scroll_top = 0
            if visible:
                width = getattr(ui, "get_content_region_avail", lambda: (0.0, 0.0))()[0]
                dpi = getattr(ui, "get_dpi_scale", lambda: 1.0)() or 1.0
                self._device_card.set_class("narrow", width / dpi < 260)
        if not visible:
            return False
        code, url = prompt
        if self._device_card is None:
            ui.heading("Hugging Face sign-in code")
            ui.heading(code)
        ui.text_wrapped("Enter this one-time code on Hugging Face. Keep it private.")
        if hasattr(lf.ui, "set_clipboard_text"):
            if self._button(ui, "Code copied" if self._code_copied else "Copy code", full_width=True):
                lf.ui.set_clipboard_text(code)
                self._code_copied = True
        if self._button(ui, "Open Hugging Face", "primary", full_width=True):
            lf.ui.open_url(url)
        ui.text_wrapped(
            f"Or visit {url}. Allow only profile and gated read access. Return here after signing in."
        )
        if self._button(ui, "Cancel sign-in", full_width=True):
            self._cancel.set()
        return True

    def _token_dialog(self):
        selection = self._selection()

        def submit(label, values):
            if label == "Sign In" and selection == self._selection():
                self._setup_action("token", values.pop("credential", "").strip())

        shown = lf.ui.form_dialog(
            "feedforward-read-token",
            "Sign in to Hugging Face",
            "<p>Paste a fine-grained read token with access to approved public gated models. Never enter a password.</p>"
            '<input type="password" name="credential" id="credential" maxlength="260" style="width: 94%; margin-top: 10dp;" />',
            [{"label": "Cancel", "style": "secondary"}, {"label": "Sign In", "style": "primary"}],
            submit,
        )
        if not shown:
            self._status_changed(
                "The masked sign-in dialog could not open. Try browser sign-in.", failed=True
            )

    def _setup_button(self, ui, label, style="secondary"):
        with ui.row() as row:
            row.enabled = not self._busy()
            return self._button(row, label, style, full_width=True) and not self._busy()

    def _draw_access(self, ui, spec):

        ui.heading("Model access")
        ui.text_wrapped(f"{spec.name} | {spec.license}. {spec.restriction}")
        if licensing.restricted(spec):
            ui.text_wrapped(licensing.ATTRIBUTION[spec.key])
            if spec.key == "lingbot2" and self._setup_button(ui, "Encoder terms and notices"):
                lf.ui.open_url(LINGBOT_NOTICES_URL)
        if self._setup_button(ui, "Open Model License"):
            lf.ui.open_url(licensing.source_license(spec))
        if self._setup_button(ui, "Review official model page"):
            lf.ui.open_url(spec.card)
        if licensing.restricted(spec):
            ui.text_wrapped("This local acknowledgement neither accepts upstream terms nor grants access.")
            changed, accepted = ui.checkbox("I understand the restrictions", spec.key in self._acknowledged)
            if changed and not self._busy():
                receipt = self._receipt(spec)
                try:
                    if accepted:
                        licensing.record_review(spec, receipt.name)
                        self._acknowledged.add(spec.key)
                    else:
                        receipt.unlink(missing_ok=True)
                        self._acknowledged.discard(spec.key)
                except OSError:
                    self._status_changed(
                        "Could not save license reminder. Check folder permissions.", failed=True
                    )
            if spec.key not in self._acknowledged:
                return False
        return True

    def _draw_checkpoint(self, ui, spec):
        ui.heading("Checkpoint")
        selection = self._selection()
        state = self._setup_reports.get(selection)
        if state is None and not self._busy() and not self.local_checkpoint.strip():
            self._setup_action("inspect")
        if self._busy():
            # Keep the device code, download meter and cancel control in view.
            return
        state = state or {}
        user = state.get("user")
        ready = state.get("ready")
        if user:
            ui.label("Signed in as " + user)
        if state.get("message"):
            ui.text_wrapped(state["message"])
        if state.get("repair"):
            ui.text_wrapped("A cached file failed validation. Retry to replace it.")
        if ready and spec.method == "Iterative":
            ui.text_wrapped("Next, choose your video or image source in Reconstruct.")
        next_step = f"Choose input for {spec.name}" if spec.method == "Iterative" else "Go to Reconstruct"
        if ready and self._setup_button(ui, next_step, "success"):
            self._select_tab("Reconstruct")
        if spec.gated and not self.offline and not self.local_checkpoint.strip():
            if not ready and not state.get("access"):
                if not user and self._setup_button(ui, "Sign in to Hugging Face", "primary"):
                    self._setup_action("browser")
                ui.text_wrapped(
                    "Use the same account in your browser. Review the terms, request access if needed, then return here."
                )
                if self._setup_button(ui, "Request Access"):
                    lf.ui.open_url(spec.card)
                if self._setup_button(ui, "Check Access"):
                    self._setup_action("verify")
            if ui.collapsing_header("Hugging Face account" if ready or user else "Other sign-in options"):
                if ready and not user and self._setup_button(ui, "Check Account"):
                    self._setup_action("account")
                if self._setup_button(ui, "Switch Account" if user else "Browser Sign-in"):
                    self._setup_action("browser")
                if self._setup_button(ui, "Use Existing Hub Session"):
                    self._setup_action("existing")
                if hasattr(lf.ui, "form_dialog"):
                    ui.text_wrapped(
                        "For token sign-in, grant only read access to public gated models you can access."
                    )
                    if self._setup_button(ui, "Create Read Token"):
                        lf.ui.open_url("https://huggingface.co/settings/tokens/new?tokenType=fineGrained")
                    if self._setup_button(ui, "Use Access Token"):
                        self._token_dialog()
                if self._setup_button(ui, "Sign Out of FeedForward"):
                    self._setup_action("logout")
        if (
            not ready
            and not self.local_checkpoint.strip()
            and not self.offline
            and (not spec.gated or state.get("access"))
        ):
            label = "Retry Download" if state.get("retry") or state.get("repair") else "Download Model"
            if self._setup_button(ui, f"{label} ({spec.download_bytes / 2**30:.2f} GiB)", "primary"):
                self._setup_action("download")
        if (not state.get("state") or ready or self.offline or self.local_checkpoint) and self._setup_button(
            ui, "Validate Checkpoint"
        ):
            self._setup_action("inspect")
        if ui.collapsing_header("Select existing checkpoint or work offline"):
            self._checkpoint_fields(ui)

    def _draw_setup(self, ui: Any) -> None:
        spec = self._choose_model(ui, setup=True)
        if spec is None:
            ui.push_id("masking-setup")
            try:
                self._draw_mask_setup(ui)
            finally:
                ui.pop_id()
            return
        missing = self._missing_dependencies()
        hardware = self._hardware
        ui.push_id(spec.key)
        try:
            with ui.column():
                acknowledged = self._draw_access(ui, spec)
            with ui.column():
                ui.heading("Dependencies")
                ui.text_wrapped(
                    "Missing: " + ", ".join(missing) if missing else "Reconstruction packages detected."
                )
                ui.text_wrapped(f"Official source: {spec.repo}.")
                if missing:
                    ui.text_wrapped(
                        f"Allow up to {ESTIMATED_ENV_GIB:g} GiB for packages and {spec.download_bytes / 2**30:.2f} GiB for weights. {RECOMMENDED_FREE_GIB:g} GiB free recommended."
                    )
                    if acknowledged:
                        self._install_button(ui, missing, hardware)
            if not missing and spec.gated and not acknowledged:
                if self._setup_button(ui, "Sign Out of FeedForward"):
                    self._setup_action("logout")
            if not missing and acknowledged:
                with ui.column():
                    self._draw_checkpoint(ui, spec)
            if self._busy():
                return
            with ui.column():
                ui.heading("Hardware and storage")
                self._draw_storage(ui)
                self._draw_hardware(ui, hardware)
                ui.text_wrapped(
                    "LoopMap selects the compute device automatically. CPU inference can be slow."
                    if spec.key == "loopmap" else f"NVIDIA CUDA with native BF16. Minimum {MINIMUM_VRAM_GIB:g} GiB VRAM. Recommended 16 GiB."
                )
            with ui.column():
                ui.spacing()
                self._draw_setup_buttons(ui)
                ui.text_wrapped("FeedForward code: GPL-3.0-or-later. " + licensing.WARNING)
                if not missing and acknowledged:
                    self._install_button(ui, missing, hardware)
        finally:
            ui.pop_id()

    def _draw_storage(self, ui: Any) -> None:
        self._check_storage()
        space = self._storage
        if space is None:
            return
        ui.label(f"Plugin drive: {space['package_free_gib']:.1f} GiB free")
        ui.label(f"Model cache: {space['cache_free_gib']:.1f} GiB free")
        ui.label(f"Dataset drive: {space['output_free_gib']:.1f} GiB free")
        if not space["package_sufficient"] or not space["cache_sufficient"] or not space["output_sufficient"]:
            ui.text_colored("Available disk space is low.", (1.0, 0.65, 0.2, 1.0))

    def _draw_hardware(self, ui: Any, hardware: dict[str, object] | None) -> None:
        if hardware is None:
            self._refresh_hardware()
            ui.label("Checking hardware...")
            return

        if self.key == "loopmap" and hardware.get("supported") is not True:
            hardware = dict(hardware, supported=None, message="LoopMap checks available devices in its worker.")
        total = hardware.get("total_vram_gib")
        free = hardware.get("free_vram_gib")
        with ui.column():
            if hardware.get("detected"):
                ui.label(str(hardware["name"]))
            if isinstance(total, (int, float)) and isinstance(free, (int, float)):
                ui.label(f"VRAM: {free:.1f} GiB free of {total:.1f} GiB")
        with ui.column():
            if hardware.get("supported") is False:
                ui.text_colored(str(hardware["message"]), (1.0, 0.35, 0.25, 1.0))
            elif hardware.get("supported") is None:
                ui.text_wrapped(str(hardware["message"]))
            elif isinstance(free, (int, float)) and free < LOW_FREE_VRAM_GIB:
                ui.text_colored("Available VRAM is low.", (1.0, 0.65, 0.2, 1.0))

    def _draw_setup_buttons(self, ui: Any) -> None:
        with ui.row() as row:
            row.enabled = not self._busy()
            if self._button(row, "Refresh Hardware", full_width=True):
                self._refresh_hardware()
        if hasattr(lf.ui, "form_dialog") or hasattr(lf.ui, "open_url"):
            with ui.row() as row:
                row.enabled = not self._busy()
                if self._button(row, "Licenses and notices", full_width=True):
                    self._show_license()

    def _install_button(self, ui, missing, hardware):
        with ui.row() as row:
            row.enabled = (
                not self._busy()
                and (self._storage is None or bool(self._storage["package_sufficient"]))
                and (self.key == "loopmap" or hardware is None or hardware.get("supported") is not False)
            )
            if self._button(
                row, "Install Dependencies" if missing else "Repair Dependencies", full_width=True
            ):
                self._start_install()

    def _show_license(self) -> None:
        spec = MODELS[self.key]
        source_license = licensing.source_license(spec)
        show_dialog = getattr(lf.ui, "form_dialog", None)
        open_url = getattr(lf.ui, "open_url", None)
        if not show_dialog:
            if open_url:
                open_url(source_license)
            return

        root = Path(__file__).resolve().parents[1]
        try:
            legal_code = (root / "LICENSE").read_text(encoding="utf8")
            for name in licensing.DOCUMENTS[spec.key]:
                legal_code += "\n\n" + (root / "LICENSES" / name).read_text(encoding="utf8")
            notices = (root / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        except OSError as exc:
            lf.log.warn(f"FeedForward could not read the bundled license text: {exc}")
            if open_url:
                open_url(source_license)
            return

        # The browser button opens the precise upstream notices and their links.
        # Use plain labels for Markdown links inside the native dialog.
        notices = re.sub(r"\[([^\]]+)\]\([^\n)]+\)", r"\1", notices)
        notices = re.sub(r"^#+ ", "", notices, flags=re.MULTILINE)

        def paragraphs(document: str) -> str:
            return "".join(
                f'<p style="margin-bottom: 9dp;">{escape(" ".join(part.split()))}</p>'
                for part in re.split(r"\n\s*\n", document.strip())
                if part.strip()
            )

        body = (
            '<div style="height: 320dp; overflow-y: auto; padding-right: 12dp;">'
            + paragraphs(licensing.SCOPE + " " + licensing.WARNING)
            + paragraphs(notices)
            + '<p style="font-weight: bold; margin-bottom: 9dp;">GPL-3.0-or-later and selected model terms</p>'
            + paragraphs(legal_code)
            + "</div>"
        )
        actions = {"Source license": source_license, "Model card": spec.card}
        if self.key == "lingbot2":
            actions["Upstream notices"] = LINGBOT_NOTICES_URL

        def on_close(label: str, _values: Any) -> None:
            if open_url and label in actions:
                open_url(actions[label])

        buttons = [{"label": label, "style": "secondary"} for label in actions] if open_url else []
        buttons.append({"label": "Close", "style": "primary"})
        show_dialog("feedforward-license", "FeedForward License and Notices", body, buttons, on_close)

    def draw(self, ui: Any) -> None:
        # Workers publish results. Only the UI thread interacts with the scene.
        with self._lock:
            prompt = self._device_prompt
            error = self._pending_error
            self._pending_error = None
            finished = self._finished_dataset
            self._finished_dataset = None
            checkpoint = self._pending_checkpoint
            self._pending_checkpoint = None
            preview = self._preview_ready
            self._preview_ready = None
        if checkpoint is not None:
            self._setup_reports.pop(checkpoint, None)
            if self._selection() == checkpoint:
                self._select_tab("Setup")
        if preview:
            try:
                if os.name == "nt":
                    os.startfile(str(preview))
                else:
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(preview)])
            except OSError:
                self._status_changed(f"Preview saved at {preview}")
        if error:
            lf.log.error(redact(error))
        if finished:
            dataset, use_depth, use_normals = finished
            self._open_dataset(dataset, use_depth=use_depth, use_normals=use_normals)
            if self.tab == "Open Dataset":
                self._refresh_datasets()
        if self._viewport_subscription is None:
            self._apply_import_viewport()

        with ui.column():
            self._draw_section_picker(ui)
        if self._draw_device_prompt(ui, prompt):
            return
        ui.separator()
        with ui.column():
            # Tab bodies have different widgets. Give each its own widget IDs
            # so changing tabs replaces the whole body in its new draw order.
            ui.push_id(self.tab)
            try:
                if self.tab == "Reconstruct":
                    self._draw_reconstruct(ui)
                elif self.tab == "Open Dataset":
                    self._draw_datasets(ui)
                else:
                    self._draw_setup(ui)
            finally:
                ui.pop_id()
        with ui.column():
            self._draw_status(ui)

    def _draw_status(self, ui: Any) -> None:
        busy = self._busy()
        with self._lock:
            status, progress, failed, job = self._status, self._progress, self._failed, self._job
            elapsed, started_at = self._job_elapsed, self._job_started_at
            last_progress = self._last_progress_at
        if busy or status or self._report:
            ui.separator()
        if self._report and not busy:
            ui.text_wrapped(self._report)
        if busy:
            ui.progress_bar(progress, f"{progress:.0%}")
        if job == "Reconstruction":
            seconds = int(monotonic() - started_at if elapsed is None else elapsed)
            minutes, seconds = divmod(seconds, 60)
            hours, minutes = divmod(minutes, 60)
            duration = f"{hours}h {minutes:02d}m {seconds:02d}s" if hours else f"{minutes}m {seconds:02d}s"
            label = "Reconstruction time" if progress >= 1.0 else "Elapsed"
            ui.label(f"{label} {duration}")
            if busy:
                self._draw_system_ram(ui)
                since = max(0, int(monotonic() - last_progress))
                if since >= 10 and not self._cancel.is_set():
                    ui.text_wrapped(f"Last progress update {since}s ago. Long passes may take several minutes.")
        if status:
            if failed:
                ui.text_colored(status, (1.0, 0.4, 0.3, 1.0))
            else:
                ui.text_wrapped(status)
        if busy:
            with ui.row() as row:
                row.enabled = not self._cancel.is_set()
                if self._button(row, f"Cancel {job}"):
                    self._cancel.set()
                    self._status_changed("Cancelling after the current operation...")
