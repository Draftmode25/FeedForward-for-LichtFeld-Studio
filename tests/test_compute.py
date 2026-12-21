# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Device and installation coverage without loading GPU runtimes in the host."""

import os
import tomllib
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import worker

worker.bootstrap()
from feedforward import compute, installer
from feedforward.backends.loopmap import _memory_options
from feedforward.backends import MODELS


def fake_torch(cuda=False, hip=False, sm=8, xpu=False, mps=False):
    t = Mock()
    t.version.hip = "6.4" if hip else None
    t.cuda.is_available.return_value = cuda
    t.cuda.get_device_capability.return_value = (sm, 0)
    t.cuda.get_device_properties.return_value.total_memory = 8 * compute.GIB
    t.xpu.is_available.return_value = xpu
    t.backends.mps.is_available.return_value = mps
    return t


class DeviceTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {compute.DEVICE_ENV: "auto"}))

    def test_auto_priority_and_older_cuda(self):
        for sm in (7, 8, 9):
            self.assertEqual(compute.select(fake_torch(cuda=True, sm=sm, xpu=True), "loopmap"), "cuda")
        self.assertEqual(compute.select(fake_torch(cuda=True, sm=6), "loopmap"), "cpu")
        self.assertEqual(compute.select(fake_torch(xpu=True, mps=True), "loopmap"), "xpu")
        self.assertEqual(compute.select(fake_torch(mps=True), "loopmap"), "mps")
        self.assertEqual(compute.select(fake_torch(), "loopmap"), "cpu")

    def test_hip_uses_cuda_namespace_without_sm_check(self):
        t = fake_torch(cuda=True, hip=True)
        self.assertEqual(compute.select(t, "loopmap"), "rocm")
        self.assertEqual(compute.namespace("rocm"), "cuda")
        t.cuda.get_device_capability.assert_not_called()

    def test_other_backends_retain_nvidia_guards(self):
        for key in ("lingbot1", "lingbot2", "omega"):
            for t in (fake_torch(), fake_torch(cuda=True, sm=7), fake_torch(cuda=True, hip=True)):
                with self.assertRaises(RuntimeError):
                    compute.select(t, key)
            t = fake_torch(cuda=True)
            self.assertEqual(compute.select(t, key), "cuda")
            t.cuda.get_device_properties.return_value.total_memory = 4 * compute.GIB
            with self.assertRaises(RuntimeError):
                compute.select(t, key)

    def test_explicit_selection_never_silently_switches(self):
        t = fake_torch(cuda=True)
        os.environ[compute.DEVICE_ENV] = "xpu"
        with self.assertRaises(RuntimeError):
            compute.select(t, "loopmap")
        os.environ[compute.DEVICE_ENV] = "cpu"
        self.assertEqual(compute.select(t, "loopmap"), "cpu")
        os.environ[compute.DEVICE_ENV] = "typo"
        with self.assertRaises(ValueError):
            compute.select(t, "loopmap")

    def test_cpu_and_metal_never_measure_cuda(self):
        for target in ("cpu", "mps"):
            t = fake_torch()
            runtime = compute.Runtime(t, target)
            self.assertEqual(runtime.finish(), (None, None))
            runtime.clear()
            self.assertFalse(t.cuda.mock_calls)
            if target == "mps":
                t.mps.synchronize.assert_called_once()
                t.mps.empty_cache.assert_called_once()

    def test_mlx_requires_metal_and_uses_native_peak(self):
        mx = Mock()
        mx.get_peak_memory.return_value = 3 * compute.GIB
        os.environ[compute.DEVICE_ENV] = "mlx"
        with (patch.object(compute.sys, "platform", "darwin"),
              patch.object(compute.platform, "machine", return_value="arm64"),
              patch.dict("sys.modules", {"mlx": SimpleNamespace(core=mx), "mlx.core": mx})):
            t = fake_torch(mps=True)
            runtime = compute.Runtime(t, compute.select(t, "loopmap"))
            self.assertEqual(runtime.finish(), (3, None))
            runtime.clear()
            mx.clear_cache.assert_called_once()
            mx.metal.is_available.return_value = False
            with self.assertRaises(RuntimeError):
                compute.select(t, "loopmap")

    def test_memory_policy(self):
        for target in ("cpu", "mps", "mlx", "cuda", "rocm", "xpu"):
            opts = _memory_options(dict(MODELS["loopmap"].options(), _target=target), SimpleNamespace)
            self.assertEqual(opts.quantize_weights, target != "cpu")
            self.assertEqual(opts.host_offload_above_patches is None, target in ("cpu", "mps", "mlx"))

    def test_xpu_metrics(self):
        t = fake_torch(xpu=True)
        t.xpu.mem_get_info.return_value = (6 * compute.GIB, 8 * compute.GIB)
        t.xpu.max_memory_allocated.return_value = 2 * compute.GIB
        t.xpu.max_memory_reserved.return_value = 3 * compute.GIB
        r = compute.Runtime(t, "xpu")
        self.assertEqual(r.free, 6)
        self.assertEqual(r.finish(), (2, 3))
        r.clear()
        self.assertFalse(t.cuda.mock_calls)

    def test_platform_install_hints(self):
        with patch.object(compute.sys, "platform", "linux"), patch.object(compute, "intel_gpu", return_value=True):
            with patch.object(Path, "exists", lambda path: str(path).endswith("kfd")):
                self.assertEqual(compute.wheel_target({}), "rocm")
            with patch.object(Path, "exists", return_value=False), patch.object(Path, "is_dir", return_value=False):
                self.assertEqual(compute.wheel_target({}), "xpu")
        with patch.object(compute.sys, "platform", "darwin"), patch.object(compute.platform, "machine", return_value="arm64"):
            self.assertEqual(compute.wheel_target({}), "mps")

    def test_cuda_install_scopes_index_to_device_wheels(self):
        def check_command(command, **kwargs):
            if "-r" not in command:
                return
            path = Path(command[command.index("-r") + 1])
            manifests.append((path, tomllib.loads(path.read_text(encoding="utf-8"))))
            self.assertIn("https://pypi.org/simple", command)
            self.assertFalse({"--no-config", "--exclude-newer", "--index-strategy"}.intersection(command))

        for key in MODELS:
            manifests = []
            report = dict(name="test", message="", supported=True, detected=True)
            with (self.subTest(key=key), patch("feedforward.licensing.require_ack"),
                  patch.dict(os.environ, {compute.DEVICE_ENV: "cuda"}),
                  patch.object(installer, "hardware_report", return_value=report),
                  patch.object(installer, "interpreter", return_value=Path(__file__)),
                  patch.object(installer, "_run", side_effect=check_command)):
                installer.install_dependencies(Event(), Mock(), key, uv=__file__)
                [(path, manifest)] = manifests
                self.assertFalse(path.exists())
                pins = ["torch==2.8.0+cu128"]
                if key in ("lingbot1", "omega"):
                    pins.append("torchvision==0.23.0+cu128")
                self.assertEqual(manifest["project"]["dependencies"], pins)
                uv = manifest["tool"]["uv"]
                self.assertEqual(uv["index"], [dict(name="pytorch", explicit=True,
                                                    url="https://download.pytorch.org/whl/cu128")])
                self.assertEqual(uv["sources"], {pin.split("==")[0]: {"index": "pytorch"} for pin in pins})

    def test_install_without_nvidia(self):
        def inspect(command, **kwargs):
            if "-r" in command:
                manifests.append(Path(command[command.index("-r") + 1]).read_text(encoding="utf-8"))

        for target, index in (("cpu", "/cpu"), ("xpu", "/xpu"), ("rocm", "/rocm6.4"),
                              ("mps", "pypi.org"), ("mlx", "pypi.org")):
            manifests = []
            os.environ[compute.DEVICE_ENV] = target
            with (patch("feedforward.licensing.require_ack"),
                  patch.object(installer, "hardware_report", return_value={"supported": False}),
                  patch.object(installer, "interpreter", return_value=Path(__file__)),
                  patch.object(installer, "_run", side_effect=inspect) as run):
                installer.install_dependencies(Event(), Mock(), "loopmap", uv=__file__)
            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn(index, " ".join(commands[0] + manifests))
            if target in ("xpu", "rocm"):
                self.assertIn(f"pytorch-triton-{target}==3.4.0", manifests[0])
            self.assertNotIn("triton-windows", str(commands))
            self.assertEqual("mlx==" in str(commands), target == "mlx")

    def test_explicit_standalone_review_is_revision_bound(self):
        from tempfile import TemporaryDirectory
        from feedforward import licensing
        with TemporaryDirectory() as root, patch.object(Path, "home", return_value=Path(root)):
            spec = MODELS["loopmap"]
            with self.assertRaises(ValueError):
                licensing.record_review(spec, "old-revision")
            self.assertFalse(licensing.acknowledged(spec))
            licensing.record_review(spec, licensing.receipt(spec).name)
            self.assertTrue(licensing.acknowledged(spec))

    def test_adapter_routes_all_targets_and_records_real_engine(self):
        import sys
        from feedforward.backends import loopmap
        for target in ("rocm", "cuda", "mlx", "mps", "xpu", "cpu"):
            mapper = Mock()
            mapper.accelerated_inference = SimpleNamespace(preset="balanced", backend="pytorch")
            mapper.memory_efficient_inference = None
            arrays = dict(camera_to_world=[], intrinsics=[], depth=[], points=[])
            mapper.loop.return_value = SimpleNamespace(
                stop_result=SimpleNamespace(**arrays), executed_steps=1, stop_step=1
            )
            factory = Mock(return_value=mapper)
            package = SimpleNamespace(
                LoopMapper=SimpleNamespace(from_checkpoint=factory),
                AdaptiveStoppingConfig=SimpleNamespace,
                MemoryEfficientInference=SimpleNamespace,
                load_image_sequence=Mock(return_value=SimpleNamespace(transforms=[], images=[])),
            )
            from contextlib import nullcontext
            with (patch.dict(sys.modules, {"loopmap": package, "torch": SimpleNamespace(inference_mode=nullcontext)}),
                  patch.object(loopmap, "checkpoint", return_value="fixture"),
                  patch.object(loopmap, "_configure_compiler") as compiler):
                result = loopmap.reconstruct([], dict(MODELS["loopmap"].options(), _target=target), Event(), Mock())
            self.assertEqual(compiler.called, target == "cuda")
            self.assertEqual(factory.call_args.kwargs["device"], "cuda" if target == "rocm" else target)
            self.assertEqual(result.diagnostics["device"], target)
            self.assertEqual(result.diagnostics["engine"], "mlx" if target == "mlx" else "pytorch")
