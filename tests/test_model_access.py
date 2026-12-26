# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""No account, network or weights needed. Exercise real Hub storage only in a sandbox."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch, Mock

import worker

worker.bootstrap()
from feedforward import model_access as m, runtime
from feedforward.backends import Artifact


def artifact(name, data):
    return Artifact(name, len(data), hashlib.sha256(data).hexdigest())


def refusal(status=403, reason=""):
    exc = RuntimeError("sensitive signed URL and response")
    exc.response = SimpleNamespace(status_code=status)
    exc.server_message = reason
    return exc


class AccessTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.cancel = Event()
        self.progress = Mock()
        self.device = Mock()
        self.files = {"weights": b"small weights", "config": b"settings"}
        self.spec = replace(m.MODELS["loopmap"], files=tuple(artifact(k, v) for k, v in self.files.items()))
        from feedforward.licensing import receipt
        path = receipt(self.spec)
        path.parent.mkdir(parents=True)
        path.touch()
        self.enterContext(patch.dict(m.MODELS, {"loopmap": self.spec}))
        self.enterContext(patch.dict(os.environ))
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_OIDC_RESOURCE"):
            os.environ.pop(key, None)
        self.enterContext(patch.object(m, "STORE", self.root / "auth"))
        for key, value in {
            "HF_HUB_CACHE": str(self.root / "hub"),
            "HF_TOKEN_PATH": str(self.root / "global-token"),
            "HF_STORED_TOKENS_PATH": str(self.root / "global-store"),
            "ENDPOINT": m.HUB,
        }.items():
            self.enterContext(patch.object(m.constants, key, value))
        self.account = {
            "name": "example-user",
            "auth": {"accessToken": {"role": "read", "displayName": "sample"}},
        }
        self.who = self.enterContext(patch.object(m, "whoami", return_value=self.account))
        self.enterContext(patch("huggingface_hub.hf_api.whoami", return_value=self.account))
        self.cache = self.enterContext(patch.object(m, "cached", return_value=None))
        self.head = self.enterContext(patch.object(m, "get_hf_file_metadata", side_effect=self.metadata))
        self.download = self.enterContext(patch.object(m, "hf_hub_download", side_effect=self.save))
        self.secret = "hf_" + "x" * 24

    def metadata(self, url, **kwargs):
        return SimpleNamespace(
            commit_hash=self.spec.weights_revision, size=len(self.files[url.split("/")[-1]])
        )

    def save(self, repo, filename, **kwargs):
        data = self.files[filename]
        path = self.root / filename
        with kwargs["tqdm_class"](total=len(data)) as meter:
            meter.update(len(data))
        path.write_bytes(data)
        return str(path)

    def run_action(self, action="inspect", secret=None, **options):
        result = m.execute(
            dict(backend="loopmap", setup_action=action, **options),
            secret,
            self.cancel,
            self.progress,
            on_device=self.device,
        )
        self.assertNotIn(self.secret, str(result) + str(self.progress.call_args_list))
        self.assertNotIn("sensitive", str(result))
        return result

    def test_signed_out_and_existing_session(self):
        self.assertEqual(self.run_action()["state"], "signed_out")
        self.head.assert_not_called()
        with patch.object(m, "get_token", return_value=self.secret):
            result = self.run_action()
            self.assertEqual(result["user"], "example-user")
            self.assertTrue(result["access"])
            self.assertFalse(result["ready"])
            self.assertEqual(self.head.call_count, 2)
            for call in self.head.call_args_list:
                self.assertIn(self.spec.weights_revision, call.args[0])
        self.download.assert_not_called()

    def test_token_validation_scoped_store_and_disconnect(self):
        self.assertEqual(self.run_action("token", "bad")["state"], "invalid")
        self.assertEqual(self.run_action("token", self.secret)["state"], "granted")
        self.assertEqual(m.get_token(), self.secret)
        self.assertFalse((self.root / "global-token").exists())
        self.assertEqual(self.run_action("logout")["state"], "signed_out")
        self.assertFalse(m.get_token())
        self.assertTrue((m.STORE / "signed-out").is_file())

    def test_logout_without_receipt_removes_only_plugin_credentials(self):
        from feedforward.licensing import receipt
        receipt(self.spec).unlink()
        m.STORE.mkdir()
        (m.STORE / "token").write_text(self.secret)
        external = self.root / "global-token"
        external.write_text(self.secret)
        self.assertEqual(self.run_action("logout")["state"], "signed_out")
        self.assertFalse((m.STORE / "token").exists())
        self.assertEqual(external.read_text(), self.secret)

    def test_browser_scopes_and_device(self):
        client = Mock()
        client.post.return_value.json.return_value = dict(
            verification_uri="https://hf.co/oauth/device", user_code="ABCD-1234", device_code="example"
        )
        with (
            patch.object(m, "get_session", return_value=client),
            patch.object(
                m, "poll_device_token", return_value={"access_token": self.secret, "expires_in": 3600}
            ),
        ):
            self.assertEqual(self.run_action("browser")["state"], "granted")
            self.assertEqual(self.device.call_args_list[0].args, ("ABCD-1234", "https://hf.co/oauth/device"))
            self.device.assert_called_with("", "")
            self.assertNotIn("ABCD-1234", str(self.progress.call_args_list))
            self.assertEqual(client.post.call_args.kwargs["data"]["scope"], "openid profile gated-repos")
            self.assertEqual(m.get_token(), self.secret)
            client.post.return_value.json.return_value["verification_uri"] = "https://example.org"
            self.assertEqual(self.run_action("browser")["state"], "login_failed")
            self.assertEqual(self.device.call_count, 2)

    def test_errors_are_specific_only_when_supported(self):
        with patch.object(m, "get_token", return_value=self.secret):
            self.who.side_effect = refusal(401)
            self.assertEqual(self.run_action()["state"], "invalid")
            self.head.assert_not_called()
            self.who.side_effect = None
            for exc, state in [
                (refusal(), "restricted"),
                (refusal(403, "awaiting a review"), "pending"),
                (refusal(403, "request has been rejected"), "denied"),
                (refusal(403, "fine-grained token permissions"), "permissions"),
                (ConnectionError(self.secret), "network"),
                (refusal(429), "rate_limit"),
            ]:
                self.head.side_effect = exc
                result = self.run_action("download")
                self.assertEqual(result["state"], state)
                self.assertFalse(result["access"])
                self.assertEqual(result["user"], "example-user")
            self.download.assert_not_called()

    def test_download_checks_every_file_before_writing(self):
        self.head.side_effect = [self.metadata("weights"), refusal()]
        with patch.object(m, "get_token", return_value=self.secret):
            self.assertEqual(self.run_action("download")["state"], "restricted")
        self.download.assert_not_called()

    def test_recovery_and_cached_offline(self):
        def lookup(spec, item):
            path = self.root / item.filename
            return path if path.exists() else None

        def stop(repo, filename, **kwargs):
            if filename == "config":
                self.cancel.set()
            return self.save(repo, filename, **kwargs)

        self.cache.side_effect = lookup
        self.download.side_effect = stop
        with patch.object(m, "get_token", return_value=self.secret):
            with self.assertRaises(InterruptedError):
                self.run_action("download")
            self.cancel.clear()
            self.download.reset_mock()
            self.download.side_effect = self.save
            self.assertTrue(self.run_action("download")["ready"])
            self.assertEqual(self.download.call_count, 1)
            self.assertEqual(self.download.call_args.args[1], "config")
            self.assertEqual(self.download.call_args.kwargs["revision"], self.spec.weights_revision)
            self.assertIn("bytes", str(self.progress.call_args_list))
        self.head.reset_mock()
        self.who.reset_mock()
        self.assertTrue(self.run_action("prepare", offline=True)["ready"])
        (self.root / "weights").write_bytes(b"X" * len(self.files["weights"]))
        self.assertEqual(self.run_action(offline=True)["state"], "offline")
        self.head.assert_not_called()
        self.who.assert_not_called()
        with patch.object(m, "get_token", return_value=self.secret):
            self.assertTrue(self.run_action("download")["ready"])
            self.assertTrue(self.download.call_args.kwargs["force_download"])

    def test_missing_gated_checkpoint_on_launch_never_signs_in_or_downloads(self):
        from feedforward.backends import CheckpointRequired
        from feedforward.pipeline import prepare_model

        with patch.object(m, "session") as session:
            for offline in (True, False):
                with self.assertRaises(CheckpointRequired):
                    prepare_model(dict(backend="loopmap", offline=offline), self.cancel, self.progress)
            session.assert_not_called()
            self.head.assert_not_called()
            self.download.assert_not_called()

    def test_bad_download_and_free_space(self):
        with patch.object(m, "get_token", return_value=self.secret):
            with patch.object(m.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
                self.assertEqual(self.run_action("download")["state"], "disk")
                self.download.assert_not_called()
            self.download.side_effect = None
            self.download.return_value = str(self.root / "absent")
            self.assertEqual(self.run_action("download")["state"], "corrupt")

    def test_anonymous_public_model(self):
        spec = replace(self.spec, gated=False)
        with patch.dict(m.MODELS, {"loopmap": spec}), patch.object(m, "session") as session:
            self.assertTrue(self.run_action("prepare")["ready"])
            session.assert_not_called()
            for call in self.download.call_args_list:
                self.assertIs(call.kwargs["token"], False)

    def test_worker_has_no_secret_in_arguments_or_diagnostics(self):
        proc = Mock()
        proc.stdout = io.StringIO("sensitive " + self.secret + "\n")
        proc.poll.return_value = proc.returncode = 1
        with patch.object(runtime.subprocess, "Popen") as start:
            start.return_value.__enter__.return_value = proc
            settings = dict(backend="loopmap", setup_action="token")
            with self.assertRaises(RuntimeError) as failure:
                runtime.run_setup(settings, self.cancel, self.progress, self.secret)
            self.assertNotIn(
                self.secret, str(failure.exception) + str(start.call_args) + json.dumps(settings)
            )
            self.assertEqual(start.call_args.kwargs["stderr"], runtime.subprocess.DEVNULL)
            self.assertEqual(json.loads(proc.stdin.write.call_args.args[0]), self.secret)

    def test_live_client_resumes_a_mocked_interrupted_transfer(self):
        from contextlib import contextmanager
        from huggingface_hub import file_download as fd

        data = self.files["weights"]
        requests = []

        @contextmanager
        def interrupted(**kwargs):
            requests.append(dict(kwargs["headers"]))
            resumed = len(requests) == 2
            response = Mock(status_code=206 if resumed else 200, headers={})

            def chunks(**kwargs):
                if not resumed:
                    yield data[:3]
                    raise fd.httpx2.ReadTimeout("mock interruption")
                yield data[3:]

            response.iter_bytes = chunks
            yield response

        out = io.BytesIO()
        meter = m.byte_progress(self.spec.files[0], 0, len(data), self.cancel, self.progress)
        with (
            patch.object(fd, "http_stream_backoff", interrupted),
            patch.object(fd.time, "sleep"),
            patch.object(fd, "hf_raise_for_status"),
            patch.object(fd, "_get_file_length_from_http_response", return_value=len(data)),
        ):
            fd.http_get("https://huggingface.co/example", out, expected_size=len(data), tqdm_class=meter)
        self.assertEqual(requests[1]["Range"], "bytes=3-")
        self.assertEqual(out.getvalue(), data)

    def test_revision_mismatch_blocks_download(self):
        self.head.side_effect = None
        self.head.return_value = SimpleNamespace(commit_hash="unexpected", size=self.spec.files[0].size)
        with patch.object(m, "get_token", return_value=self.secret):
            self.assertEqual(self.run_action("download")["state"], "incompatible")
        self.download.assert_not_called()

    def test_local_files_and_no_login(self):
        for name, data in self.files.items():
            (self.root / name).write_bytes(data)
        with patch.object(m, "session") as session:
            self.assertTrue(self.run_action(checkpoint=str(self.root / "weights"))["ready"])
            (self.root / "weights").write_bytes(b"invalid")
            self.assertEqual(self.run_action(checkpoint=str(self.root / "weights"))["state"], "local")
            session.assert_not_called()
        self.download.assert_not_called()
