# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline compliance regression checks."""

import hashlib
from dataclasses import replace
from pathlib import Path
import tempfile
from threading import Event
import tomllib
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import worker

worker.bootstrap()
from feedforward import installer, licensing, model_access, pipeline, privacy
from feedforward.backends import MODELS, Artifact
from tools import package_plugin


class LicensingTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.home))

    def test_change_invalidates_review(self):
        spec = MODELS["omega"]
        marker = licensing.receipt(spec)
        marker.parent.mkdir(parents=True)
        marker.touch()
        self.assertTrue(licensing.acknowledged(spec))
        for field in ("hub", "revision", "weights_revision", "license", "license_url", "restriction"):
            self.assertFalse(licensing.acknowledged(replace(spec, **{field: "changed"})))
        with patch.dict(licensing.DOCUMENTS, omega=(licensing.FAIR,)):
            self.assertFalse(licensing.acknowledged(spec))
        self.assertFalse(licensing.acknowledged(MODELS["loopmap"]))
        self.assertTrue(licensing.acknowledged(MODELS["lingbot1"]))

    def test_no_install_check_download_or_reconstruction_before_review(self):
        with (patch.object(model_access, "transfer") as download,
              patch.object(model_access, "cached") as cache,
              patch.object(installer, "_run") as run):
            for spec in MODELS.values():
                if spec.key == "lingbot1":
                    continue
                with self.assertRaises(PermissionError):
                    installer.install_dependencies(Event(), Mock(), spec.key)
                for mode in ("inspect", "download", "prepare"):
                    for extra in ({}, {"offline": True}, {"checkpoint": "manual"}):
                        result = model_access.execute(dict(backend=spec.key, setup_action=mode, **extra),
                                                      None, Event(), Mock())
                        self.assertEqual(result["state"], "acknowledgement")
                with self.assertRaises(PermissionError):
                    pipeline.run_pipeline(dict(spec.options(), offline=True), Event(), Mock())
            download.assert_not_called()
            cache.assert_not_called()
            run.assert_not_called()

    def test_local_and_cached_offline_after_review(self):
        for key in ("lingbot2", "omega", "loopmap"):
            spec = MODELS[key]
            files = []
            for item in spec.files:
                (self.home / item.filename).write_bytes(b"mock")
                files.append(Artifact(item.filename, 4, hashlib.sha256(b"mock").hexdigest()))
            spec = replace(spec, files=tuple(files))
            marker = licensing.receipt(spec)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
            with (patch.dict(MODELS, {key: spec}), patch.object(model_access, "session") as login,
                  patch.object(model_access, "verify") as network,
                  patch.object(model_access, "cached", side_effect=lambda s, i: self.home / i.filename)):
                for checkpoint in ("", str(self.home / spec.filename)):
                    result = model_access.execute(dict(backend=key, setup_action="prepare", offline=True,
                        checkpoint=checkpoint, config=str(self.home / "config.json")), None, Event(), Mock())
                    self.assertTrue(result["ready"], result)
                login.assert_not_called()
                network.assert_not_called()

    def test_verified_legacy_checkpoint_uses_config_revision(self):
        data = licensing.usage(MODELS["lingbot2"], "private/local.pt")
        self.assertEqual(data["checkpoint_revision"], MODELS["lingbot2"].weights_revision)
        self.assertIn("pinned config", data["checkpoint_source"])
        self.assertNotIn("private", licensing.notice(data))

    def test_filter_credentials(self):
        for value in ("hf_1234567890abc", "Bearer xyz", "https://example.org/?Signature=xyz",
                      "access_token=xyz", "Authorization: Bearer xyz"):
            self.assertNotIn(value, privacy.redact(value))

    def test_distribution(self):
        root = package_plugin.ROOT
        project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["version"], licensing.VERSION)
        self.assertEqual(project["license"], "GPL-3.0-or-later")
        with ZipFile(package_plugin.build(self.home)) as archive:
            self.assertIsNone(archive.testzip())
            names = archive.namelist()
            self.assertCountEqual(names, ["feedforward/" + p for p in package_plugin.FILES])
            for name in ("LICENSE", "COPYRIGHT", "PRIVACY.md", "THIRD_PARTY_NOTICES.md",
                         "README.md", "SETUP.md", "licensing.py", "privacy.py", "compute.py"):
                self.assertIn("feedforward/" + name, names)
            for path in (root / "LICENSES").glob("*.txt"):
                self.assertEqual(archive.read("feedforward/LICENSES/" + path.name), path.read_bytes())
            for name in names:
                self.assertNotRegex(name, r"(?i)(?:\.venv|token|__pycache__|\.pt$|\.ply$|\.safetensors$)")
