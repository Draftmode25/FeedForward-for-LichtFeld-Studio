# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

import hashlib
import io
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import worker

worker.bootstrap()
from feedforward import mask_models as models, masking
from feedforward.colmap import prepare_masks


def quiet(*args):
    pass


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        self.cancel = threading.Event()
        self.settings = dict(auto_mask=dict(masking.DEFAULTS, expansion=0))
        self.dest = self.root / "masks"

    def frames(self, count):
        frames = [self.root / f"frame{i}.jpg" for i in range(count)]
        for p in frames:
            Image.new("RGB", (65, 65), "white").save(p)
        return frames

    def excluded(self, index):
        return ~masking._binary(self.dest / f"frame{index}.png", (65, 65))

    def test_only_selected_preset_and_verified_files(self):
        self.assertEqual(list(models.FILES), ["light", "balanced", "sam"])
        self.assertEqual(masking.metadata(dict(masking.DEFAULTS, model="sam"))["sources"], models.REVISIONS)
        for key in models.FILES:
            notice = masking.usage_notice(dict(masking.DEFAULTS, model=key))
            self.assertIn(models.REVISIONS[models.PP], notice)
            self.assertEqual(models.REVISIONS[models.SAM] in notice, key == "sam")
            self.assertIn("Apache-2.0", notice)
        with patch("urllib.request.urlopen") as request:
            with self.assertRaisesRegex(ValueError, "Download"):
                masking.validate(self.settings["auto_mask"])
            request.assert_not_called()
            file = (models.PP, "model.onnx", 3, hashlib.sha256(b"abc").hexdigest())
            with patch.dict(models.FILES, {"light": [file]}):
                request.return_value = io.BytesIO(b"bad")
                with self.assertRaisesRegex(ValueError, "verification"):
                    models.install("light", None, None, self.cancel, quiet)
                self.assertFalse(models.folder("light").exists())
                request.return_value = io.BytesIO(b"abc")
                models.install("light", None, None, self.cancel, quiet)
                self.assertIn(models.REVISIONS[models.PP], request.call_args.args[0])
                root = models.verify("light")
                self.assertFalse(models.ready("balanced"))
                (root / "model.onnx").write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    models.verify("light")
                (root / "unrelated").touch()
                with self.assertRaises(ValueError):
                    models.remove("light")
                (root / "unrelated").unlink()
                models.remove("light")
                self.assertFalse(root.exists())

    @patch.object(models, "ready", return_value=True)
    def test_no_fixed_ground_exclusion_and_mask_polarity(self, ready):
        frames = self.frames(6)
        s = dict(self.settings, panorama=True, pano_count=4, pano_fov=100, pano_pitch=0)
        with patch.object(models, "load") as load:
            detected = np.zeros((65, 65), bool)
            detected[20:25, 28:36] = True
            load.return_value.return_value = detected
            masking.generate(frames, self.dest, s, self.cancel, quiet)
        self.assertFalse(self.excluded(4).any())
        np.testing.assert_array_equal(self.excluded(5), detected)
        view = SimpleNamespace(depth=np.ones((65, 65)), path=frames[-1], size=(65,65),
                               confidence=None, mask=None, transform=np.eye(3))
        prepare_masks([view], {"training_masks": self.dest}, {})
        np.testing.assert_array_equal(view.mask, ~self.excluded(5))
        view.mask = None
        prepare_masks([view], {"mask_dir": self.dest}, {})
        np.testing.assert_array_equal(view.mask, self.excluded(5))

    @patch.object(models, "ready", return_value=True)
    def test_bottom_only_uses_all_lower_cameras_and_skips_sides_and_top(self, ready):
        frames = self.frames(9)
        s = dict(self.settings, panorama=True, pano_count=4, pano_fov=100, pano_pitch=0, pano_top=2, pano_bottom=3)
        s["auto_mask"]["ground_only"] = True
        with patch.object(models, "load") as load:
            load.return_value.return_value = np.ones((65, 65), bool)
            masking.generate(frames, self.dest, s, self.cancel, quiet)
            self.assertEqual(load.return_value.call_count, 3)
        for i in (4, 5):
            self.assertFalse(self.excluded(i).any())
        for i in (6, 7, 8):
            self.assertTrue(self.excluded(i).all())
        with patch.object(models, "load"), self.assertRaisesRegex(ValueError, "no bottom views"):
            masking.generate(frames[:6], self.root / "empty", dict(s, pano_bottom=0), self.cancel, quiet)

    @patch.object(models, "ready", return_value=True)
    def test_ground_projection_and_skip_sky(self, ready):
        frames = self.frames(6)
        s = dict(self.settings, panorama=True, pano_count=4, pano_fov=120, pano_pitch=0)
        s["auto_mask"].update(ground_only=True)
        with patch.object(models, "load") as load:
            load.return_value.return_value = np.ones((65, 65), bool)
            masking.generate(frames, self.dest, s, self.cancel, quiet)
            load.return_value.assert_called_once()
        self.assertTrue(self.excluded(5).all())
        self.assertFalse(self.excluded(4).any())
        for i in range(4):
            self.assertTrue(self.excluded(i)[-1, 32])
            self.assertFalse(self.excluded(i)[32, 32])

    @patch.object(models, "ready", return_value=True)
    def test_temporal_fill_stays_inside_clip_and_merges_manual_masks(self, ready):
        frames = self.frames(5)
        manual = self.root / "manual"
        manual.mkdir()
        for frame in frames:
            im = Image.new("L", (65, 65))
            im.putpixel((0,0), 255)
            im.save(manual / (frame.stem + ".png"))
        with patch.object(models, "load") as load:
            load.return_value.side_effect = [np.full((65, 65), v, bool) for v in (1,0,1,0,1)]
            masking.generate(frames, self.dest, dict(self.settings, mask_dir=manual),
                             self.cancel, quiet, clip_ids=[1, 1, 1, 2, 2])
        self.assertTrue(self.excluded(1).all())
        self.assertFalse(self.excluded(3)[32,32])
        self.assertTrue(self.excluded(3)[0,0])
