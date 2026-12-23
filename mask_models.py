# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Optional public checkpoints. No implicit downloads or reconstruction environment changes."""

import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.error
import urllib.request

PP = "opencv/human_segmentation_pphumanseg"
SAM = "facebook/sam2.1-hiera-tiny"
REVISIONS = {PP: "e876e63603f6c65c1a22576bfd5fc7c07ecf9eb9", SAM: "de431c4043854a71d8101e17995dfe596bf101a5"}
FULL = (PP, "human_segmentation_pphumanseg_2023mar.onnx", 6163938,
        "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24")
FILES = {
    "light": [(PP, "human_segmentation_pphumanseg_2023mar_int8bq.onnx", 1734724,
               "1da023e95e3adbeef16ac2862767b53b86a743ff26a34692e0833d7e088f0231")],
    "balanced": [FULL],
    "sam": [FULL,
            (SAM, "config.json", 5695, "860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce"),
            (SAM, "preprocessor_config.json", 683, "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d"),
            (SAM, "model.safetensors", 155908064, "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7")],
}
LABELS = {"light": "Lightweight", "balanced": "Balanced", "sam": "Detailed"}
PICKER = {"light": "Lightweight (PP-HumanSeg INT8 BQ)", "balanced": "Balanced (PP-HumanSeg FP32)",
          "sam": "Detailed (SAM 2.1 Tiny + PP-HumanSeg)"}
DETAILS = {"light": "PP-HumanSeg INT8 BQ (1.73 MB)", "balanced": "PP-HumanSeg (6.16 MB)",
           "sam": "SAM 2.1 Tiny (155.91 MB) + PP-HumanSeg (6.16 MB) for prompts + Transformers runtime"}
RUNTIME = "4.57.6"


def folder(key):
    if key not in FILES:
        raise ValueError("Unknown masking model.")
    return Path.home() / ".lichtfeld/feedforward/masking" / ("v1-" + key)


def ready(key):
    root = folder(key)
    try:
        return (root / ".installed").read_bytes() == key.encode("ascii") and all(
            (root / name).stat().st_size == size for _, name, size, _ in FILES[key]
        ) and (key != "sam" or (root / "runtime/transformers/__init__.py").is_file())
    except OSError:
        return False


def verify(key):
    root = folder(key)
    if ready(key):
        for _, name, _, expected in FILES[key]:
            with (root / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    break
        else:
            return root
    raise ValueError("Masking files missing or damaged. Remove and download this preset again.")


def remove(key):
    root = folder(key)
    marker = root / ".installed"
    allowed = {".installed", *(name for _, name, _, _ in FILES[key])}
    if key == "sam":
        allowed.add("runtime")
    if (root.resolve() != root.absolute() or not marker.is_file()
            or marker.read_bytes() != key.encode("ascii")
            or any(p.name not in allowed or p.resolve() != p.absolute()
                   or (p.name != "runtime" and p.is_dir()) for p in root.iterdir())):
        raise ValueError("Cannot remove an unmanaged masking folder.")
    # Each preset owns a separate directory, including its prompt model and runtime.
    shutil.rmtree(root)


def install(key, uv, python, cancel, progress):
    from .installer import _run

    root = folder(key)
    if root.exists():
        raise ValueError("Remove the existing masking preset first.")
    root.parent.mkdir(parents=True, exist_ok=True)
    total = sum(item[2] for item in FILES[key])
    received = 0
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        for repo, name, size, expected in FILES[key]:
            url = f"https://huggingface.co/{repo}/resolve/{REVISIONS[repo]}/{name}"
            digest = hashlib.sha256()
            length = 0
            try:
                with urllib.request.urlopen(url, timeout=45) as response, (stage / name).open("xb") as out:
                    while chunk := response.read(1024 * 1024):
                        if cancel.is_set():
                            raise InterruptedError()
                        length += len(chunk)
                        if length > size:
                            raise ValueError("Unexpected masking file size.")
                        out.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
                        progress(0.8 * received / total, f"Downloading {LABELS[key]} masking files")
            except (urllib.error.URLError, TimeoutError):
                raise RuntimeError("Could not download masking files from Hugging Face. Check connectivity.") from None
            if length != size or digest.hexdigest() != expected:
                raise ValueError("Masking file verification failed. No files installed.")
        if key == "sam":
            _run([str(uv), "pip", "install", "--python", str(python), "--target", str(stage / "runtime"),
                  "--no-config", "--only-binary", ":all:", "--index-url", "https://pypi.org/simple",
                  "transformers==" + RUNTIME, "numpy==2.2.6", "huggingface-hub==0.36.2"],
                 cwd=stage, cancel=cancel, progress=progress, fraction=0.85, stage="Installing isolated SAM runtime")
        if cancel.is_set():
            raise InterruptedError()
        (stage / ".installed").write_text(key, encoding="ascii")
        stage.rename(root)
    progress(1.0, f"{LABELS[key]} masking installed. Loaded only while generating masks.")


def load(key):
    """Called only by the short-lived, offline CPU masking worker."""
    root = verify(key)
    # Use the worker's NumPy ABI for its OpenCV and SciPy wheels.
    import cv2
    import numpy as np

    if key == "sam":
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        sys.path.insert(0, str(root / "runtime"))
    cv2.setNumThreads(2)
    net = cv2.dnn.readNetFromONNX(str(root / FILES[key][0][1]))
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    refine = _sam_refiner(root) if key == "sam" else None

    def segment(rgb):
        h, w = rgb.shape[:2]
        blob = cv2.dnn.blobFromImage(rgb, 1 / 127.5, (192, 192), (127.5,)*3)
        net.setInput(blob)
        scores = net.forward()[0]
        person = cv2.resize(scores[1] - scores[0], (w, h)) > 0
        if refine and person.any():
            return refine(rgb, person)
        return person

    return segment


def _sam_refiner(root):
    import json
    import cv2
    import numpy as np
    import torch
    from transformers import Sam2Config, Sam2Model

    torch.set_num_threads(min(4, torch.get_num_threads()))
    config = Sam2Config.from_dict(json.loads((root / "config.json").read_text()))
    model, info = Sam2Model.from_pretrained(str(root), config=config, local_files_only=True,
                                          use_safetensors=True, output_loading_info=True)
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise RuntimeError("SAM 2.1 Tiny model and runtime do not match.")
    model.eval()
    pre = json.loads((root / "preprocessor_config.json").read_text())
    size = pre["size"]["width"]
    mean, std = (np.asarray(pre[k], np.float32) for k in ("image_mean", "image_std"))

    @torch.inference_mode()
    def refine(rgb, person):
        h, w = person.shape
        _, labels, stats, _ = cv2.connectedComponentsWithStats(person.astype(np.uint8))
        objects = sorted(range(1, len(stats)), key=lambda i: -int(stats[i, 4]))
        objects = [i for i in objects[:12] if stats[i, 4] >= 32]
        if not objects:
            return person
        boxes = []
        for i in objects:
            x, y, bw, bh = stats[i, :4]
            boxes.append([x/w, y/h, (x+bw)/w, (y+bh)/h])
        image = cv2.resize(rgb, (size, size)).astype(np.float32) / 255
        pixels = torch.from_numpy((image - mean) / std).permute(2, 0, 1)[None]
        result = model(pixel_values=pixels, input_boxes=torch.tensor([boxes], dtype=torch.float32)*size,
                       multimask_output=False)
        output = person.copy()
        for i, mask in zip(objects, result.pred_masks[0, :, 0].numpy(), strict=True):
            refined = cv2.resize(mask, (w, h)) > 0
            seed = labels == i
            # Reject unrelated objects and catastrophic over-segmentation.
            if (refined & seed).sum() >= 0.45 * stats[i, 4] and refined.sum() <= 3 * stats[i, 4]:
                output[seed] = False
                output |= refined
        return output

    return refine
