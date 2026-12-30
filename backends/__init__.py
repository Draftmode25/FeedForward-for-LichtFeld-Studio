# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Lightweight registry. The host must never import any inference package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Any
from pathlib import Path
from threading import Event

Progress = Callable[[float, str], None]
QUALITY = ("Fast", "Balanced", "High Quality", "Custom")
LOOPMAP_ACCELERATION = ("auto", "balanced", "low_vram", "sparse", "off")


class CheckpointRequired(RuntimeError):
    """The selected gated checkpoint needs attention in Setup."""


class Backend(Protocol):
    def __call__(self, frames: list[Path], settings: dict, cancel: Event, progress: Progress) -> "Result": ...


@dataclass
class View:
    """CPU arrays. OpenCV camera axes, integer pixel centers, camera-Z depth.

    transform maps oriented training image centers to depth pixel centers.
    World points and RGB may be supplied or sampled lazily from depth and path.
    """

    path: Path
    source_id: str
    size: tuple[int, int]
    transform: Any
    c2w: Any
    K: Any
    depth: Any
    confidence: Any = None
    rgb: Any = None
    world: Any = None
    mask: Any = None


@dataclass
class Result:
    views: list[View]
    diagnostics: dict
    scale: str = "relative"


@dataclass(frozen=True)
class Artifact:
    filename: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Spec:
    key: str
    name: str
    description: str
    repo: str
    revision: str
    hub: str
    weights_revision: str
    files: tuple[Artifact, ...]
    license_url: str
    restriction: str
    module: str
    license: str
    minimum: int
    budgets: tuple[int, int, int]
    profiles: dict
    gated: bool = False
    confidence: bool = True
    method: str = "Feed-forward"

    @property
    def filename(self):
        return self.files[0].filename

    @property
    def download_bytes(self):
        return sum(f.size for f in self.files)

    def options(self, quality=1):
        return dict(
            backend=self.key,
            max_frames=self.budgets[quality],
            **{k: values[quality] for k, values in self.profiles.items()},
        )

    @property
    def archive(self):
        return f"https://github.com/{self.repo}/archive/{self.revision}.zip"

    @property
    def card(self):
        return "https://huggingface.co/" + self.hub

    @property
    def imports(self):
        modules = [
            "torch",
            "numpy",
            "scipy",
            "PIL",
            "cv2",
            "einops",
            "huggingface_hub",
            "safetensors",
            self.module,
        ]
        if self.key in ("lingbot1", "omega"):
            modules.append("torchvision")
        if self.key == "lingbot2":
            modules.append("flashinfer")
        return modules


FAIR = "FAIR Noncommercial Research License v1"
RESEARCH = "Noncommercial research only, including results and outputs. No commercial uses. Follow the FAIR Acceptable Use Policy. Individual Hub approval required for gated downloads."
MODELS = {
    s.key: s
    for s in (
        Spec(
            "lingbot1",
            "LingBot-Map 1.0",
            "Legacy streaming with PyTorch SDPA and CPU output storage.",
            "Robbyant/lingbot-map",
            "238d9d73725a60b38de36b305494a8464f73dbb6",
            "robbyant/lingbot-map",
            "832df2c9083d335a0b0eb02859a35ae577ad37ed",
            (
                Artifact(
                    "lingbot-map.pt",
                    4632303465,
                    "ee665103348e07e6b826d529b8e61de8f413d5432a4f2e84970d6c8fd2e1cd72",
                ),
            ),
            "https://www.apache.org/licenses/LICENSE-2.0",
            "Apache terms and separate component notices apply.",
            "lingbot_map",
            "Apache-2.0",
            8,
            (160, 320, 512),
            dict(keyframe_interval=(3, 0, 1), camera_iterations=(1, 4, 4)),
        ),
        Spec(
            "lingbot2",
            "LingBot-Map 2.0",
            "Fast causal streaming. No GCR or global loop correction.",
            "Robbyant/lingbot-map-v2",
            "6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf",
            "robbyant/lingbot-map-v2-base-streaming",
            "b089a8a9a0899aadfcff2a632effd4abe78913aa",
            (
                Artifact(
                    "model.safetensors",
                    4627343400,
                    "9dcd47971f8915e731f19ff50cc42bbdbca97ffd50e3fa138d1e98f707732aeb",
                ),
                Artifact(
                    "config.json", 374, "e42d91271d05bf28e87f224713f2848af6d6b23ce70f94e06117c216b6e8f491"
                ),
                Artifact(
                    "SHA256SUMS", 167, "3084d5aef11765f222a82892aa27b8f039fd25e5dba5750fb86297db86baf6d2"
                ),
            ),
            "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
            "Noncommercial use only. Credit Robbyant when sharing licensed material. FAIR encoder terms restrict its use and results to noncommercial research. Follow the FAIR Acceptable Use Policy and DINOv3 terms.",
            "lingbot_map2",
            "CC BY-NC 4.0",
            8,
            (320, 1200, 1200),
            dict(
                keyframe_interval=(0, 0, 0), cache_frames=(96, 320, 512), compact_weights=(True, False, False)
            ),
        ),
        Spec(
            "omega",
            "VGGT-Omega",
            "Global single pass. All selected frames share GPU memory.",
            "facebookresearch/vggt-omega",
            "48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6",
            "facebook/VGGT-Omega",
            "1041e80fc0e911235d3426b0a3d9a81075111a53",
            (
                Artifact(
                    "vggt_omega_1b_512.pt",
                    4576706117,
                    "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934",
                ),
            ),
            "https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt",
            RESEARCH,
            "vggt_omega",
            FAIR,
            2,
            (32, 64, 88),
            dict(
                resolution=(384, 512, 512),
                resize_mode=("max_size", "max_size", "balanced"),
                autocast=(True, True, True),
            ),
            gated=True,
        ),
        Spec(
            "loopmap",
            "LoopMap",
            "LoopMap refines its own predictions using a built-in VGGT-Omega network. Only the LoopMap checkpoint is required.",
            "facebookresearch/loopmap",
            "e0c9bdab1cff5ddd8823a269ac3f5178cf75a3ae",
            "facebook/loopmap",
            "62fda9617533dc0da792a8ac0062b5fb86dfd051",
            (
                Artifact(
                    "model.safetensors",
                    4584798212,
                    "7ac34169981e2846142595f1a4080a22134b68b6a9e8f41e391d103ed3621e57",
                ),
            ),
            "https://huggingface.co/facebook/loopmap/blob/main/LICENSE",
            RESEARCH,
            "loopmap",
            FAIR,
            2,
            (48, 120, 240),
            dict(
                resolution=(384, 512, 512),
                steps=(2, 8, 16),
                adaptive_stop=(False, True, True),
                cutoff=(0.2, 0.2, 0.1),
                accelerate=("auto", "auto", "auto"),
                efficient=(True, True, True),
                offload=(True, True, True),
                chunk_tokens=(32768, 32768, 32768),
            ),
            gated=True,
            confidence=False,
            method="Iterative",
        ),
    )
}


def estimate_gib(s, count):
    """Planning estimates only. Meta slopes approximate published 624x416 peaks."""
    n = count * (s.get("resolution", 512) / 512) ** 2
    if s.get("fastforks"):
        # No host offload with kernels. Keep conservative native planning
        # numbers until we have validated long sequences.
        return 6 + n * (0.084 if s["backend"] == "loopmap" else 0.075)
    if s["backend"] == "omega":
        return 6 + n * (0.075 if s["autocast"] else 0.15)
    if s["backend"] == "loopmap":
        if s["efficient"] and s["offload"]:
            return 7.5 + 0.013 * n
        return 6 + n * (0.06 if s["efficient"] else 0.084)
    if s["backend"] == "lingbot1":
        return 7 + min(count, 72) * 0.055
    return (9 if s["compact_weights"] else 11) + min(count, 72) * 0.045


def validate(s):
    if s.get("fastforks") and s["backend"] not in ("omega", "loopmap"):
        raise ValueError("Fastforks requires VGGT-Omega or LoopMap.")
    if s["backend"] == "loopmap" and s.get("accelerate", "auto") not in LOOPMAP_ACCELERATION:
        raise ValueError("Unknown LoopMap acceleration preset.")
    spec = MODELS[s["backend"]]
    if not s.get("input_is_images") and not 0.1 <= s.get("fps", 3.0) <= 60:
        raise ValueError("Choose a custom frame rate between 0.1 and 60 FPS.")
    if s.get("panorama"):
        from ..panorama import validate_panorama, view_count

        validate_panorama(s)
        regular = 0
        if "panorama_clips" in s:
            clips, source = s["panorama_clips"], s.get("input_path")
            if (not isinstance(source, list) or not isinstance(clips, list)
                    or not 0 < len(clips) < len(source)
                    or any(type(i) is not int or not 1 <= i <= len(source) for i in clips)
                    or len(set(clips)) != len(clips)):
                raise ValueError("Add at least one regular video and one stitched 360 video.")
            if s["max_frames"] < len(source):
                raise ValueError("Allow at least one frame per clip.")
            regular = len(source) - len(clips)
        if (s["max_frames"] - regular) * view_count(s) + regular < spec.minimum:
            raise ValueError(f"{spec.name} needs at least {spec.minimum} projected images.")
    elif s["max_frames"] < spec.minimum:
        raise ValueError(f"{spec.name} needs at least {spec.minimum} frames in this plugin.")
    if s.get("resolution", 512) < 128 or s.get("resolution", 512) % 16:
        raise ValueError("Use an inference resolution of at least 128, divisible by 16.")
    if s.get("steps", 1) < 1 or s.get("cutoff", 0) < 0 or s.get("chunk_tokens", 8192) < 8192:
        raise ValueError("Use positive steps, a nonnegative cutoff and at least 8192 tokens per chunk.")
    if (
        s.get("camera_iterations", 4) < 1
        or s.get("keyframe_interval", 0) < 0
        or s.get("cache_frames", 320) < 9
    ):
        raise ValueError("Check camera iterations, keyframe interval and cache budget (minimum 9).")
    if s.get("checkpoint") and not Path(s["checkpoint"]).expanduser().is_file():
        raise ValueError("Local checkpoint not found. Select an official file or clear the path.")
    if (
        spec.key == "lingbot2"
        and s.get("checkpoint")
        and not Path(s.get("config", "")).expanduser().is_file()
    ):
        raise ValueError("Select the official matching LingBot 2 config JSON.")
    if s.get("point_budget", 1) < 1 or s.get("stride", 1) < 1 or s.get("voxel", 0) < 0:
        raise ValueError("Use positive point budget and pixel stride, and nonnegative voxel size.")
    if not 0 <= s.get("support", 0) <= 4 or not 0 < s.get("tolerance", 0.05) < 1:
        raise ValueError("Use 0 to 4 supporting views and depth tolerance between 0 and 1.")
    if s.get("conf_threshold", 0) < 0:
        raise ValueError("Confidence must be nonnegative.")
