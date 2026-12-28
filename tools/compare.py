# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare like-for-like runs. Refuse changed images or frame order."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def read_run(root):
    report = json.loads((root / "feedforward.json").read_text(encoding="utf8"))
    frames = report["frames"]
    if not frames or len(frames) != report["image_count"]:
        raise ValueError(f"Incomplete manifest in {root.name}")
    for i, row in enumerate(frames, 1):
        p = root / "images" / f"frame_{i:06d}.jpg"
        if report.get("settings", {}).get("panorama"):
            match = re.fullmatch(r"video_(\d{3,})_frame_\d{6,}(?:_view_(\d{2}))?\.jpg", row["image"])
            pano_clips = report["settings"].get("panorama_clips")
            if not match or bool(match[2]) != (pano_clips is None or int(match[1]) in pano_clips):
                raise ValueError("Invalid 360 image name")
            p = root / "images" / row["image"]
        if row["image"] != p.name or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Training frame changed: {p}")
    return report


def compare(roots):
    reference = None
    for root in roots:
        m = read_run(root)
        hashes = [row["sha256"] for row in m["frames"]]
        if reference is None:
            reference = hashes
        elif hashes != reference:
            raise ValueError("Different image selection or order. Reuse the first dataset's images folder.")
        ba, checks = m.get("refinement") or {}, m.get("consistency") or {}
        yield dict(
            dataset=root.name,
            backend=m["backend"],
            engine=m.get("diagnostics", {}).get("engine", "native"),
            images=len(hashes),
            seconds=m["duration_seconds"],
            inference_s=m["inference_seconds"],
            export_s=m.get("export_seconds"),
            peak_gib=m["peak_allocated_gib"],
            points=m["points"],
            mean_confidence=(m.get("confidence") or {}).get("mean"),
            agreement=checks.get("agreement"),
            tests=checks.get("tested"),
            unverified=checks.get("unverified"),
            tracks=ba.get("tracks"),
            reprojection_px=ba.get("after_px" if ba.get("applied") else "before_px"),
            possible_jumps=m["trajectory"]["possible_jumps"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    try:
        print(json.dumps(list(compare(parser.parse_args().datasets)), indent=2))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
