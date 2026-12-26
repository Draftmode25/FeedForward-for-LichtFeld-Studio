# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Model terms shared by Setup, workers and COLMAP manifests. No network I/O."""

import hashlib
import json
from pathlib import Path

VERSION = "1.3.1.1"
ROOT = Path(__file__).resolve().parent
FAIR = "FAIR-Noncommercial-Research-License-v1.txt"
DINO = "DINOv3-License.txt"
DOCUMENTS = {
    "lingbot1": ("Apache-2.0.txt",),
    "lingbot2": ("CC-BY-NC-4.0.txt", FAIR, DINO, "Apache-2.0.txt"),
    "omega": (FAIR, DINO),
    "loopmap": (FAIR, DINO),
}
ATTRIBUTION = {
    "lingbot1": "LingBot-Map by Robbyant. Retain applicable copyrights, license and NOTICE when redistributing code, and mark modifications. Apache-2.0 sets no general output-use restriction.",
    "lingbot2": "Copyright 2026 The Robbyant Team Authors. Attribute shared licensed material, link CC BY-NC 4.0, preserve notices and indicate changes. Acknowledge Meta VGGT-Omega and DINOv3 in relevant research publications. CC does not automatically license every output. Treat downstream reconstructions as research-only pending clarification.",
    "omega": "VGGT-Omega by Meta Platforms, Inc. and affiliates. Acknowledge the research materials and DINOv3 in relevant research publications.",
    "loopmap": "LoopMap by Meta Platforms, Inc. and affiliates, using VGGT-Omega and a DINOv3 encoder. Acknowledge LoopMap and applicable VGGT-Omega and DINOv3 materials in relevant research publications.",
}
SCOPE = ("GPL-3.0-or-later covers original FeedForward code only. No automatic license "
         "or ownership claim over inputs or datasets. Keep this notice with downstream exports.")
WARNING = ("Experimental. Geometry, scale and poses may be wrong. Expect artifacts, possible failures "
           "and data loss. Keep backups. Independently validate before precision or safety-critical use. "
           "Model prohibitions still apply.")


def restricted(spec):
    return spec.gated or spec.key == "lingbot2"


def source_license(spec):
    filename = "LICENSE" if spec.gated else "LICENSE.txt"
    return f"https://github.com/{spec.repo}/blob/{spec.revision}/{filename}"


def terms(spec):
    return dict(
        backend=spec.key, model=spec.name, code_revision=spec.revision,
        checkpoint_revision=spec.weights_revision, license=spec.license,
        license_url=source_license(spec), model_card=f"{spec.card}/tree/{spec.weights_revision}",
        model_terms_url=spec.license_url, restrictions=spec.restriction,
        terms_reference="https://github.com/Draftmode25/FeedForward-for-LichtFeld-Studio/blob/main/THIRD_PARTY_NOTICES.md",
        attribution=ATTRIBUTION[spec.key], component_terms=list(DOCUMENTS[spec.key]),
    )


def receipt(spec):
    # Hash the applicable legal texts too. No lookup of dynamic terms when offline.
    docs = [hashlib.sha256((ROOT / "LICENSES" / n).read_bytes()).hexdigest()
            for n in DOCUMENTS[spec.key]]
    key = hashlib.sha256(json.dumps([terms(spec), docs], sort_keys=True).encode()).hexdigest()
    return Path.home() / ".lichtfeld/feedforward/acknowledgments" / (spec.key + "-" + key)


def record_review(spec, reviewed):
    """Persist only a positive, explicit decision for exactly the terms just shown."""
    path = receipt(spec)
    if reviewed != path.name:
        raise ValueError("Review the current model terms before confirming.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def acknowledged(spec):
    return not restricted(spec) or receipt(spec).is_file()


def require_ack(spec):
    if not acknowledged(spec):
        raise PermissionError(f"Review and acknowledge {spec.name} restrictions in Setup first.")


def usage(spec, checkpoint=None):
    data = terms(spec)
    if restricted(spec):
        data["fair_policy"] = (source_license(spec) if spec.gated else
                               f"https://github.com/{spec.repo}/blob/{spec.revision}/LICENSES/{FAIR}")
        data["redistribution"] = ("Distribute covered FAIR materials and derivatives only under "
                                  "the agreement and provide a copy. Review rights before sharing results.")
    data.update(feedforward_version=VERSION, scope=SCOPE, warning=WARNING)
    if checkpoint:
        data["checkpoint_source"] = "local"
        if spec.key == "lingbot2" and Path(checkpoint).suffix != ".safetensors":
            # validate_local checks the pinned config and upstream verifies its embedded SHA-256.
            data["checkpoint_source"] = "local PyTorch export verified against pinned config"
    else:
        data["checkpoint_source"] = "official Hub or verified cache"
    return data


def notice(data):
    lines = ["FeedForward model usage", ""]
    for key, value in data.items():
        if isinstance(value, list):
            value = ", ".join(value)
        label = key.replace("_", " ").capitalize()
        label = label.replace("Feedforward", "FeedForward").replace(" url", " URL").replace("Fair ", "FAIR ")
        lines.append(f"{label}: {value}")
    return "\n".join(lines) + "\n"
