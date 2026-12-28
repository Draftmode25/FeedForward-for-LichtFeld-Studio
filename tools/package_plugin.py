# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build an allowlisted local plugin ZIP. Never walk the environment or datasets."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = """
__init__.py colmap.py extraction.py installer.py native_runtime.py panorama.py pipeline.py
mask_models.py masking.py backends/accelerator.py
compute.py licensing.py privacy.py model_access.py refinement.py runtime.py worker.py pyproject.toml LICENSE LICENSES/CC-BY-NC-4.0.txt
COPYRIGHT PRIVACY.md LICENSES/Apache-2.0.txt LICENSES/DINOv3-License.txt
LICENSES/FAIR-Noncommercial-Research-License-v1.txt
THIRD_PARTY_NOTICES.md README.md SETUP.md CHANGELOG.md docs/DEVELOPMENT.md
docs/assets/open-plugin-marketplace.png docs/assets/install-from-github.png
panels/__init__.py panels/main_panel.py panels/frame_plan.py backends/__init__.py backends/geometry.py
backends/lingbot1.py backends/lingbot2.py backends/omega.py backends/loopmap.py
tools/compare.py
""".split()


def build(folder=None):
    folder = folder or ROOT / "dist"
    folder.mkdir(exist_ok=True)
    output = folder / "FeedForward.zip"
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name in FILES:
            path = ROOT / name
            if path.resolve() != path.absolute():
                raise ValueError(f"Unexpected link: {name}")
            archive.write(path, "feedforward/" + name)
    return output


if __name__ == "__main__":
    print(build())
