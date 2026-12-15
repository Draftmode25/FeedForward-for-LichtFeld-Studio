"""Build an allowlisted local plugin ZIP. Never walk the environment or datasets."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = """
__init__.py colmap.py extraction.py installer.py native_runtime.py pipeline.py
model_access.py refinement.py runtime.py worker.py pyproject.toml LICENSE LICENSES/CC-BY-NC-4.0.txt
THIRD_PARTY_NOTICES.md README.md SETUP.md CHANGELOG.md docs/DEVELOPMENT.md
docs/assets/open-plugin-marketplace.png docs/assets/install-from-github.png
panels/__init__.py panels/main_panel.py backends/__init__.py backends/geometry.py
backends/lingbot1.py backends/lingbot2.py backends/omega.py backends/loopmap.py
tools/compare.py
""".split()


def build():
    folder = ROOT / "dist"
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
