"""Build a COVAS plugin ZIP with dependencies for the current OS."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

SOURCE = Path(__file__).resolve().parent
PLUGIN_FILES = ("__init__.py", "cn_plugin_gigaam_stt.py", "gigaam_streaming.py",
                "manifest.json", "model_files.py", "requirements.txt", "LICENSE", "README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-deps", action="store_true", help="For COVAS builds with all runtime dependencies.")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) and not args.no_deps:
        parser.error("Use Python 3.12 to match the COVAS runtime.")
    dist = SOURCE / "dist"
    dist.mkdir(exist_ok=True)
    dst = dist / f"cn-plugin-gigaam-stt-{platform.system().lower()}-{platform.machine().lower()}.zip"
    with tempfile.TemporaryDirectory() as tmp:
        deps = Path(tmp) / "deps"
        if not args.no_deps:
            env = {**os.environ, "PIP_NO_COMPILE": "1"}
            subprocess.run([sys.executable, "-m", "pip", "install", "--target", str(deps),
                            "--only-binary=:all:", "-r", str(SOURCE / "requirements.txt")],
                           env=env, check=True)
        with ZipFile(dst, "w", compression=ZIP_DEFLATED) as archive:
            for name in PLUGIN_FILES:
                archive.write(SOURCE / name, name)
            if deps.is_dir():
                for path in sorted(deps.rglob("*")):
                    if path.is_file() and "__pycache__" not in path.parts:
                        archive.write(path, path.relative_to(deps.parent))
    print(dst)


if __name__ == "__main__":
    main()
