"""Print the torch and torchvision pins uv.lock gives this platform, without +cuXXX"""

import sys
import tomllib
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "uv.lock"


def main():
    """Print requirements like torch==2.10.0, one per line"""
    # Windows locks the cu121 builds, other platforms the PyPI ones
    windows = sys.platform == "win32"
    with open(LOCK, "rb") as f:
        lock = tomllib.load(f)
    pins = {}
    for pkg in lock["package"]:
        if pkg["name"] in ("torch", "torchvision"):
            cuda = "download.pytorch.org" in pkg["source"].get("registry", "")
            if cuda == windows:
                pins[pkg["name"]] = pkg["version"].split("+")[0]
    if set(pins) != {"torch", "torchvision"}:
        sys.exit(f"torch/torchvision not found in {LOCK}: {pins}")
    for name, version in sorted(pins.items()):
        print(f"{name}=={version}")


if __name__ == "__main__":
    main()
