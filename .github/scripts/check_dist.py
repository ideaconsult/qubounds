"""Check the package identity in the archives that will be tested and uploaded."""

from email import message_from_bytes
import os
from pathlib import Path
import re
import sys
import tarfile
import tomllib
import zipfile


def check_dist(directory: Path, tag: str) -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    name, version = project["name"], project["version"]
    if name != "qubounds":
        raise ValueError(f"Unexpected project name: {name}")
    stable_tag = r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}"
    if tag and (tag != f"v{version}" or not re.fullmatch(stable_tag, tag)):
        raise ValueError(f"Expected a stable release tag matching version {version}, got {tag!r}")

    stem = f"{name}-{version}"
    wheel = directory / f"{stem}-py3-none-any.whl"
    sdist = directory / f"{stem}.tar.gz"
    if set(directory.glob("*.whl")) != {wheel} or set(directory.glob("*.tar.gz")) != {sdist}:
        raise ValueError(f"Expected exactly {wheel.name} and {sdist.name}")
    with zipfile.ZipFile(wheel) as archive:
        wheel_metadata = archive.read(f"{stem}.dist-info/METADATA")
    with tarfile.open(sdist) as archive:
        sdist_metadata = archive.extractfile(f"{stem}/PKG-INFO").read()
    for path, data in ((wheel, wheel_metadata), (sdist, sdist_metadata)):
        metadata = message_from_bytes(data)
        if (metadata["Name"], metadata["Version"]) != (name, version):
            raise ValueError(f"Incorrect package name or version inside {path.name}")
        print(f"Verified {path.name}")


if __name__ == "__main__":
    check_dist(Path(sys.argv[1]), os.environ.get("RELEASE_TAG", ""))
