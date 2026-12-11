"""The wheel holds the structdyn package only: the package discovery of pyproject.toml must not pick up the
repository's other folders (``examples`` was installed as a top-level package until 10 December 2026)."""

import tomllib
from pathlib import Path

from setuptools import find_packages

ROOT = Path(__file__).resolve().parents[1]


def test_package_discovery_finds_only_structdyn() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    find = config["tool"]["setuptools"]["packages"]["find"]
    packages = find_packages(where=str(ROOT), include=find.get("include", ("*",)), exclude=find.get("exclude", ()))
    assert "structdyn" in packages
    assert [p for p in packages if p.split(".")[0] != "structdyn"] == []
