from __future__ import annotations

from pathlib import Path


PROFILE_ROOT = Path(__file__).resolve().parent / "profiles"


def profile_path(file_name: str) -> Path:
    """Return one packaged, version-controlled xTALView component profile."""

    path = PROFILE_ROOT / file_name
    if not path.is_file():
        raise FileNotFoundError(f"Packaged xTALView profile is missing: {path}")
    return path


__all__ = ["PROFILE_ROOT", "profile_path"]
