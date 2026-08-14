from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .observations import (
    load_file_export_profile,
    load_map_acquisition_profile,
    load_xtalview_processing_profile,
    load_xtalview_stage_profile,
)
from .profiles import PROFILE_ROOT, profile_path


REQUIRED_PROFILES = (
    "EBSD_interface_DetectorSetup_components.json",
    "EBSD_interface_DetectorSetup_Full_components.json",
    "EBSD_interface_LivePointsInspection_components.json",
    "EBSD_interface_LivePointsInspection_Add_Phases_components.json",
    "EBSD_interface_MapAcquisition_components.json",
    "EBSD_interface_MapAcquisition_processing_components.json",
    "EBSD_interface_MapAcquisition_File_components.json",
    "EBSD_interface_MapAcquisition_File_ANG_components.json",
    "EBSD_interface_MapAcquisition_File_HDF5_components.json",
    "EBSD_interface_MapAcquisition_File_Save_OK_components.json",
)


def validate_packaged_project() -> dict[str, Any]:
    """Validate imports, all profiles, semantic loaders, and common calibration size."""

    profile_rows = []
    sizes: set[tuple[int, int]] = set()
    for name in REQUIRED_PROFILES:
        path = profile_path(name)
        payload = json.loads(path.read_text(encoding="utf-8"))
        size = payload.get("image_size") or {}
        current = (int(size.get("width_px", 0)), int(size.get("height_px", 0)))
        if min(current) <= 0:
            raise ValueError(f"Profile {name} has no valid image_size")
        if not payload.get("components"):
            raise ValueError(f"Profile {name} contains no components")
        sizes.add(current)
        profile_rows.append(
            {
                "name": name,
                "size_px": current,
                "components": len(payload["components"]),
                "source_sha256": payload.get("source_sha256"),
            }
        )
    if len(sizes) != 1:
        raise ValueError(f"Packaged profiles do not share one calibration size: {sizes!r}")

    stage = load_xtalview_stage_profile(profile_path(REQUIRED_PROFILES[0]))
    processing = load_xtalview_processing_profile(profile_path(REQUIRED_PROFILES[5]))
    map_profile = load_map_acquisition_profile(profile_path(REQUIRED_PROFILES[4]))
    export = load_file_export_profile(
        profile_path(REQUIRED_PROFILES[6]),
        profile_path(REQUIRED_PROFILES[7]),
        profile_path(REQUIRED_PROFILES[8]),
        profile_path(REQUIRED_PROFILES[9]),
    )
    return {
        "status": "success",
        "project": "ebsd-agent",
        "profile_root": str(PROFILE_ROOT),
        "reference_size_px": next(iter(sizes)),
        "profile_count": len(profile_rows),
        "profiles": profile_rows,
        "semantic_loaders": {
            "stage_tabs": sorted(stage["tabs"]),
            "processing": bool(processing),
            "map_components": len(map_profile["components"]),
            "export_groups": sorted(export["groups"]),
        },
        "live_gui_events_dispatched": False,
    }


__all__ = ["REQUIRED_PROFILES", "validate_packaged_project"]
