from __future__ import annotations

from pathlib import Path

from ebsd_agent.config import load_config
from ebsd_agent.validation import validate_packaged_project


PROJECT = Path(__file__).resolve().parents[1]


def test_package_has_no_parent_project_imports() -> None:
    offenders = []
    for path in (PROJECT / "src" / "ebsd_agent").rglob("*.py"):
        if "sem_control_platform" in path.read_text(encoding="utf-8"):
            offenders.append(path)
    assert offenders == []


def test_example_config_and_packaged_profiles_validate() -> None:
    config = load_config(PROJECT / "config.example.json")
    assert config.phases == ("Ni",)
    assert config.safety.collision_threshold_px == 3.0
    result = validate_packaged_project()
    assert result["status"] == "success"
    assert result["profile_count"] == 10
    assert result["live_gui_events_dispatched"] is False
