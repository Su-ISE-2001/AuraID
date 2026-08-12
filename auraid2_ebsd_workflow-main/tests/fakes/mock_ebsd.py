from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from workflow_lib.state_reader import ObservationResult


@dataclass
class MockEbsdEnvironment:
    """State shared by MockGui and MockStateReader during workflow tests."""

    apreo_foreground: bool = True
    fresh_full_run: bool = True
    ebsd_mode_enabled: bool = False
    ebsd_mode_ready: bool = True
    target_region: str = "Flat Region"
    current_region: str | None = None
    detector_parameters_confirmed: bool = True
    playback_active: bool = True
    sample_move_complete: bool = False
    stage_z_fwd_mm: float = 14.0
    move_to_ebsd_dialog_visible: bool = False
    stage_position: str = "navigation"
    tilt_correction_enabled: bool = False
    tilt_correction_ready: bool = True
    xtalview_foreground: bool = True
    detector_state: str = "ready"
    detector_position: str = "retracted"
    safe_insertion_path_clear: bool = True
    full_insertion_path_clear: bool = True
    detector_image_revision: int = 0
    active_phases: list[str] = field(default_factory=list)
    selected_phase_candidates: list[str] = field(default_factory=list)
    index_quality: dict[str, float] = field(
        default_factory=lambda: {
            "center": 20.0,
            "upper_left": 30.0,
            "upper_right": 30.0,
            "lower_left": 30.0,
            "lower_right": 31.0,
        }
    )
    total_acquisition_time_s: float = 0.001
    map_status: str = "not_started"
    map_step_size_nm: float | None = None


class MockStateReader:
    """Read semantic EBSD state without relying on GUI return values."""

    def __init__(
        self,
        environment: MockEbsdEnvironment,
        scripted_values: dict[str, Iterable[Any]] | None = None,
    ) -> None:
        self.environment = environment
        self.scripted_values = defaultdict(deque)
        for name, values in (scripted_values or {}).items():
            self.scripted_values[name].extend(values)

    def _observe(self, name: str, value: Any) -> ObservationResult[Any]:
        queue = self.scripted_values[name]
        observed = queue.popleft() if queue else value
        return ObservationResult(
            value=observed,
            source="mock",
            evidence_path=f"mock://ebsd/{name}",
        )

    def confirm_apreo_foreground(self, configured: bool) -> ObservationResult[bool]:
        return self._observe("apreo_foreground", self.environment.apreo_foreground)

    def confirm_fresh_full_run(self) -> ObservationResult[bool]:
        return self._observe("fresh_full_run", self.environment.fresh_full_run)

    def read_ebsd_mode_enabled(self) -> ObservationResult[bool]:
        return self._observe("ebsd_mode_enabled", self.environment.ebsd_mode_enabled)

    def confirm_ebsd_mode_ready(self) -> ObservationResult[bool]:
        ready = self.environment.ebsd_mode_enabled and self.environment.ebsd_mode_ready
        return self._observe("ebsd_mode_ready", ready)

    def confirm_region_move_complete(self, region: str) -> ObservationResult[bool]:
        return self._observe("region_move_complete", self.environment.current_region == region)

    def confirm_detector_parameters(
        self,
        magnification_x: int,
        voltage_kv: float,
        current_na: float,
    ) -> ObservationResult[bool]:
        return self._observe(
            "detector_parameters",
            self.environment.detector_parameters_confirmed,
        )

    def confirm_view_playback(self, configured: bool) -> ObservationResult[bool]:
        return self._observe("view_playback", self.environment.playback_active)

    def confirm_sample_move_complete(self) -> ObservationResult[bool]:
        return self._observe(
            "sample_move_complete",
            self.environment.sample_move_complete,
        )

    def read_stage_z_fwd_mm(self, configured: float | None) -> ObservationResult[float]:
        return self._observe("stage_z_fwd_mm", self.environment.stage_z_fwd_mm)

    def confirm_move_to_ebsd_dialog(self) -> ObservationResult[bool]:
        return self._observe(
            "move_to_ebsd_dialog",
            self.environment.move_to_ebsd_dialog_visible,
        )

    def confirm_ebsd_position_complete(self) -> ObservationResult[bool]:
        return self._observe(
            "ebsd_position_complete",
            self.environment.stage_position == "ebsd",
        )

    def read_tilt_correction_enabled(self) -> ObservationResult[bool]:
        return self._observe(
            "tilt_correction_enabled",
            self.environment.tilt_correction_enabled,
        )

    def confirm_tilt_correction_ready(self) -> ObservationResult[bool]:
        ready = (
            self.environment.tilt_correction_enabled
            and self.environment.tilt_correction_ready
        )
        return self._observe("tilt_correction_ready", ready)

    def confirm_xtalview_foreground(self) -> ObservationResult[bool]:
        return self._observe(
            "xtalview_foreground",
            self.environment.xtalview_foreground,
        )

    def confirm_detector_idle_ready(self) -> ObservationResult[bool]:
        ready = (
            self.environment.detector_state == "ready"
            and self.environment.detector_position == "retracted"
        )
        return self._observe("detector_idle_ready", ready)

    def confirm_detector_path_clear(self, position: str) -> ObservationResult[bool]:
        clear = (
            self.environment.safe_insertion_path_clear
            if position == "safe"
            else self.environment.full_insertion_path_clear
        )
        return self._observe(f"{position}_insertion_path_clear", clear)

    def report_detector_move_result(self, position: str) -> ObservationResult[str]:
        completed = (
            self.environment.detector_state == "ready"
            and self.environment.detector_position == position
        )
        result = "complete_clear" if completed else "abort"
        return self._observe(f"{position}_insertion_result", result)

    def confirm_inserted_pattern_acquired(self) -> ObservationResult[bool]:
        return self._observe(
            "inserted_pattern_acquired",
            self.environment.detector_image_revision > 0,
        )

    def confirm_phase_candidates_selected(
        self,
        required: tuple[str, ...],
    ) -> ObservationResult[bool]:
        result = self._observe("phase_candidates_selected", True)
        if result.value:
            self.environment.selected_phase_candidates = list(required)
        return result

    def confirm_active_phases(self, required: tuple[str, ...]) -> ObservationResult[bool]:
        actual = {phase.casefold() for phase in self.environment.active_phases}
        confirmed = all(phase.casefold() in actual for phase in required)
        return self._observe("active_phases", confirmed)

    def confirm_hdf5_export_location(self, directory: str) -> ObservationResult[bool]:
        return self._observe("hdf5_export_location", True)

    def read_index_quality(self, point_name: str) -> ObservationResult[float]:
        return self._observe(
            f"index_quality_{point_name}",
            self.environment.index_quality[point_name],
        )

    def read_total_acquisition_time_s(
        self,
        configured: float | None,
    ) -> ObservationResult[float]:
        return self._observe(
            "total_acquisition_time_s",
            self.environment.total_acquisition_time_s,
        )

    def confirm_map_complete(self) -> ObservationResult[bool]:
        return self._observe(
            "map_complete",
            self.environment.map_status == "completed",
        )


class MockGui:
    """Recording GUI whose named actions also mutate MockEbsdEnvironment."""

    def __init__(
        self,
        image_path: Path,
        timeline,
        environment: MockEbsdEnvironment | None = None,
        ignored_mutations: Iterable[str] = (),
    ) -> None:
        self.image_path = str(image_path)
        self.timeline = timeline
        self.environment = environment or MockEbsdEnvironment()
        self.ignored_mutations = set(ignored_mutations)
        self.pending_export: Path | None = None
        self.last_ang_export: Path | None = None

    def health(self):
        self.timeline.append(("health", None, None))
        return {
            "status": "ok",
            "dry_run": True,
            "screen": {"width": 1920, "height": 1200},
        }

    def screenshot(self, target="screen", crops=None):
        self.timeline.append(("screenshot", tuple((crops or {}).keys()), None))
        return SimpleNamespace(
            width=1920,
            height=1200,
            screenshot_path=self.image_path,
            crops={name: self.image_path for name in (crops or {})},
            crop=lambda name: self.image_path,
        )

    def click(self, x, y, button="left", name=None):
        self.timeline.append(
            ("click", name, {"button": button, "x": float(x), "y": float(y)})
        )
        self._mutate(name)
        return {"status": "ok"}

    def move(self, x, y, name=None):
        self.timeline.append(("move", name, {"x": float(x), "y": float(y)}))
        return {"status": "ok"}

    def double_click_region(self, region, x, y, name=None, **kwargs):
        self.timeline.append(("double_click_region", name, (region, x, y)))
        self._mutate(name)
        return {"status": "ok"}

    def scroll_rect(self, control, clicks, sample="random", name=None):
        self.timeline.append(("scroll_rect", name, (control, clicks, sample)))
        return {"status": "ok"}

    def wait(self, seconds, name="wait"):
        self.timeline.append(("wait", name, seconds))
        return {"status": "ok"}

    def action(self, action, name=None):
        self.timeline.append(("action", name, action))
        self._mutate(name, action)
        if action.get("type") == "type_text":
            text = str(action.get("text", ""))
            if text.lower().endswith((".ang", ".h5", ".hdf5")):
                self.pending_export = Path(text)
        return {"status": "ok"}

    def _mutate(self, name: str | None, action: dict | None = None) -> None:
        if not name or name in self.ignored_mutations:
            return
        environment = self.environment
        if name == "turn_on_ebsd_mode":
            environment.ebsd_mode_enabled = True
        elif name == "go_to_ebsd_region":
            environment.current_region = environment.target_region
        elif name == "move_to_sample_position":
            environment.sample_move_complete = True
        elif name == "open_move_to_ebsd":
            environment.move_to_ebsd_dialog_visible = True
        elif name == "confirm_move_to_ebsd":
            environment.move_to_ebsd_dialog_visible = False
            environment.stage_position = "ebsd"
        elif name == "enable_tilt_correction":
            environment.tilt_correction_enabled = True
        elif name == "move_to_safe_inserted_position":
            if environment.safe_insertion_path_clear:
                environment.detector_position = "safe"
        elif name == "move_to_full_inserted_position":
            if (
                environment.detector_position == "safe"
                and environment.full_insertion_path_clear
            ):
                environment.detector_position = "full"
        elif name == "acquire_inserted_detector_image":
            environment.detector_image_revision += 1
        elif name == "add_selected_phases":
            active = {phase.casefold() for phase in environment.active_phases}
            for phase in environment.selected_phase_candidates:
                if phase.casefold() not in active:
                    environment.active_phases.append(phase)
                    active.add(phase.casefold())
            environment.selected_phase_candidates = []
        elif name == "save_export_ang" and self.pending_export is not None:
            self.pending_export.parent.mkdir(parents=True, exist_ok=True)
            self.pending_export.write_bytes(b"mock-ebsd-ang-export")
            self.last_ang_export = self.pending_export
            self.pending_export = None
        elif name == "confirm_export_hdf5" and self.last_ang_export is not None:
            auto_path = self.last_ang_export.with_name(
                f"{self.last_ang_export.stem}_xtalview_auto.hdf5"
            )
            auto_path.write_bytes(b"mock-ebsd-hdf5-export")
        elif name == "set_map_step_size_nm:type" and action is not None:
            environment.map_step_size_nm = float(action["text"])
        elif name == "start_map_acquisition":
            environment.map_status = "completed"
