from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Generic, Literal, Protocol, TypeVar

from workflow_lib.operator_input import (
    prompt_detector_move_result,
    prompt_duration_seconds,
    prompt_float,
    prompt_yes_no,
)


T = TypeVar("T")


@dataclass(frozen=True)
class ObservationResult(Generic[T]):
    """A typed observation together with its provenance and evidence."""

    value: T
    source: Literal["operator", "workspace", "mock", "ocr", "vision"]
    confidence: float = 1.0
    evidence_path: str | None = None


class EbsdStateReader(Protocol):
    """Semantic EBSD state observations used by the deterministic workflow."""

    def confirm_apreo_foreground(self, configured: bool) -> ObservationResult[bool]: ...

    def confirm_fresh_full_run(self) -> ObservationResult[bool]: ...

    def read_ebsd_mode_enabled(self) -> ObservationResult[bool]: ...

    def confirm_ebsd_mode_ready(self) -> ObservationResult[bool]: ...

    def confirm_region_move_complete(self, region: str) -> ObservationResult[bool]: ...

    def confirm_detector_parameters(
        self,
        magnification_x: int,
        voltage_kv: float,
        current_na: float,
    ) -> ObservationResult[bool]: ...

    def confirm_view_playback(self, configured: bool) -> ObservationResult[bool]: ...

    def confirm_sample_move_complete(self) -> ObservationResult[bool]: ...

    def read_stage_z_fwd_mm(self, configured: float | None) -> ObservationResult[float]: ...

    def confirm_move_to_ebsd_dialog(self) -> ObservationResult[bool]: ...

    def confirm_ebsd_position_complete(self) -> ObservationResult[bool]: ...

    def read_tilt_correction_enabled(self) -> ObservationResult[bool]: ...

    def confirm_tilt_correction_ready(self) -> ObservationResult[bool]: ...

    def confirm_xtalview_foreground(self) -> ObservationResult[bool]: ...

    def confirm_detector_idle_ready(self) -> ObservationResult[bool]: ...

    def confirm_detector_path_clear(self, position: str) -> ObservationResult[bool]: ...

    def report_detector_move_result(self, position: str) -> ObservationResult[str]: ...

    def confirm_inserted_pattern_acquired(self) -> ObservationResult[bool]: ...

    def confirm_phase_candidates_selected(
        self,
        required: tuple[str, ...],
    ) -> ObservationResult[bool]: ...

    def confirm_active_phases(self, required: tuple[str, ...]) -> ObservationResult[bool]: ...

    def confirm_hdf5_export_location(self, directory: str) -> ObservationResult[bool]: ...

    def read_index_quality(self, point_name: str) -> ObservationResult[float]: ...

    def read_total_acquisition_time_s(
        self,
        configured: float | None,
    ) -> ObservationResult[float]: ...

    def confirm_map_complete(self) -> ObservationResult[bool]: ...


OperatorPrompt = Callable[..., Any]


class OperatorStateReader:
    """Current production behavior: obtain observations from the operator."""

    def __init__(self, ctx, settings, prompt_gateway: OperatorPrompt) -> None:
        self.ctx = ctx
        self.settings = settings
        self.prompt_gateway = prompt_gateway

    def _operator(
        self,
        *,
        name: str,
        fn,
        target_app: str,
        prompt: str,
    ) -> ObservationResult[Any]:
        value = self.prompt_gateway(
            self.ctx,
            self.settings,
            name=name,
            fn=fn,
            target_app=target_app,
            prompt=prompt,
        )
        return ObservationResult(value=value, source="operator")

    @staticmethod
    def _workspace(value: T) -> ObservationResult[T]:
        return ObservationResult(value=value, source="workspace")

    def confirm_apreo_foreground(self, configured: bool) -> ObservationResult[bool]:
        if not self.settings.operator_input_enabled:
            return self._workspace(configured)
        return self._operator(
            name="operator_confirm_apreo_foreground",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请将 Apreo 置于前台并确认界面与标注的 1920x1200 布局一致；"
                "然后直接切回本终端输入 yes（输入后会自动切回 Apreo）： "
            ),
        )

    def confirm_fresh_full_run(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_fresh_full_run",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请确认这是一次有意启动的全新完整采集，上一失败/中断流程没有待恢复的"
                "平台移动或 Map Acquisition，Apreo 与 xTALView 均处于空闲安全状态；"
                "最后将 Apreo 置于前台并直接切回本终端输入 yes： "
            ),
        )

    def read_ebsd_mode_enabled(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_ebsd_mode_enabled",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请检查 Apreo：EBSD mode 当前是否已经开启？最后将 Apreo 置于"
                "前台并直接切回本终端输入 yes 或 no： "
            ),
        )

    def confirm_ebsd_mode_ready(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_ebsd_mode_ready",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请确认 Apreo 的 EBSD mode 现在已开启且详细参数面板已显示；"
                "然后直接切回本终端输入 yes： "
            ),
        )

    def confirm_region_move_complete(self, region: str) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_region_move_complete",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                f"请确认 Go To 已完成且 Apreo 当前 Region 为 {region}，平台不再移动；"
                "然后直接切回本终端输入 yes： "
            ),
        )

    def confirm_detector_parameters(
        self,
        magnification_x: int,
        voltage_kv: float,
        current_na: float,
    ) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_detector_parameters",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请确认 Apreo 探测器参数栏已显示 "
                f"{magnification_x}x、{voltage_kv:.2f} kV、{current_na:g} nA；"
                "然后直接切回本终端输入 yes： "
            ),
        )

    def confirm_view_playback(self, configured: bool) -> ObservationResult[bool]:
        if not self.settings.operator_input_enabled:
            return self._workspace(configured)
        return self._operator(
            name="operator_confirm_view_playback",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请在 Apreo 中确认移动视图及探测器视图均为播放状态；"
                "然后直接切回本终端输入 yes（输入后会自动切回 Apreo）： "
            ),
        )

    def confirm_sample_move_complete(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_sample_move_complete",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请确认双击定位后的样品台移动已经完成、平台不再移动且样品位于"
                "目标位置；然后直接切回本终端输入 yes： "
            ),
        )

    def read_stage_z_fwd_mm(self, configured: float | None) -> ObservationResult[float]:
        if not self.settings.operator_input_enabled and configured is not None:
            return self._workspace(float(configured))
        return self._operator(
            name="operator_confirm_stage_z_mm",
            fn=prompt_float,
            target_app="Apreo",
            prompt=(
                "请读取 Apreo 中 Link Z to FWD 后显示的 Stage Z/FWD 数值；"
                "然后直接切回本终端输入毫米值（输入后会自动切回 Apreo）： "
            ),
        )

    def confirm_move_to_ebsd_dialog(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_move_to_ebsd_dialog",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请确认 Move to EBSD position 对话框已经显示，且确认移动是安全的；"
                "然后直接切回本终端输入 yes： "
            ),
        )

    def confirm_ebsd_position_complete(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_ebsd_position_complete",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请确认 Move to EBSD position 已完成、确认对话框已关闭且平台不再移动；"
                "然后直接切回本终端输入 yes： "
            ),
        )

    def read_tilt_correction_enabled(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_tilt_correction_enabled",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请检查 Apreo：Tilt Correction 当前是否已经勾选？最后将 Apreo "
                "置于前台并直接切回本终端输入 yes 或 no： "
            ),
        )

    def confirm_tilt_correction_ready(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_tilt_correction_ready",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请确认最终倍率正确且 Tilt Correction 现在已经勾选；"
                "然后直接切回本终端输入 yes： "
            ),
        )

    def confirm_xtalview_foreground(self) -> ObservationResult[bool]:
        if self.settings.xtalview_foreground_mode != "operator_assisted":
            return self._workspace(True)
        return self._operator(
            name="operator_confirm_xtalview_foreground",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                "请将 xTALView 置于前台并确认界面与标注布局一致；"
                "然后直接切回本终端输入 yes（输入后会自动切回 xTALView）： "
            ),
        )

    def confirm_detector_idle_ready(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_detector_idle_ready",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                "请确认 Detector Setup 已打开、State 为 Ready、探头没有移动且 CCD "
                "Camera 正视图可用；然后直接切回本终端输入 yes： "
            ),
        )

    def confirm_detector_path_clear(self, position: str) -> ObservationResult[bool]:
        display_name = "Safe Inserted" if position == "safe" else "Full Inserted"
        return self._operator(
            name=f"operator_confirm_{position}_insertion_path_clear",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                f"鼠标当前仅悬停在 Move to {display_name} Position，尚未点击。"
                "请观察 CCD Camera 正视图并确认探头路径与样品没有接触风险；"
                "然后直接切回本终端输入 yes 或 no： "
            ),
        )

    def report_detector_move_result(self, position: str) -> ObservationResult[str]:
        display_name = "Safe Inserted" if position == "safe" else "Full Inserted"
        return self._operator(
            name=f"operator_report_{position}_insertion_result",
            fn=prompt_detector_move_result,
            target_app="xTALView",
            prompt=(
                "移动期间必须留在 xTALView 持续观察；鼠标已预置在 Stop Movement，"
                "如有风险请直接在 xTALView 中点击，切勿等待终端。"
                f"移动结束后，请确认探头已到达 {display_name}、State 为 Ready 且没有接触。"
                "输入 complete 表示安全完成；若已在界面中人工停止则输入 stopped；"
                "其他已人工处置或状态不明时输入 abort： "
            ),
        )

    def confirm_inserted_pattern_acquired(self) -> ObservationResult[bool]:
        return self._operator(
            name="operator_confirm_inserted_pattern_acquired",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                "请确认 acquire new image 已完成，探测器视图已更新且探头仍无接触；"
                "然后直接切回本终端输入 yes： "
            ),
        )

    def confirm_phase_candidates_selected(
        self,
        required: tuple[str, ...],
    ) -> ObservationResult[bool]:
        if not self.settings.operator_input_enabled:
            return self._workspace(True)
        phase_names = "、".join(required)
        return self._operator(
            name="operator_confirm_phase_candidates_selected",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                "请在 Add Phases 对话框的 main_frame 中精确选择以下材质："
                f"{phase_names}。可选择一个或多个；若目标不在当前可见范围，"
                "请将鼠标置于 main_frame 内向下滚动。完成选择后不要点击 "
                "Add to Active Phases 或 Close，直接切回本终端输入 yes；"
                "如无法找到任一目标请输入 no： "
            ),
        )

    def confirm_active_phases(self, required: tuple[str, ...]) -> ObservationResult[bool]:
        if not self.settings.operator_input_enabled:
            return self._workspace(True)
        return self._operator(
            name="operator_confirm_active_phases",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                "请在 xTALView 中确认所有要求材质均已出现在 Active Phases；"
                "然后直接切回本终端输入 yes（输入后会自动切回 xTALView）： "
            ),
        )

    def confirm_hdf5_export_location(self, directory: str) -> ObservationResult[bool]:
        if not self.settings.operator_input_enabled:
            return self._workspace(True)
        return self._operator(
            name="operator_confirm_hdf5_export_location",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                "请检查 Export as HDF5 对话框中预填的 Save location：其父目录必须为 "
                f"{directory}，且目标文件不得已存在。不要自行点击 Confirm；"
                "确认无覆盖风险后直接切回本终端输入 yes，否则输入 no： "
            ),
        )

    def read_index_quality(self, point_name: str) -> ObservationResult[float]:
        return self._operator(
            name=f"operator_enter_index_quality_{point_name}",
            fn=prompt_float,
            target_app="xTALView",
            prompt=(
                f"请读取 {point_name} 采样点 Phases analysis results 中的 Index Quality；"
                "然后直接切回本终端输入原始数值： "
            ),
        )

    def read_total_acquisition_time_s(
        self,
        configured: float | None,
    ) -> ObservationResult[float]:
        if not self.settings.operator_input_enabled and configured is not None:
            return self._workspace(float(configured))
        return self._operator(
            name="operator_confirm_total_acquisition_time",
            fn=prompt_duration_seconds,
            target_app="xTALView",
            prompt=(
                "请读取 xTALView 的 Total Acquisition Time；然后直接切回本终端"
                "输入秒数、MM:SS 或 HH:MM:SS（输入后会自动切回 xTALView）： "
            ),
        )

    def confirm_map_complete(self) -> ObservationResult[bool]:
        if not self.settings.operator_input_enabled:
            return self._workspace(True)
        return self._operator(
            name="operator_confirm_map_complete",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                "请在 xTALView 中确认 Map Acquisition 已成功完成；"
                "然后直接切回本终端输入 yes（输入后会自动切回 xTALView）： "
            ),
        )


class OcrBackend(Protocol):
    def extract_text(self, image_path: str) -> str: ...


class OcrStateReader:
    """Optional OCR decorator for numeric observations, with fail-closed fallback."""

    _NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")

    def __init__(self, ctx, backend: OcrBackend, fallback: EbsdStateReader) -> None:
        self.ctx = ctx
        self.backend = backend
        self.fallback = fallback

    def __getattr__(self, name: str):
        return getattr(self.fallback, name)

    def _crop_text(self, region_name: str, crop_name: str) -> tuple[str, str]:
        observation = self.ctx.gui.screenshot(
            crops={crop_name: self.ctx.config.region(region_name)}
        )
        path = observation.crop(crop_name)
        return self.backend.extract_text(path), path

    def _float_from_text(self, text: str) -> float:
        match = self._NUMBER.search(text.replace(",", ""))
        if not match:
            raise ValueError(f"OCR output contains no number: {text!r}")
        return float(match.group(0))

    def read_stage_z_fwd_mm(self, configured: float | None) -> ObservationResult[float]:
        try:
            text, path = self._crop_text("apreo_stage_z_value", "ocr_stage_z")
            return ObservationResult(
                value=self._float_from_text(text),
                source="ocr",
                evidence_path=path,
            )
        except Exception:
            return self.fallback.read_stage_z_fwd_mm(configured)

    def read_index_quality(self, point_name: str) -> ObservationResult[float]:
        try:
            text, path = self._crop_text(
                "xtal_phase_analysis_results",
                f"ocr_iq_{point_name}",
            )
            labelled = re.search(
                r"Index\s*Quality\D*([-+]?\d+(?:\.\d+)?)",
                text,
                flags=re.IGNORECASE,
            )
            value = float(labelled.group(1)) if labelled else self._float_from_text(text)
            return ObservationResult(
                value=value,
                source="ocr",
                evidence_path=path,
            )
        except Exception:
            return self.fallback.read_index_quality(point_name)

    def read_total_acquisition_time_s(
        self,
        configured: float | None,
    ) -> ObservationResult[float]:
        try:
            text, path = self._crop_text(
                "xtal_total_acquisition_time",
                "ocr_total_acquisition_time",
            )
            token = text.strip().split()[-1]
            parts = token.split(":")
            if len(parts) == 3:
                value = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
            elif len(parts) == 2:
                value = float(parts[0]) * 60 + float(parts[1])
            else:
                value = self._float_from_text(text)
            return ObservationResult(value=value, source="ocr", evidence_path=path)
        except Exception:
            return self.fallback.read_total_acquisition_time_s(configured)
