from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

from auraid2_workflow_sdk import WorkflowFail, WorkflowResult
from workflow_lib.configuration import (
    EbsdRunSettings,
    LIVE_POINT_SAMPLES,
    REGION_COMBO_INDEX,
    validate_run_configuration,
)
from workflow_lib.gui_actions import (
    absolute_export_path,
    choose_combo_index,
    click_control,
    click_region_point,
    hotkey,
    move_to_control,
    press,
    replace_control_text,
    right_click_region_center,
    safe_export_name,
    type_text,
    wait_chunked,
)
from workflow_lib.image_processing import (
    calculate_laplacian_sharpness,
    rotate_quarter_turn,
)
from workflow_lib.operator_input import (
    prompt_detector_move_result,
    prompt_duration_seconds,
    prompt_float,
    prompt_yes_no,
)


class EbsdWorkflow:
    """Traceable Apreo + xTALView EBSD acquisition workflow."""

    SMOKE_REGIONS = (
        "detector_view_1",
        "detector_view_2",
        "ebsd_parameter_panel",
        "chamber_top_view",
        "chamber_front_view",
        "xtal_detector_pattern_view",
        "xtal_chamber_front_view",
        "xtal_detector_insertion_status",
        "xtal_phase_analysis_results",
        "xtal_map_view",
    )

    def describe(self, ctx):
        """Describe configured work and remaining blockers without GUI access."""

        settings = EbsdRunSettings.from_config(ctx.config)
        issues = validate_run_configuration(ctx.config, settings)
        controls = ctx.config.data.get("controls", {})
        summary = {
            "status": "ready" if not issues else "configuration_required",
            "workflow_defined": True,
            "stages": [
                "preflight",
                "region_and_beam",
                "sample_navigation",
                "fwd_and_ebsd_position",
                "exposure_focus_and_tilt",
                "xtal_detector_insertion_and_image",
                "phases",
                "five_point_index_quality_gate",
                "map_setup_and_acquisition",
                "export_ang_and_hdf5",
            ],
            "configured_controls": sum(
                value is not None for value in controls.values()
            ),
            "total_controls": len(controls),
            "configured_regions": list(ctx.config.data.get("regions", {})),
            "preflight_issues": issues,
            "run_dir": str(ctx.run_dir),
        }
        ctx.state.patch({"ebsd_workflow": summary})
        return WorkflowResult(status="success", data=summary)

    def smoke(self, ctx):
        """Read runtime health and capture configured views without GUI actions."""

        regions = ctx.config.data.get("regions", {})
        crops = {
            name: ctx.config.region(name)
            for name in self.SMOKE_REGIONS
            if regions.get(name) is not None
        }
        health = ctx.gui.health()
        observation = ctx.gui.screenshot(crops=crops)
        state = {
            "runtime_health": health,
            "screen_size": {
                "width": observation.width,
                "height": observation.height,
            },
            "screenshot": observation.screenshot_path,
            "crops": observation.crops,
        }
        ctx.state.patch({"ebsd_smoke": state})
        return WorkflowResult(
            status="success",
            data={"run_dir": str(ctx.run_dir), **state},
        )

    def preflight(self, ctx):
        """Run the same fail-closed checks used by the full workflow."""

        settings = self._preflight(ctx)
        return WorkflowResult(
            status="success",
            data={"settings": settings.state_snapshot(), "run_dir": str(ctx.run_dir)},
        )

    def run(self, ctx):
        settings = self._preflight(ctx)
        export_plan = self._prepare_export_plan(ctx, settings)
        with ctx.trace.span("ebsd_collection", {"sample": settings.sample_name}):
            self.enter_ebsd_region(ctx, settings)
            self.configure_detector_parameters(ctx, settings)
            self.locate_sample(ctx, settings)
            self.link_and_validate_fwd(ctx, settings)
            self.move_to_ebsd_position(ctx, settings)
            self.prepare_image_quality(ctx, settings)
            self.prepare_xtal_detector(ctx, settings)
            self.configure_phases(ctx, settings)
            live_points_quality = self.assess_live_points_quality(ctx, settings)
            total_acquisition_time_s = self.configure_map(ctx, settings)
            self.acquire_map(ctx, settings, total_acquisition_time_s)
            exports = self.export_results(ctx, settings, export_plan)

        result = {
            "sample_name": settings.sample_name,
            "region": settings.region,
            "material_phases": list(settings.material_phases),
            "live_points_quality": live_points_quality,
            "map_step_size_nm": settings.map_step_size_nm,
            "exports": exports,
            "run_dir": str(ctx.run_dir),
        }
        ctx.state.patch({"ebsd_result": result, "last_completed_stage": "complete"})
        ctx.checkpoint("99_complete")
        return WorkflowResult(status="success", data=result)

    def _preflight(self, ctx) -> EbsdRunSettings:
        settings = EbsdRunSettings.from_config(ctx.config)
        issues = validate_run_configuration(ctx.config, settings)
        if issues:
            ctx.state.patch({"preflight": {"status": "failed", "issues": issues}})
            raise WorkflowFail("ebsd_preflight_failed", {"issues": issues})

        health = ctx.gui.health()
        if not isinstance(health, dict) or health.get("status") != "ok":
            raise WorkflowFail("gui_runtime_unhealthy", {"health": health})
        foreground_confirmed = settings.apreo_foreground_confirmed
        if settings.operator_input_enabled:
            foreground_confirmed = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_apreo_foreground",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请将 Apreo 置于前台并确认界面与标注的 1920x1200 布局一致；"
                    "然后直接切回本终端输入 yes（输入后会自动切回 Apreo）： "
                ),
            )
        if not foreground_confirmed:
            raise WorkflowFail("apreo_foreground_not_confirmed", {})

        fresh_run_confirmed = self._operator_prompt_and_refocus(
            ctx,
            settings,
            name="operator_confirm_fresh_full_run",
            fn=prompt_yes_no,
            target_app="Apreo",
            prompt=(
                "请确认这是一次有意启动的全新完整采集，上一失败/中断流程没有待恢复的"
                "平台移动或 Map Acquisition，Apreo 与 xTALView 均处于空闲安全状态；"
                "最后将 Apreo 置于前台并直接切回本终端输入 yes： "
            ),
        )
        if not fresh_run_confirmed:
            raise WorkflowFail(
                "fresh_full_run_not_confirmed",
                {"resume_supported": False},
            )

        crops = {
            "detector_view_1": ctx.config.region("detector_view_1"),
            "chamber_top_view": ctx.config.region("chamber_top_view"),
            "chamber_front_view": ctx.config.region("chamber_front_view"),
        }
        observation = ctx.gui.screenshot(crops=crops)
        actual_size = [observation.width, observation.height]
        expected_size = [
            settings.expected_screen_width,
            settings.expected_screen_height,
        ]
        if actual_size != expected_size:
            details = {
                "expected_screen": expected_size,
                "actual_screen": actual_size,
                "screenshot": observation.screenshot_path,
            }
            ctx.state.patch({"preflight": {"status": "failed", **details}})
            raise WorkflowFail("unexpected_screen_layout", details)

        state = {
            "status": "completed",
            "runtime_health": health,
            "screen_size": actual_size,
            "layout_screenshot": observation.screenshot_path,
            "settings": settings.state_snapshot(),
            "limitations": [
                "application focus, playback, stage Z, phases, acquisition time, and "
                "completion are operator-confirmed inputs",
                "phase dialog and export controls require completed coordinates",
                "screen size validation does not prove that the expected application is foreground",
            ],
        }
        ctx.state.patch({"preflight": state, "last_completed_stage": "preflight"})
        ctx.checkpoint("00_preflight")
        return settings

    def enter_ebsd_region(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span("enter_ebsd_region", {"region": settings.region}):
            ebsd_mode_enabled = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_ebsd_mode_enabled",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请检查 Apreo：EBSD mode 当前是否已经开启？最后将 Apreo 置于"
                    "前台并直接切回本终端输入 yes 或 no： "
                ),
            )
            if not ebsd_mode_enabled:
                click_control(
                    ctx,
                    "apreo_ebsd_mode_toggle",
                    name="turn_on_ebsd_mode",
                )
                wait_chunked(
                    ctx,
                    settings.control_wait_s,
                    name="wait_ebsd_panel",
                )
            mode_ready = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_ebsd_mode_ready",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请确认 Apreo 的 EBSD mode 现在已开启且详细参数面板已显示；"
                    "然后直接切回本终端输入 yes： "
                ),
            )
            if not mode_ready:
                raise WorkflowFail("ebsd_mode_not_confirmed", {})

            choose_combo_index(
                ctx,
                "apreo_region_dropdown",
                REGION_COMBO_INDEX[settings.region],
                wait_s=settings.control_wait_s,
                name="select_ebsd_region",
            )
            click_control(ctx, "apreo_region_go_to", name="go_to_ebsd_region")
            wait_chunked(
                ctx,
                settings.stage_move_wait_s,
                name="wait_region_stage_move",
            )
            evidence = ctx.gui.screenshot(
                crops={
                    "ebsd_parameter_panel": ctx.config.region("ebsd_parameter_panel")
                }
            )
            move_complete = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_region_move_complete",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    f"请确认 Go To 已完成且 Apreo 当前 Region 为 {settings.region}，"
                    "平台不再移动；然后直接切回本终端输入 yes： "
                ),
            )
            if not move_complete:
                raise WorkflowFail(
                    "region_move_not_confirmed",
                    {"region": settings.region, "evidence": evidence.screenshot_path},
                )
            self._complete_stage(
                ctx,
                "10_region_ready",
                {
                    "region": settings.region,
                    "ebsd_mode_was_enabled": ebsd_mode_enabled,
                    "move_complete": True,
                    "evidence": evidence.screenshot_path,
                },
            )

    def configure_detector_parameters(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span("configure_detector_parameters"):
            replace_control_text(
                ctx,
                "apreo_detector_magnification_input",
                settings.setup_magnification_x,
                wait_s=settings.control_wait_s,
                name="set_setup_magnification",
            )
            replace_control_text(
                ctx,
                "apreo_detector_voltage_input",
                f"{settings.accelerating_voltage_kv:.2f}",
                wait_s=settings.control_wait_s,
                name="set_accelerating_voltage",
            )
            replace_control_text(
                ctx,
                "apreo_detector_current_input",
                f"{settings.beam_current_na:g}",
                wait_s=settings.control_wait_s,
                name="set_beam_current",
            )
            evidence = ctx.gui.screenshot(
                crops={"detector_view_1": ctx.config.region("detector_view_1")}
            )
            parameters_confirmed = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_detector_parameters",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请确认 Apreo 探测器参数栏已显示 "
                    f"{settings.setup_magnification_x}x、"
                    f"{settings.accelerating_voltage_kv:.2f} kV、"
                    f"{settings.beam_current_na:g} nA；然后直接切回本终端输入 yes： "
                ),
            )
            if not parameters_confirmed:
                raise WorkflowFail(
                    "detector_parameters_not_confirmed",
                    {"evidence": evidence.screenshot_path},
                )
            self._complete_stage(
                ctx,
                "20_beam_ready",
                {
                    "magnification_x": settings.setup_magnification_x,
                    "accelerating_voltage_kv": settings.accelerating_voltage_kv,
                    "beam_current_na": settings.beam_current_na,
                    "evidence": evidence.screenshot_path,
                },
            )

    def locate_sample(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span(
            "locate_sample",
            {
                "region": settings.navigation_region,
                "x": settings.navigation_x,
                "y": settings.navigation_y,
            },
        ):
            before = ctx.gui.screenshot(
                crops={
                    "detector_view_1": ctx.config.region("detector_view_1"),
                    "detector_view_2": ctx.config.region("detector_view_2"),
                    "chamber_top_view": ctx.config.region("chamber_top_view"),
                    "chamber_front_view": ctx.config.region("chamber_front_view"),
                }
            )
            rotated_top_path = None
            if settings.top_view_rotation_deg:
                rotated = ctx.call.python(
                    name="rotate_chamber_top_view",
                    fn=rotate_quarter_turn,
                    image_path=before.crop("chamber_top_view"),
                    angle_deg=settings.top_view_rotation_deg,
                )
                artifact = ctx.artifacts.save_image(
                    "navigation/chamber_top_view_aligned.png",
                    rotated,
                    meta={"rotation_deg": settings.top_view_rotation_deg},
                )
                rotated_top_path = str(ctx.artifacts.abs_path(artifact))

            playback_confirmed = settings.playback_confirmed
            if settings.operator_input_enabled:
                playback_confirmed = self._operator_prompt_and_refocus(
                    ctx,
                    settings,
                    name="operator_confirm_view_playback",
                    fn=prompt_yes_no,
                    target_app="Apreo",
                    prompt=(
                        "请在 Apreo 中确认移动视图及探测器视图均为播放状态；"
                        "然后直接切回本终端输入 yes（输入后会自动切回 Apreo）： "
                    ),
                )
            if not playback_confirmed:
                raise WorkflowFail(
                    "view_playback_not_confirmed",
                    {"evidence": before.screenshot_path},
                )

            ctx.gui.double_click_region(
                settings.navigation_region,
                float(settings.navigation_x),
                float(settings.navigation_y),
                name="move_to_sample_position",
            )
            wait_chunked(
                ctx,
                settings.stage_move_wait_s,
                name="wait_sample_stage_move",
            )
            after = ctx.gui.screenshot(
                crops={
                    "detector_view_1": ctx.config.region("detector_view_1"),
                    "chamber_front_view": ctx.config.region("chamber_front_view"),
                }
            )
            move_complete = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_sample_move_complete",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请确认双击定位后的样品台移动已经完成、平台不再移动且样品位于"
                    "目标位置；然后直接切回本终端输入 yes： "
                ),
            )
            if not move_complete:
                raise WorkflowFail(
                    "sample_move_not_confirmed",
                    {"evidence": after.screenshot_path},
                )
            self._complete_stage(
                ctx,
                "30_sample_located",
                {
                    "playback_confirmed": playback_confirmed,
                    "move_complete": True,
                    "move_view": settings.navigation_region,
                    "point_region_norm": [settings.navigation_x, settings.navigation_y],
                    "top_view_rotation_deg": settings.top_view_rotation_deg,
                    "rotated_top_view": rotated_top_path,
                    "before": before.screenshot_path,
                    "after": after.screenshot_path,
                },
            )

    def link_and_validate_fwd(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span("link_and_validate_fwd"):
            click_control(ctx, "apreo_link_z_to_fwd", name="link_z_to_fwd")
            wait_chunked(ctx, settings.control_wait_s, name="wait_link_z_to_fwd")
            evidence = ctx.gui.screenshot(
                crops={"stage_z": ctx.config.region("apreo_stage_z_value")}
            )
            stage_z = settings.confirmed_stage_z_mm
            confirmation_source = "workspace"
            if settings.operator_input_enabled or stage_z is None:
                stage_z = self._operator_prompt_and_refocus(
                    ctx,
                    settings,
                    name="operator_confirm_stage_z_mm",
                    fn=prompt_float,
                    target_app="Apreo",
                    prompt=(
                        "请读取 Apreo 中 Link Z to FWD 后显示的 Stage Z/FWD 数值；"
                        "然后直接切回本终端输入毫米值（输入后会自动切回 Apreo）： "
                    ),
                )
                confirmation_source = "operator_input"
            if (
                stage_z is None
                or not math.isfinite(stage_z)
                or not settings.stage_z_min_mm <= stage_z <= settings.stage_z_max_mm
            ):
                raise WorkflowFail(
                    "stage_z_out_of_range",
                    {
                        "stage_z_mm": stage_z,
                        "allowed_mm": [settings.stage_z_min_mm, settings.stage_z_max_mm],
                        "evidence": evidence.crop("stage_z"),
                    },
                )
            self._complete_stage(
                ctx,
                "40_fwd_verified",
                {
                    "stage_z_mm": stage_z,
                    "allowed_mm": [settings.stage_z_min_mm, settings.stage_z_max_mm],
                    "confirmation_source": confirmation_source,
                    "evidence": evidence.crop("stage_z"),
                },
            )

    def move_to_ebsd_position(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span("move_to_ebsd_position"):
            click_control(ctx, "apreo_position_ebsd", name="open_move_to_ebsd")
            wait_chunked(ctx, settings.control_wait_s, name="wait_move_to_ebsd_dialog")
            dialog = ctx.gui.screenshot()
            dialog_confirmed = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_move_to_ebsd_dialog",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请确认 Move to EBSD position 对话框已经显示，且确认移动是安全的；"
                    "然后直接切回本终端输入 yes： "
                ),
            )
            if not dialog_confirmed:
                raise WorkflowFail(
                    "move_to_ebsd_dialog_not_confirmed",
                    {"evidence": dialog.screenshot_path},
                )
            click_control(ctx, "apreo_move_to_ebsd_ok", name="confirm_move_to_ebsd")
            wait_chunked(
                ctx,
                settings.stage_move_wait_s,
                name="wait_ebsd_position_move",
            )
            after = ctx.gui.screenshot()
            move_complete = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_ebsd_position_complete",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请确认 Move to EBSD position 已完成、确认对话框已关闭且平台不再"
                    "移动；然后直接切回本终端输入 yes： "
                ),
            )
            if not move_complete:
                raise WorkflowFail(
                    "ebsd_position_move_not_confirmed",
                    {"evidence": after.screenshot_path},
                )
            self._complete_stage(
                ctx,
                "50_ebsd_positioned",
                {
                    "dialog_evidence": dialog.screenshot_path,
                    "after_evidence": after.screenshot_path,
                    "move_complete": True,
                },
            )

    def prepare_image_quality(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span("prepare_image_quality"):
            replace_control_text(
                ctx,
                "apreo_detector_magnification_input",
                settings.focus_magnification_x,
                wait_s=settings.control_wait_s,
                name="set_focus_magnification",
            )
            press(ctx, "f9", name="auto_exposure_f9")
            wait_chunked(
                ctx,
                settings.auto_exposure_wait_s,
                name="wait_auto_exposure",
            )
            focus = self.search_best_focus(ctx, settings)
            replace_control_text(
                ctx,
                "apreo_detector_magnification_input",
                settings.sample_magnification_x,
                wait_s=settings.control_wait_s,
                name="set_final_magnification",
            )
            tilt_correction_enabled = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_tilt_correction_enabled",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请检查 Apreo：Tilt Correction 当前是否已经勾选？最后将 Apreo "
                    "置于前台并直接切回本终端输入 yes 或 no： "
                ),
            )
            if not tilt_correction_enabled:
                click_control(
                    ctx,
                    "apreo_tilt_correction",
                    name="enable_tilt_correction",
                )
                wait_chunked(
                    ctx,
                    settings.control_wait_s,
                    name="wait_tilt_correction",
                )
            tilt_ready = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_tilt_correction_ready",
                fn=prompt_yes_no,
                target_app="Apreo",
                prompt=(
                    "请确认最终倍率正确且 Tilt Correction 现在已经勾选；"
                    "然后直接切回本终端输入 yes： "
                ),
            )
            if not tilt_ready:
                raise WorkflowFail("tilt_correction_not_confirmed", {})
            evidence = ctx.gui.screenshot(
                crops={
                    "detector_view_1": ctx.config.region("detector_view_1"),
                    "ebsd_parameter_panel": ctx.config.region("ebsd_parameter_panel"),
                }
            )
            self._complete_stage(
                ctx,
                "60_focus_tilt_ready",
                {
                    "focus_magnification_x": settings.focus_magnification_x,
                    "final_magnification_x": settings.sample_magnification_x,
                    "auto_exposure": "F9",
                    "focus": focus,
                    "tilt_correction_enabled": True,
                    "tilt_correction_was_enabled": tilt_correction_enabled,
                    "evidence": evidence.screenshot_path,
                },
            )

    def search_best_focus(self, ctx, settings: EbsdRunSettings) -> dict:
        history: list[dict] = []

        def capture(position: int, label: str) -> float:
            observation = ctx.gui.screenshot(
                crops={"detector_view_1": ctx.config.region("detector_view_1")}
            )
            image_path = observation.crop("detector_view_1")
            score = ctx.call.python(
                name="calculate_detector_sharpness",
                fn=calculate_laplacian_sharpness,
                image_path=image_path,
            )
            score = float(score)
            if not math.isfinite(score):
                raise WorkflowFail(
                    "invalid_focus_score",
                    {"score": score, "image": image_path},
                )
            item = {
                "index": len(history),
                "position_steps": position,
                "label": label,
                "sharpness": score,
                "image": image_path,
            }
            history.append(item)
            ctx.state.set("focus_history", history)
            return score

        best_position = 0
        current_position = 0
        best_score = capture(0, "initial")
        minimum = settings.focus_min_sharpness
        if minimum is not None and best_score >= minimum:
            return {
                "best_position_steps": 0,
                "best_sharpness": best_score,
                "history": history,
            }

        for direction in (1, -1):
            if current_position:
                ctx.gui.scroll_rect(
                    "apreo_detector_view_1_wd",
                    clicks=-current_position * settings.focus_scroll_clicks,
                    sample="center",
                    name="focus_return_to_origin",
                )
                current_position = 0
                wait_chunked(ctx, settings.focus_settle_s, name="focus_origin_settle")

            for step in range(1, settings.focus_max_steps_per_direction + 1):
                ctx.gui.scroll_rect(
                    "apreo_detector_view_1_wd",
                    clicks=direction * settings.focus_scroll_clicks,
                    sample="center",
                    name=f"focus_move_{direction:+d}_{step}",
                )
                current_position += direction
                wait_chunked(ctx, settings.focus_settle_s, name="focus_settle")
                score = capture(current_position, f"direction_{direction:+d}_step_{step}")
                improvement = max(
                    abs(best_score) * settings.focus_min_improvement_ratio,
                    1e-9,
                )
                if score > best_score + improvement:
                    best_score = score
                    best_position = current_position
                    if minimum is not None and best_score >= minimum:
                        break
                else:
                    break
            if minimum is not None and best_score >= minimum:
                break

        if current_position != best_position:
            ctx.gui.scroll_rect(
                "apreo_detector_view_1_wd",
                clicks=(best_position - current_position) * settings.focus_scroll_clicks,
                sample="center",
                name="focus_restore_best_position",
            )
            wait_chunked(ctx, settings.focus_settle_s, name="focus_best_settle")
            current_position = best_position
        final_score = capture(current_position, "final_best")

        if minimum is not None and final_score < minimum:
            raise WorkflowFail(
                "focus_not_clear",
                {
                    "historical_best_sharpness": best_score,
                    "final_sharpness": final_score,
                    "required_sharpness": minimum,
                    "history": history,
                },
            )
        return {
            "best_position_steps": best_position,
            "best_sharpness": final_score,
            "historical_best_sharpness": best_score,
            "history": history,
        }

    def prepare_xtal_detector(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span("prepare_xtal_detector"):
            if settings.xtalview_foreground_mode == "operator_assisted":
                confirmed = self._operator_prompt_and_refocus(
                    ctx,
                    settings,
                    name="operator_confirm_xtalview_foreground",
                    fn=prompt_yes_no,
                    target_app="xTALView",
                    prompt=(
                        "请将 xTALView 置于前台并确认界面与标注布局一致；"
                        "然后直接切回本终端输入 yes（输入后会自动切回 xTALView）： "
                    ),
                )
                if not confirmed:
                    raise WorkflowFail("xtalview_foreground_not_confirmed", {})
            wait_chunked(
                ctx,
                settings.xtalview_transition_wait_s,
                name="wait_xtalview_foreground",
            )
            click_control(
                ctx,
                "xtal_detector_setup_tab",
                name="open_detector_setup",
            )
            wait_chunked(ctx, settings.control_wait_s, name="wait_detector_setup")
            setup_evidence = ctx.gui.screenshot(
                crops={
                    "chamber_front": ctx.config.region("xtal_chamber_front_view"),
                    "insertion_status": ctx.config.region(
                        "xtal_detector_insertion_status"
                    ),
                }
            )
            idle_confirmed = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_detector_idle_ready",
                fn=prompt_yes_no,
                target_app="xTALView",
                prompt=(
                    "请确认 Detector Setup 已打开、State 为 Ready、探头没有移动且 CCD "
                    "Camera 正视图可用；然后直接切回本终端输入 yes： "
                ),
            )
            if not idle_confirmed:
                raise WorkflowFail(
                    "detector_not_idle_ready",
                    {
                        "insertion_status": setup_evidence.crop("insertion_status"),
                        "chamber_front": setup_evidence.crop("chamber_front"),
                    },
                )

            safe = self._move_xtal_detector(
                ctx,
                settings,
                position="safe",
                control_name="xtal_move_safe_inserted",
            )
            full = self._move_xtal_detector(
                ctx,
                settings,
                position="full",
                control_name="xtal_move_full_inserted",
            )

            click_control(
                ctx,
                "xtal_acquire_new_image",
                name="acquire_inserted_detector_image",
            )
            wait_chunked(
                ctx,
                settings.detector_image_wait_s,
                name="wait_inserted_detector_image",
            )
            acquired = ctx.gui.screenshot(
                crops={
                    "detector_pattern": ctx.config.region(
                        "xtal_detector_pattern_view"
                    ),
                    "chamber_front": ctx.config.region("xtal_chamber_front_view"),
                }
            )
            image_confirmed = self._operator_prompt_and_refocus(
                ctx,
                settings,
                name="operator_confirm_inserted_pattern_acquired",
                fn=prompt_yes_no,
                target_app="xTALView",
                prompt=(
                    "请确认 acquire new image 已完成，探测器视图已更新且探头仍无接触；"
                    "然后直接切回本终端输入 yes： "
                ),
            )
            if not image_confirmed:
                raise WorkflowFail(
                    "inserted_detector_image_not_confirmed",
                    {
                        "detector_current_position": "full_inserted",
                        "manual_recovery_required": True,
                        "detector_pattern": acquired.crop("detector_pattern"),
                        "chamber_front": acquired.crop("chamber_front"),
                    },
                )
            self._complete_stage(
                ctx,
                "65_xtal_detector_ready",
                {
                    "safe_insertion": safe,
                    "full_insertion": full,
                    "detector_pattern": acquired.crop("detector_pattern"),
                    "chamber_front": acquired.crop("chamber_front"),
                },
            )

    def _move_xtal_detector(
        self,
        ctx,
        settings: EbsdRunSettings,
        *,
        position: str,
        control_name: str,
    ) -> dict:
        display_name = "Safe Inserted" if position == "safe" else "Full Inserted"
        move_to_control(
            ctx,
            control_name,
            name=f"hover_{position}_inserted_button",
        )
        wait_chunked(
            ctx,
            settings.detector_hover_preview_wait_s,
            name=f"wait_{position}_insertion_preview",
        )
        before = ctx.gui.screenshot(
            crops={
                "chamber_front": ctx.config.region("xtal_chamber_front_view"),
                "insertion_status": ctx.config.region(
                    "xtal_detector_insertion_status"
                ),
            }
        )
        path_clear = self._operator_prompt_and_refocus(
            ctx,
            settings,
            name=f"operator_confirm_{position}_insertion_path_clear",
            fn=prompt_yes_no,
            target_app="xTALView",
            prompt=(
                f"鼠标当前仅悬停在 Move to {display_name} Position，尚未点击。"
                "请观察 CCD Camera 正视图并确认探头路径与样品没有接触风险；"
                "然后直接切回本终端输入 yes 或 no： "
            ),
        )
        if not path_clear:
            raise WorkflowFail(
                f"detector_{position}_insertion_collision_risk",
                {
                    "position": position,
                    "clicked": False,
                    "detector_current_position": (
                        "safe_inserted" if position == "full" else "pre_safe_position"
                    ),
                    "manual_recovery_required": True,
                    "chamber_front": before.crop("chamber_front"),
                    "insertion_status": before.crop("insertion_status"),
                },
            )

        click_control(
            ctx,
            control_name,
            name=f"move_to_{position}_inserted_position",
        )
        move_to_control(
            ctx,
            "xtal_stop_detector_movement",
            name=f"arm_manual_stop_for_{position}_insertion",
        )
        wait_chunked(
            ctx,
            settings.detector_move_wait_s,
            name=f"wait_{position}_insertion_motion",
        )
        after = ctx.gui.screenshot(
            crops={
                "chamber_front": ctx.config.region("xtal_chamber_front_view"),
                "insertion_status": ctx.config.region(
                    "xtal_detector_insertion_status"
                ),
            }
        )
        move_result = self._operator_prompt_and_refocus(
            ctx,
            settings,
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
        if move_result == "complete_clear":
            return {
                "position": position,
                "path_clear_confirmed": True,
                "movement_complete_clear": True,
                "before_chamber_front": before.crop("chamber_front"),
                "after_chamber_front": after.crop("chamber_front"),
                "after_insertion_status": after.crop("insertion_status"),
            }
        if move_result not in {"stopped_by_operator", "abort"}:
            raise WorkflowFail(
                "invalid_detector_move_result",
                {"position": position, "result": move_result},
            )
        stopped = ctx.gui.screenshot(
            crops={
                "chamber_front": ctx.config.region("xtal_chamber_front_view"),
                "insertion_status": ctx.config.region(
                    "xtal_detector_insertion_status"
                ),
            }
        )
        raise WorkflowFail(
            f"detector_{position}_insertion_not_completed_safely",
            {
                "position": position,
                "operator_result": move_result,
                "detector_may_remain_inserted": True,
                "detector_current_position": f"unknown_after_{position}_move",
                "manual_recovery_required": True,
                "chamber_front": stopped.crop("chamber_front"),
                "insertion_status": stopped.crop("insertion_status"),
            },
        )

    def configure_phases(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span("configure_phases"):
            click_control(ctx, "xtal_live_points_tab", name="open_live_points")
            wait_chunked(ctx, settings.control_wait_s, name="wait_live_points")

            added = []
            if settings.phases_to_add:
                click_control(ctx, "xtal_add_phases", name="open_add_phases")
                wait_chunked(ctx, settings.control_wait_s, name="wait_phase_dialog")
                for phase in settings.phases_to_add:
                    replace_control_text(
                        ctx,
                        "phase_dialog_search_input",
                        phase,
                        wait_s=settings.control_wait_s,
                        name=f"search_phase_{phase}",
                    )
                    click_control(
                        ctx,
                        "phase_dialog_first_result",
                        name=f"select_phase_{phase}",
                    )
                    click_control(
                        ctx,
                        "phase_dialog_add_to_active",
                        name=f"add_active_phase_{phase}",
                    )
                    wait_chunked(
                        ctx,
                        settings.control_wait_s,
                        name=f"wait_add_phase_{phase}",
                    )
                    added.append(phase)
                click_control(ctx, "phase_dialog_close", name="close_phase_dialog")
                wait_chunked(ctx, settings.control_wait_s, name="wait_phase_dialog_close")

            evidence = ctx.gui.screenshot(
                crops={
                    "active_phases": ctx.config.region("xtal_active_phases_table")
                }
            )
            phases_confirmed = not settings.operator_input_enabled
            if settings.operator_input_enabled:
                phases_confirmed = self._operator_prompt_and_refocus(
                    ctx,
                    settings,
                    name="operator_confirm_active_phases",
                    fn=prompt_yes_no,
                    target_app="xTALView",
                    prompt=(
                        "请在 xTALView 中确认所有要求材质均已出现在 Active Phases；"
                        "然后直接切回本终端输入 yes（输入后会自动切回 xTALView）： "
                    ),
                )
            if not phases_confirmed:
                raise WorkflowFail(
                    "active_phases_not_confirmed",
                    {"evidence": evidence.crop("active_phases")},
                )
            self._complete_stage(
                ctx,
                "70_phases_ready",
                {
                    "requested": list(settings.material_phases),
                    "existing": list(settings.existing_phases),
                    "added": added,
                    "evidence": evidence.crop("active_phases"),
                },
            )

    def assess_live_points_quality(self, ctx, settings: EbsdRunSettings) -> dict:
        with ctx.trace.span("assess_live_points_quality"):
            measurements: list[dict] = []
            for point_name, x, y in LIVE_POINT_SAMPLES:
                click_control(
                    ctx,
                    "xtal_single_pattern_acquisition",
                    name=f"select_single_pattern_{point_name}",
                )
                click_region_point(
                    ctx,
                    "xtal_detector_pattern_view",
                    x,
                    y,
                    name=f"sample_live_point_{point_name}",
                )
                wait_chunked(
                    ctx,
                    settings.live_point_wait_s,
                    name=f"wait_live_point_{point_name}",
                )
                evidence = ctx.gui.screenshot(
                    crops={
                        "detector_pattern": ctx.config.region(
                            "xtal_detector_pattern_view"
                        ),
                        "phase_analysis": ctx.config.region(
                            "xtal_phase_analysis_results"
                        ),
                    }
                )
                index_quality = self._operator_prompt_and_refocus(
                    ctx,
                    settings,
                    name=f"operator_enter_index_quality_{point_name}",
                    fn=prompt_float,
                    target_app="xTALView",
                    prompt=(
                        f"请读取 {point_name} 采样点 Phases analysis results 中的 "
                        "Index Quality；然后直接切回本终端输入原始数值： "
                    ),
                )
                index_quality = float(index_quality)
                if not math.isfinite(index_quality) or index_quality < 0:
                    raise WorkflowFail(
                        "invalid_index_quality",
                        {
                            "point": point_name,
                            "value": index_quality,
                            "detector_current_position": "full_inserted",
                            "manual_recovery_required": True,
                            "evidence": evidence.crop("phase_analysis"),
                        },
                    )
                measurement = {
                    "point": point_name,
                    "region_norm": [x, y],
                    "index_quality": index_quality,
                    "detector_pattern": evidence.crop("detector_pattern"),
                    "phase_analysis": evidence.crop("phase_analysis"),
                }
                measurements.append(measurement)
                ctx.state.set("live_point_measurements", measurements)

            average = math.fsum(
                item["index_quality"] for item in measurements
            ) / len(measurements)
            passed = average > settings.index_quality_min_exclusive
            quality = {
                "measurements": measurements,
                "sample_count": len(measurements),
                "average_index_quality": average,
                "minimum_exclusive": settings.index_quality_min_exclusive,
                "comparison": "average_index_quality > minimum_exclusive",
                "passed": passed,
                "detector_may_remain_full_inserted_on_failure": True,
                "detector_current_position": "full_inserted",
                "manual_recovery_required_on_failure": True,
            }
            if not passed:
                ctx.state.patch(
                    {"75_live_points_quality_gate": {"status": "failed", **quality}}
                )
                raise WorkflowFail("index_quality_gate_failed", quality)
            self._complete_stage(
                ctx,
                "75_live_points_quality_passed",
                quality,
            )
            return quality

    def configure_map(self, ctx, settings: EbsdRunSettings) -> float:
        with ctx.trace.span("configure_map"):
            click_control(
                ctx,
                "xtal_map_acquisition_tab",
                name="open_map_acquisition",
            )
            wait_chunked(ctx, settings.control_wait_s, name="wait_map_acquisition")
            right_click_region_center(
                ctx,
                "xtal_map_view",
                name="open_map_context_menu",
            )
            wait_chunked(ctx, settings.control_wait_s, name="wait_map_context_menu")
            click_control(
                ctx,
                "xtal_full_screen_map_menu_item",
                name="select_full_screen_map",
            )
            click_control(ctx, "xtal_fixed_map_size", name="select_fixed_map_size")
            replace_control_text(
                ctx,
                "xtal_step_size_input",
                f"{settings.map_step_size_nm:g}",
                wait_s=settings.control_wait_s,
                name="set_map_step_size_nm",
            )
            evidence = ctx.gui.screenshot(
                crops={
                    "map_view": ctx.config.region("xtal_map_view"),
                    "total_acquisition_time": ctx.config.region(
                        "xtal_total_acquisition_time"
                    ),
                }
            )
            total_acquisition_time_s = settings.total_acquisition_time_s
            time_source = "workspace"
            if settings.operator_input_enabled or total_acquisition_time_s is None:
                total_acquisition_time_s = self._operator_prompt_and_refocus(
                    ctx,
                    settings,
                    name="operator_confirm_total_acquisition_time",
                    fn=prompt_duration_seconds,
                    target_app="xTALView",
                    prompt=(
                        "请读取 xTALView 的 Total Acquisition Time；然后直接切回本终端"
                        "输入秒数、MM:SS 或 HH:MM:SS（输入后会自动切回 xTALView）： "
                    ),
                )
                time_source = "operator_input"
            if (
                total_acquisition_time_s is None
                or not math.isfinite(total_acquisition_time_s)
                or total_acquisition_time_s <= 0
            ):
                raise WorkflowFail(
                    "invalid_total_acquisition_time",
                    {"total_acquisition_time_s": total_acquisition_time_s},
                )
            self._complete_stage(
                ctx,
                "80_map_ready",
                {
                    "size_mode": "Fixed Map Size",
                    "step_size_nm": settings.map_step_size_nm,
                    "total_acquisition_time_s": total_acquisition_time_s,
                    "time_source": time_source,
                    "total_time_evidence": evidence.crop("total_acquisition_time"),
                    "map_evidence": evidence.crop("map_view"),
                },
            )
            return float(total_acquisition_time_s)

    def acquire_map(
        self,
        ctx,
        settings: EbsdRunSettings,
        total_acquisition_time_s: float,
    ) -> None:
        with ctx.trace.span("acquire_map"):
            click_control(ctx, "xtal_map_start", name="start_map_acquisition")
            total_wait = float(total_acquisition_time_s)
            total_wait += settings.acquisition_wait_buffer_s
            wait_chunked(ctx, total_wait, name="wait_map_acquisition_complete")
            evidence = ctx.gui.screenshot(
                crops={"map_view": ctx.config.region("xtal_map_view")}
            )
            completion_confirmed = not settings.operator_input_enabled
            if settings.operator_input_enabled:
                completion_confirmed = self._operator_prompt_and_refocus(
                    ctx,
                    settings,
                    name="operator_confirm_map_complete",
                    fn=prompt_yes_no,
                    target_app="xTALView",
                    prompt=(
                        "请在 xTALView 中确认 Map Acquisition 已成功完成；"
                        "然后直接切回本终端输入 yes（输入后会自动切回 xTALView）： "
                    ),
                )
            if not completion_confirmed:
                raise WorkflowFail(
                    "map_acquisition_not_confirmed",
                    {"evidence": evidence.crop("map_view")},
                )
            self._complete_stage(
                ctx,
                "90_acquired",
                {
                    "waited_s": total_wait,
                    "completion_policy": (
                        "configured total time plus safety buffer and operator confirmation"
                        if settings.operator_input_enabled
                        else "configured total time plus safety buffer"
                    ),
                    "evidence": evidence.crop("map_view"),
                },
            )

    def _prepare_export_plan(self, ctx, settings: EbsdRunSettings) -> dict:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        directory = settings.resolve_export_dir(ctx.config.root)
        ang_path = absolute_export_path(
            directory,
            safe_export_name(settings.sample_name, timestamp, ".ang"),
        )
        hdf5_path = absolute_export_path(
            directory,
            safe_export_name(
                settings.sample_name,
                timestamp,
                settings.hdf5_extension,
            ),
        )
        existing = [str(path) for path in (ang_path, hdf5_path) if path.exists()]
        if existing:
            raise WorkflowFail(
                "export_target_exists",
                {"paths": existing, "policy": "existing files are never overwritten"},
            )
        plan = {
            "timestamp": timestamp,
            "ang_path": ang_path,
            "hdf5_path": hdf5_path,
        }
        ctx.state.patch(
            {
                "export_plan": {
                    "timestamp": timestamp,
                    "ang": str(ang_path),
                    "hdf5": str(hdf5_path),
                    "targets_absent_before_hardware_actions": True,
                }
            }
        )
        return plan

    def export_results(
        self,
        ctx,
        settings: EbsdRunSettings,
        export_plan: dict,
    ) -> dict:
        with ctx.trace.span("export_results"):
            timestamp = str(export_plan["timestamp"])
            ang_path = Path(export_plan["ang_path"])
            hdf5_path = Path(export_plan["hdf5_path"])
            self._export_one(
                ctx,
                menu_control="xtal_export_ang_menu_item",
                output_path=ang_path,
                label="ang",
                wait_s=settings.export_dialog_wait_s,
            )
            self._complete_stage(
                ctx,
                "95_ang_exported",
                {"path": str(ang_path)},
            )
            self._export_one(
                ctx,
                menu_control="xtal_export_hdf5_menu_item",
                output_path=hdf5_path,
                label="hdf5",
                wait_s=settings.export_dialog_wait_s,
            )
            self._complete_stage(
                ctx,
                "96_hdf5_exported",
                {"path": str(hdf5_path)},
            )
            return {
                "timestamp": timestamp,
                "ang": str(ang_path),
                "hdf5": str(hdf5_path),
            }

    def _export_one(
        self,
        ctx,
        *,
        menu_control: str,
        output_path: Path,
        label: str,
        wait_s: float,
    ) -> None:
        if output_path.exists():
            raise WorkflowFail(
                "export_target_exists",
                {
                    "format": label,
                    "path": str(output_path),
                    "policy": "existing files are never overwritten",
                },
            )
        click_control(ctx, "xtal_file_menu", name=f"open_file_menu_{label}")
        wait_chunked(ctx, wait_s, name=f"wait_file_menu_{label}")
        click_control(ctx, menu_control, name=f"select_export_{label}")
        wait_chunked(ctx, wait_s, name=f"wait_export_dialog_{label}")
        click_control(
            ctx,
            "save_dialog_filename_input",
            name=f"focus_export_filename_{label}",
        )
        hotkey(ctx, "ctrl", "a", name=f"select_export_filename_{label}")
        type_text(ctx, str(output_path), name=f"type_export_filename_{label}")
        press(ctx, "enter", name=f"save_export_{label}")
        wait_chunked(ctx, wait_s, name=f"wait_export_file_{label}")
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise WorkflowFail(
                "export_not_created",
                {"format": label, "path": str(output_path)},
            )

    def _operator_prompt_and_refocus(
        self,
        ctx,
        settings: EbsdRunSettings,
        *,
        name: str,
        fn,
        target_app: str,
        prompt: str,
    ):
        value = ctx.call.python(name=name, fn=fn, prompt=prompt)
        if settings.operator_refocus_mode != "target_then_terminal_alt_tab":
            raise WorkflowFail(
                "unsafe_operator_refocus_mode",
                {"mode": settings.operator_refocus_mode, "target_app": target_app},
            )
        target_key = target_app.casefold().replace(" ", "_")
        hotkey(
            ctx,
            "alt",
            "tab",
            name=f"return_to_{target_key}_after_{name}",
        )
        wait_chunked(
            ctx,
            settings.control_wait_s,
            name=f"wait_{target_key}_after_{name}",
        )
        evidence = ctx.gui.screenshot()
        ctx.trace.event(
            "operator_focus_handoff",
            name=name,
            inputs={"target_app": target_app},
            outputs={"evidence": evidence.screenshot_path},
        )
        return value

    def _complete_stage(self, ctx, checkpoint: str, data: dict) -> None:
        state = {"status": "completed", **data}
        ctx.state.patch(
            {
                checkpoint: state,
                "last_completed_stage": checkpoint,
            }
        )
        ctx.checkpoint(checkpoint)
