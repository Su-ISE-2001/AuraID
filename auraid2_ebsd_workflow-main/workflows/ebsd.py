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
from workflow_lib.state_reader import EbsdStateReader, OperatorStateReader


class EbsdWorkflow:
    """Traceable Apreo + xTALView EBSD acquisition workflow."""

    def __init__(self, state_reader: EbsdStateReader | None = None) -> None:
        self._state_reader = state_reader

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
            self.prepare_xtal_detector(ctx, settings) #这一步完成之后需要人工判断一下图像是否清晰，图像不清晰需要在Apreo中调整焦距，然后继续workflow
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
        reader = self._reader(ctx, settings)
        foreground_confirmed = reader.confirm_apreo_foreground(
            settings.apreo_foreground_confirmed
        ).value
        if not foreground_confirmed:
            raise WorkflowFail("apreo_foreground_not_confirmed", {})

        fresh_run_confirmed = reader.confirm_fresh_full_run().value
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
                "completion come from the configured state reader; production defaults "
                "to operator-confirmed inputs",
                "phase dialog and export controls require completed coordinates",
                "screen size validation does not prove that the expected application is foreground",
            ],
        }
        ctx.state.patch({"preflight": state, "last_completed_stage": "preflight"})
        ctx.checkpoint("00_preflight")
        return settings

    def enter_ebsd_region(self, ctx, settings: EbsdRunSettings) -> None:
        with ctx.trace.span("enter_ebsd_region", {"region": settings.region}):
            reader = self._reader(ctx, settings)
            ebsd_mode_enabled = reader.read_ebsd_mode_enabled().value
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
            mode_ready = reader.confirm_ebsd_mode_ready().value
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
            move_complete = reader.confirm_region_move_complete(
                settings.region
            ).value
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
            parameters_confirmed = self._reader(
                ctx, settings
            ).confirm_detector_parameters(
                settings.setup_magnification_x,
                settings.accelerating_voltage_kv,
                settings.beam_current_na,
            ).value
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

            reader = self._reader(ctx, settings)
            playback_confirmed = reader.confirm_view_playback(
                settings.playback_confirmed
            ).value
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
            move_complete = reader.confirm_sample_move_complete().value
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
            observation = self._reader(ctx, settings).read_stage_z_fwd_mm(
                settings.confirmed_stage_z_mm
            )
            stage_z = float(observation.value)
            confirmation_source = (
                "operator_input"
                if observation.source == "operator"
                else observation.source
            )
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
            reader = self._reader(ctx, settings)
            dialog_confirmed = reader.confirm_move_to_ebsd_dialog().value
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
            move_complete = reader.confirm_ebsd_position_complete().value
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
            reader = self._reader(ctx, settings)
            tilt_correction_enabled = reader.read_tilt_correction_enabled().value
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
            tilt_ready = reader.confirm_tilt_correction_ready().value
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
            reader = self._reader(ctx, settings)
            confirmed = reader.confirm_xtalview_foreground().value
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
            idle_confirmed = reader.confirm_detector_idle_ready().value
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
            image_confirmed = reader.confirm_inserted_pattern_acquired().value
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
        reader = self._reader(ctx, settings)
        path_clear = reader.confirm_detector_path_clear(position).value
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
        move_result = reader.report_detector_move_result(position).value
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
                move_to_control(
                    ctx,
                    "phase_dialog_main_frame",
                    name="position_pointer_in_phase_main_frame",
                )
                selection = self._reader(
                    ctx, settings
                ).confirm_phase_candidates_selected(settings.phases_to_add)
                if not selection.value:
                    raise WorkflowFail(
                        "phase_candidates_not_selected",
                        {
                            "required": list(settings.phases_to_add),
                            "selection_source": selection.source,
                            "policy": (
                                "operator must select exact phase rows in main_frame; "
                                "scroll down inside the frame when required"
                            ),
                        },
                    )
                click_control(
                    ctx,
                    "phase_dialog_add_phase_button",
                    name="add_selected_phases",
                )
                wait_chunked(
                    ctx,
                    settings.control_wait_s,
                    name="wait_add_selected_phases",
                )
                added.extend(settings.phases_to_add)
                click_control(
                    ctx,
                    "phase_dialog_close_button",
                    name="close_phase_dialog",
                )
                wait_chunked(ctx, settings.control_wait_s, name="wait_phase_dialog_close")

            evidence = ctx.gui.screenshot(
                crops={
                    "active_phases": ctx.config.region("xtal_active_phases_table")
                }
            )
            phases_confirmed = self._reader(
                ctx, settings
            ).confirm_active_phases(settings.material_phases).value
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
                    "selection_mode": "operator_assisted_dynamic_main_frame",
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
                observation = self._reader(ctx, settings).read_index_quality(
                    point_name
                )
                index_quality = float(observation.value)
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
                    "observation_source": observation.source,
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
            time_observation = self._reader(
                ctx, settings
            ).read_total_acquisition_time_s(settings.total_acquisition_time_s)
            total_acquisition_time_s = float(time_observation.value)
            time_source = (
                "operator_input"
                if time_observation.source == "operator"
                else time_observation.source
            )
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
            completion_observation = self._reader(
                ctx, settings
            ).confirm_map_complete()
            completion_confirmed = bool(completion_observation.value)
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
                    "confirmation_source": completion_observation.source,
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
            self._export_ang(
                ctx,
                output_path=ang_path,
                wait_s=settings.export_dialog_wait_s,
            )
            self._complete_stage(
                ctx,
                "95_ang_exported",
                {"path": str(ang_path)},
            )
            hdf5_source = self._export_hdf5(
                ctx,
                settings,
                output_path=hdf5_path,
                wait_s=settings.export_dialog_wait_s,
            )
            self._complete_stage(
                ctx,
                "96_hdf5_exported",
                {
                    "path": str(hdf5_path),
                    "source_path_before_normalization": str(hdf5_source),
                },
            )
            return {
                "timestamp": timestamp,
                "ang": str(ang_path),
                "hdf5": str(hdf5_path),
            }

    def _open_export_dialog(
        self,
        ctx,
        *,
        menu_control: str,
        label: str,
        wait_s: float,
    ) -> None:
        click_control(ctx, "xtal_file_menu", name=f"open_file_menu_{label}")
        wait_chunked(ctx, wait_s, name=f"wait_file_menu_{label}")
        click_control(ctx, menu_control, name=f"select_export_{label}")
        wait_chunked(ctx, wait_s, name=f"wait_export_dialog_{label}")

    @staticmethod
    def _require_new_export_target(output_path: Path, label: str) -> None:
        if output_path.exists():
            raise WorkflowFail(
                "export_target_exists",
                {
                    "format": label,
                    "path": str(output_path),
                    "policy": "existing files are never overwritten",
                },
            )

    @staticmethod
    def _verify_nonempty_export(output_path: Path, label: str) -> None:
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise WorkflowFail(
                "export_not_created",
                {"format": label, "path": str(output_path)},
            )

    def _export_ang(
        self,
        ctx,
        *,
        output_path: Path,
        wait_s: float,
    ) -> None:
        self._require_new_export_target(output_path, "ang")
        self._open_export_dialog(
            ctx,
            menu_control="xtal_export_ang_menu_item",
            label="ang",
            wait_s=wait_s,
        )
        click_control(
            ctx,
            "xtal_export_ang_filename_input",
            name="focus_export_filename_ang",
        )
        hotkey(ctx, "ctrl", "a", name="select_export_filename_ang")
        type_text(ctx, str(output_path), name="type_export_filename_ang")
        click_control(
            ctx,
            "xtal_export_ang_save_button",
            name="save_export_ang",
        )
        wait_chunked(ctx, wait_s, name="wait_export_file_ang")
        click_control(
            ctx,
            "xtal_export_result_ok_button",
            name="confirm_export_result_ang",
        )
        wait_chunked(ctx, wait_s, name="wait_export_result_ang")
        self._verify_nonempty_export(output_path, "ang")

    def _export_hdf5(
        self,
        ctx,
        settings: EbsdRunSettings,
        *,
        output_path: Path,
        wait_s: float,
    ) -> Path:
        self._require_new_export_target(output_path, "hdf5")
        before = self._snapshot_hdf5_files(output_path.parent)
        self._open_export_dialog(
            ctx,
            menu_control="xtal_export_hdf5_menu_item",
            label="hdf5",
            wait_s=wait_s,
        )
        location = self._reader(ctx, settings).confirm_hdf5_export_location(
            str(output_path.parent)
        )
        if not location.value:
            raise WorkflowFail(
                "hdf5_export_location_not_confirmed",
                {
                    "expected_directory": str(output_path.parent),
                    "policy": "do not confirm an unknown or existing HDF5 target",
                },
            )
        click_control(
            ctx,
            "xtal_export_hdf5_confirm_button",
            name="confirm_export_hdf5",
        )
        wait_chunked(ctx, wait_s, name="wait_export_file_hdf5")
        click_control(
            ctx,
            "xtal_export_result_ok_button",
            name="confirm_export_result_hdf5",
        )
        wait_chunked(ctx, wait_s, name="wait_export_result_hdf5")
        source = self._normalize_hdf5_output(before, output_path)
        self._verify_nonempty_export(output_path, "hdf5")
        return source

    @staticmethod
    def _snapshot_hdf5_files(directory: Path) -> set[Path]:
        try:
            return {
                path.resolve()
                for path in directory.iterdir()
                if path.is_file() and path.suffix.casefold() in {".h5", ".hdf5"}
            }
        except OSError as exc:
            raise WorkflowFail(
                "hdf5_export_directory_unreadable",
                {"directory": str(directory), "error": str(exc)},
            ) from exc

    def _normalize_hdf5_output(
        self,
        before: set[Path],
        output_path: Path,
    ) -> Path:
        output_path = output_path.resolve()
        after = self._snapshot_hdf5_files(output_path.parent)
        candidates = sorted(after - before, key=str)
        if len(candidates) != 1:
            raise WorkflowFail(
                "hdf5_export_candidate_count_invalid",
                {
                    "directory": str(output_path.parent),
                    "candidate_count": len(candidates),
                    "candidates": [str(path) for path in candidates],
                    "policy": "exactly one new .h5/.hdf5 file is required",
                },
            )
        source = candidates[0]
        self._verify_nonempty_export(source, "hdf5")
        if source == output_path:
            return source
        if output_path.exists():
            raise WorkflowFail(
                "export_target_exists",
                {"format": "hdf5", "path": str(output_path)},
            )
        try:
            source.rename(output_path)
        except OSError as exc:
            raise WorkflowFail(
                "hdf5_export_rename_failed",
                {
                    "source": str(source),
                    "target": str(output_path),
                    "error": str(exc),
                },
            ) from exc
        return source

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

    def _reader(self, ctx, settings: EbsdRunSettings) -> EbsdStateReader:
        if self._state_reader is not None:
            return self._state_reader
        return OperatorStateReader(
            ctx=ctx,
            settings=settings,
            prompt_gateway=self._operator_prompt_and_refocus,
        )

    def _complete_stage(self, ctx, checkpoint: str, data: dict) -> None:
        state = {"status": "completed", **data}
        ctx.state.patch(
            {
                checkpoint: state,
                "last_completed_stage": checkpoint,
            }
        )
        ctx.checkpoint(checkpoint)
