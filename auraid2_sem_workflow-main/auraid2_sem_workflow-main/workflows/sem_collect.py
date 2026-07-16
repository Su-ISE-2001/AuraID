from __future__ import annotations

from pathlib import Path

from auraid2_workflow_sdk import WorkflowFail, WorkflowResult
from workflow_lib.coordinate_utils import generate_random_point_in_circle
from workflow_lib.legacy_adapter import LegacyCollectorAdapter


class SemCollectWorkflow:
    """Converted LabCUA SEM collection script in AuraID2 v3 style."""

    def smoke(self, ctx):
        health = ctx.gui.health()
        obs = ctx.gui.screenshot(crops={"main_image": ctx.config.region("sem_main_image")})
        ctx.state.patch({"runtime_health": health, "smoke_screenshot": obs.screenshot_path})
        return WorkflowResult(status="success", data={"health": health, "run_dir": str(ctx.run_dir)})

    def run(self, ctx):
        adapter = LegacyCollectorAdapter(ctx)
        with ctx.trace.span("sem_collect_sample"):
            sample_found = self.select_region_and_sample(ctx, adapter)
            self.set_magnification(ctx)
            self.prepare_image_quality(ctx, adapter)
            self.capture_and_save(ctx, adapter)
        return WorkflowResult(status="success", data={"sample_found": sample_found, "run_dir": str(ctx.run_dir)})

    def select_region_and_sample(self, ctx, adapter: LegacyCollectorAdapter) -> bool:
        retry_max = int(ctx.config.default("sample_retry_max", 5))
        center = ctx.config.default("navigation_sample_center", [0.811, 0.195])
        radius = float(ctx.config.default("navigation_sample_radius", 0.01))

        for attempt in range(1, retry_max + 1):
            with ctx.trace.span("select_region_and_sample_attempt", {"attempt": attempt}):
                ctx.state.set("sample_attempt", attempt)
                x, y = generate_random_point_in_circle(float(center[0]), float(center[1]), radius)
                ctx.gui.double_click(x, y, name="select_navigation_region")
                ctx.gui.wait(float(ctx.config.default("after_navigation_wait_s", 5.0)))

                self.run_autofocus(ctx, adapter)
                obs = ctx.gui.screenshot(crops={"main_image": ctx.config.region("sem_main_image")})
                screenshot = ctx.gui.open_image(obs.screenshot_path)
                cv_dir = Path(ctx.run_dir) / "artifacts" / "cv" / f"sample_attempt_{attempt:02d}"
                from workflow_lib.image_processing import select_sample_from_sem

                sample_x, sample_y = ctx.call.python(
                    name="select_sample_from_sem",
                    fn=select_sample_from_sem,
                    screenshot=screenshot,
                    crop_region=ctx.config.region("sem_main_image"),
                    threshold_value=int(ctx.config.default("sample_threshold_value", 110)),
                    min_contour_area=int(ctx.config.default("sample_min_contour_area", 100)),
                    top_n=int(ctx.config.default("sample_top_n", 5)),
                    output_dir=str(cv_dir),
                )

                if sample_x is not None and sample_y is not None:
                    ctx.gui.double_click(float(sample_x), float(sample_y), name="select_sample")
                    ctx.state.patch({"sample_plan": {"x": sample_x, "y": sample_y, "attempt": attempt}})
                    return True

        ctx.state.patch({"sample_plan": {"status": "not_found", "attempts": retry_max}})
        if bool(ctx.config.default("require_sample_found", False)):
            raise WorkflowFail("sample_not_found", {"attempts": retry_max})
        ctx.log("sample_not_found_continue", attempts=retry_max)
        return False

    def set_magnification(self, ctx) -> None:
        with ctx.trace.span("set_magnification", {"target": ctx.config.default("target_magnification", 10000)}):
            ctx.gui.click_rect("mag_dropdown")
            ctx.gui.wait(float(ctx.config.default("after_click_wait_s", 2.0)))
            ctx.gui.click_rect("mag_10000")
            ctx.gui.wait(float(ctx.config.default("after_click_wait_s", 2.0)))
            ctx.state.set("magnification", ctx.config.default("target_magnification", 10000))

    def prepare_image_quality(self, ctx, adapter: LegacyCollectorAdapter) -> None:
        with ctx.trace.span("prepare_image_quality"):
            is_clear = bool(ctx.config.default("assume_image_clear", False))
            ctx.state.set("image_clear_initial", is_clear)
            if is_clear:
                return

            ctx.gui.click_rect("se_mode_button")
            ctx.gui.wait(float(ctx.config.default("after_click_wait_s", 2.0)))
            ctx.gui.click_rect("se_low_gain")
            self.reset_se_slider(ctx)
            self.tune_se_gain(ctx)
            self.run_autofocus(ctx, adapter)
            self.find_best_focus(ctx, adapter)

    def reset_se_slider(self, ctx) -> None:
        start = ctx.config.control("se_slider_start")
        end = ctx.config.control("se_slider_center")
        ctx.gui.drag(
            start={"space": "screen_norm", "x": (start[0] + start[2]) / 2, "y": (start[1] + start[3]) / 2},
            end={"space": "screen_norm", "x": (end[0] + end[2]) / 2, "y": (end[1] + end[3]) / 2},
            duration=1.0,
            name="reset_se_slider",
        )
        ctx.gui.wait(float(ctx.config.default("image_stabilize_wait_s", 1.0)))

    def tune_se_gain(self, ctx) -> None:
        with ctx.trace.span("tune_se_gain"):
            current_x = float(ctx.config.default("se_slider_current_x", 0.815))
            y = float(ctx.config.default("se_slider_y", 0.425))
            step = float(ctx.config.default("se_step_size", 0.0015))
            max_adjustments = int(ctx.config.default("se_adjustment_max", 30))
            history = []

            for index in range(max_adjustments):
                ctx.gui.wait(float(ctx.config.default("image_stabilize_wait_s", 1.0)))
                obs = ctx.gui.screenshot(crops={"main_image": ctx.config.region("sem_main_image")})
                screenshot = ctx.gui.open_image(obs.screenshot_path)
                from workflow_lib.image_processing import is_image_over_exposed

                exposure = ctx.call.python(
                    name="is_image_over_exposed",
                    fn=is_image_over_exposed,
                    screenshot=screenshot,
                    check_region=ctx.config.region("sem_main_image"),
                    over_threshold=int(ctx.config.default("se_over_threshold", 200)),
                    over_exposed_ratio=float(ctx.config.default("se_over_ratio", 0.3)),
                    under_threshold=int(ctx.config.default("se_under_threshold", 90)),
                    under_exposed_ratio=float(ctx.config.default("se_under_ratio", 0.3)),
                )
                history.append({"iteration": index + 1, **exposure})
                ctx.state.set("se_history", history)
                if exposure["is_ok"]:
                    return
                if exposure["is_over_exposed"]:
                    next_x = current_x - step
                    direction = "decrease"
                elif exposure["is_under_exposed"]:
                    next_x = current_x + step
                    direction = "increase"
                else:
                    ctx.log("se_exposure_unclear", exposure=exposure)
                    return
                ctx.trace.event("policy.decision", name="se_gain_delta", outputs={"direction": direction, "next_x": next_x})
                ctx.gui.drag(
                    start={"space": "screen_norm", "x": current_x, "y": y},
                    end={"space": "screen_norm", "x": next_x, "y": y},
                    duration=1.0,
                    name=f"se_gain_{direction}",
                )
                current_x = next_x

            ctx.log("se_tuning_max_adjustments", max_adjustments=max_adjustments)

    def run_autofocus(self, ctx, adapter: LegacyCollectorAdapter) -> None:
        with ctx.trace.span("auto_focus"):
            from workflow_lib.image_processing import wait_for_auto_focus

            ctx.gui.click_rect("auto_focus_button")
            ctx.gui.wait(float(ctx.config.default("auto_focus_initial_wait_s", 1.0)))
            ctx.call.python(
                name="wait_for_auto_focus",
                fn=wait_for_auto_focus,
                collector=adapter,
                search_region=ctx.config.region("sem_main_image"),
                check_interval=float(ctx.config.default("auto_focus_check_interval_s", 1.0)),
                max_wait=float(ctx.config.default("autofocus_timeout_s", 300.0)),
            )

    def find_best_focus(self, ctx, adapter: LegacyCollectorAdapter) -> None:
        with ctx.trace.span("find_best_focus"):
            from workflow_lib.test_focus import find_best_focus_with_scroll

            best_found, best_sharpness = ctx.call.python(
                name="find_best_focus_with_scroll",
                fn=find_best_focus_with_scroll,
                collector=adapter,
                focus_control_region=ctx.config.control("focus_control"),
                check_region=ctx.config.region("sem_main_image"),
                scroll_steps=int(ctx.config.default("focus_scroll_steps", 500)),
                max_iterations=int(ctx.config.default("focus_max_iterations", 50)),
                algorithm=int(ctx.config.default("focus_algorithm", 2)),
            )
            ctx.state.patch({"focus": {"best_found": best_found, "best_sharpness": best_sharpness}})

    def capture_and_save(self, ctx, adapter: LegacyCollectorAdapter) -> None:
        with ctx.trace.span("capture_and_save"):
            previous_obs = ctx.gui.screenshot(crops={"capture_compare": ctx.config.region("capture_compare")})
            previous = ctx.gui.open_image(previous_obs.screenshot_path)
            ctx.gui.click_rect("capture_button")
            ctx.gui.wait(float(ctx.config.default("after_capture_click_wait_s", 2.0)))

            max_wait_iterations = int(ctx.config.default("capture_wait_iterations", 300))
            for wait_count in range(max_wait_iterations):
                current_obs = ctx.gui.screenshot(crops={"capture_compare": ctx.config.region("capture_compare")})
                current = ctx.gui.open_image(current_obs.screenshot_path)
                from workflow_lib.image_processing import is_capture_complete

                complete = ctx.call.python(
                    name="is_capture_complete",
                    fn=is_capture_complete,
                    current_screenshot=current,
                    previous_screenshot=previous,
                    check_region=ctx.config.region("capture_compare"),
                )
                if complete:
                    ctx.state.set("capture_complete", True)
                    break
                previous = current
                ctx.gui.wait(float(ctx.config.default("capture_poll_interval_s", 1.0)))
                ctx.state.set("capture_wait_count", wait_count + 1)
            else:
                ctx.state.set("capture_complete", False)
                ctx.log("capture_wait_timeout", iterations=max_wait_iterations)

            ctx.gui.wait(float(ctx.config.default("after_capture_done_wait_s", 2.0)))
            ctx.gui.click_rect("save_button")
            ctx.gui.wait(float(ctx.config.default("after_save_click_wait_s", 2.0)))
            ctx.gui.click_rect("confirm_button")
            ctx.gui.click_rect("video_mode_button")
            ctx.gui.wait(float(ctx.config.default("after_video_mode_wait_s", 2.0)))
