from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from auraid2_workflow_sdk import WorkflowResult
from workflow_lib.legacy_adapter import LegacyCollectorAdapter
from workflow_lib.phase_log import PhaseLogger


class Su8600PowderWorkflow:
    """AuraID2 v3 workflow wrapper for the LabCUA SU8600 powder scripts."""

    def smoke(self, ctx):
        health = ctx.gui.health()
        obs = ctx.gui.screenshot(crops={"sem_main_image": ctx.config.region("sem_main_image")})
        ctx.state.patch({"runtime_health": health, "smoke_screenshot": obs.screenshot_path})
        return WorkflowResult(status="success", data={"health": health, "run_dir": str(ctx.run_dir)})

    def run(self, ctx):
        collector = LegacyCollectorAdapter(ctx)
        logger = self._logger(ctx)
        phases = PhaseLogger(logger, ctx)
        diameters: list[float] = []

        with ctx.trace.span("su8600_powder_collection"):
            with phases.phase("workflow_init", "初始化", run_dir=str(ctx.run_dir)):
                screenshot = collector.get_observation()
                self._configure_sem_region(screenshot)
                import su8600.function_modules as fm
                logger.info(
                    f"[PHASE INFO] screenshot={screenshot.width}x{screenshot.height}, "
                    f"sem_region={fm.SEM_IMAGE_REGION}"
                )

            self._prepare_instrument(ctx, collector, logger, phases)

            capture_num = int(ctx.config.default("capture_num", 3))
            mag_list = self._mag_list(ctx.config.default("mag_times", [0]))
            ctx.state.patch({"capture_num": capture_num, "mag_times": mag_list})
            logger.info(f"[PHASE INFO] capture_num={capture_num}, mag_times={mag_list}")

            for capture_index in range(capture_num):
                with ctx.trace.span("capture_particle_set", {"index": capture_index + 1}):
                    with phases.phase(
                        "capture_round",
                        f"第 {capture_index + 1}/{capture_num} 轮拍摄",
                        capture_index=capture_index + 1,
                        capture_total=capture_num,
                    ):
                        diameters.extend(
                            self._run_capture_set(ctx, collector, logger, phases, mag_list, capture_index, screenshot)
                        )

            with phases.phase("particle_statistics", "粒径统计", diameter_count=len(diameters)):
                stats = self._measure(ctx, logger, diameters)
            collector.end_collect()

        return WorkflowResult(
            status="success",
            data={
                "capture_num": capture_num,
                "diameter_count": len(diameters),
                "stats": self._jsonable(stats),
                "run_dir": str(ctx.run_dir),
            },
        )

    def _prepare_instrument(
        self,
        ctx,
        collector: LegacyCollectorAdapter,
        logger: logging.Logger,
        phases: PhaseLogger,
    ) -> None:
        import su8600.function_modules as fm

        with phases.phase("instrument_setup", "仪器准备"):
            if bool(ctx.config.default("need_open_software", False)):
                with ctx.trace.span("open_su8600_and_stage"):
                    with phases.phase("open_software", "打开 SU8600 软件"):
                        fm.open_su8600(collector_=collector, wait_open=True)
                        fm.stage(collector_=collector)

            if not bool(ctx.config.default("beam_is_on", True)):
                with ctx.trace.span("turn_beam_on_and_align"):
                    with phases.phase("beam_align", "开束流并对准"):
                        fm.optics_on(collector_=collector)
                        fm.alignment(
                            collector_=collector,
                            beam_align=True,
                            aperture_align=False,
                            stig_corr_x=str(ctx.config.default("stigmator_x", "")),
                            stig_corr_y=str(ctx.config.default("stigmator_y", "")),
                        )

            with ctx.trace.span("detector_and_scan_setup"):
                with phases.phase(
                    "detector_scan_setup",
                    "探测器与扫描速度",
                    detector=str(ctx.config.default("detector", "UD")),
                    scan_speed=str(ctx.config.default("scan_speed", "Fast2")),
                ):
                    fm.change_detector(collector_=collector, logger=logger, detect=str(ctx.config.default("detector", "UD")))
                    fm.set_scan_speed(collector_=collector, logger=logger, speed=str(ctx.config.default("scan_speed", "Fast2")))

    def _run_capture_set(
        self,
        ctx,
        collector: LegacyCollectorAdapter,
        logger: logging.Logger,
        phases: PhaseLogger,
        mag_list: list[int],
        capture_index: int,
        initial_screenshot,
    ) -> list[float]:
        import su8600.function_modules as fm

        diameters: list[float] = []
        current_detector = str(ctx.config.default("detector", "UD"))
        current_scan_speed = str(ctx.config.default("scan_speed", "Fast2"))
        with phases.phase(
            "find_cluster",
            "低倍找样品簇",
            mode=str(ctx.config.default("cluster_dedicate_mode", "auto")),
        ):
            fm.find_cluster(
                collector_=collector,
                dedicate_mode=ctx.config.default("cluster_dedicate_mode", "auto"),
                dither=bool(ctx.config.default("cluster_dither", True)),
                use_abcc=bool(ctx.config.default("cluster_use_abcc", False)),
                need_expand=bool(ctx.config.default("cluster_need_expand", True)),
                top_n=int(ctx.config.default("cluster_top_n", 1)),
            )

        curr_mouse = "XYR"
        scroll_cnt = 0
        for mag_index, mag_times in enumerate(mag_list):
            with ctx.trace.span("capture_at_magnification", {"mag_times": mag_times}):
                mag_label = "自动倍率" if mag_times == 0 else f"固定 {mag_times}x"
                with phases.phase(
                    "magnification_pass",
                    f"倍率阶段 {mag_index + 1}/{len(mag_list)} ({mag_label})",
                    mag_times=mag_times,
                ):
                    if mag_times > 0:
                        with phases.phase("fixed_magnification", "固定倍率放大", mag_times=mag_times):
                            fm.fixed_magnification(collector_=collector, logger=logger, mag_times=mag_times)
                        threshold_value = None
                    else:
                        with phases.phase("find_particle", "高倍找粒子并放大"):
                            threshold_value = fm.find_particle_dynamic_magnification(
                                collector_=collector,
                                logger=logger,
                                use_abcc=bool(ctx.config.default("particle_use_abcc", False)),
                            )

                    should_focus = (
                        (capture_index == 0 and len(mag_list) == 1)
                        or len(mag_list) > 1
                        or threshold_value is not None
                    )
                    if should_focus:
                        with phases.phase("aperture_align", "光阑对准"):
                            fm.alignment(collector_=collector, beam_align=False, aperture_align=True, stig_corr_x="", stig_corr_y="")
                        with phases.phase("focus_particle", "对焦", threshold_value=threshold_value):
                            scroll_cnt = fm.focus_particle(
                                collector_=collector,
                                logger=logger,
                                threshold_value_=threshold_value,
                                use_abcc=bool(ctx.config.default("focus_use_abcc", False)),
                                required_consecutive=int(ctx.config.default("focus_required_consecutive", 1)),
                                phase_logger=phases,
                            )
                        if bool(ctx.config.default("post_focus_param_enable", False)):
                            with phases.phase(
                                "post_focus_param_tune",
                                "调焦后参数推荐与应用",
                                detector=current_detector,
                                scan_speed=current_scan_speed,
                            ):
                                current_detector, current_scan_speed = fm.recommend_post_focus_params(
                                    collector_=collector,
                                    logger=logger,
                                    detector=current_detector,
                                    scan_speed=current_scan_speed,
                                )
                        curr_mouse = "FOCUS"
                    else:
                        logger.info("[PHASE SKIP] focus_particle | should_focus=False")

                    with phases.phase("capture_particle", "拍摄", scroll_cnt=scroll_cnt):
                        pixel_scale = fm.capture_particle(
                            collector_=collector,
                            scroll_cnt_=scroll_cnt,
                            logger=logger,
                            need_set_dir=bool(ctx.config.default("capture_need_set_dir", False)),
                        )
                    with phases.phase("measure_diameter", "粒径测量", pixel_scale=pixel_scale):
                        diameters.extend(
                            fm.get_particles_diameter(
                                collector_=collector,
                                crop_region=self._dynamic_sem_crop(initial_screenshot),
                                suggest_range=list(ctx.config.default("diameter_suggest_range", [2, 70])),
                                pixel_scale=pixel_scale,
                                output_dir=str(Path(ctx.run_dir) / "artifacts" / "diameters"),
                                logger=logger,
                                use_close=bool(ctx.config.default("diameter_use_close", False)),
                                use_watershed=bool(ctx.config.default("diameter_use_watershed", True)),
                                mag_times=mag_times,
                            )
                        )
                    with phases.phase("run_or_freeze", "切回 MOUSE / Running"):
                        fm.run_or_freeze(
                            collector_=collector,
                            curr_mouse=curr_mouse,
                            status_to="running",
                            need_unexpand=mag_times == mag_list[-1],
                        )
                    curr_mouse = "MOUSE"

        ctx.state.patch({"diameter_count": len(diameters)})
        return diameters

    def _measure(self, ctx, logger: logging.Logger, diameters: list[float]) -> Any:
        if not diameters:
            ctx.log("no_diameters_to_measure")
            return {}

        import su8600.function_modules as fm

        save_dir = Path(ctx.run_dir) / "artifacts" / "particle_statistics"
        save_dir.mkdir(parents=True, exist_ok=True)
        try:
            from matplotlib import pyplot as plt

            plt.show = lambda *args, **kwargs: None
        except Exception:
            pass
        return fm.measure_and_statis(diameters, logger=logger, save_dir=str(save_dir))

    @staticmethod
    def _configure_sem_region(screenshot) -> None:
        import su8600.function_modules as fm

        fm.SEM_IMAGE_REGION = (5 / screenshot.width, 134 / screenshot.height, 1280 / screenshot.width, 980 / screenshot.height)

    @staticmethod
    def _dynamic_sem_crop(screenshot) -> tuple[float, float, float, float]:
        return (5 / screenshot.width, 134 / screenshot.height, 1222 / screenshot.width, 980 / screenshot.height)

    @staticmethod
    def _mag_list(value: Any) -> list[int]:
        if isinstance(value, str):
            return [0 if part.strip().lower() == "auto" else int(float(part.strip())) for part in value.split(",") if part.strip()]
        return [0 if str(item).lower() == "auto" else int(item) for item in value]

    @staticmethod
    def _logger(ctx) -> logging.Logger:
        logger = logging.getLogger(f"su8600_workflow.{ctx.run_id}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        log_path = Path(ctx.run_dir) / "workflow.log"
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.addHandler(logging.StreamHandler())
        return logger

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if hasattr(value, "to_dict"):
            value = value.to_dict()
        if isinstance(value, dict):
            return {str(k): Su8600PowderWorkflow._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [Su8600PowderWorkflow._jsonable(v) for v in value]
        if hasattr(value, "item"):
            return value.item()
        return value
