from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any


def _parse_ladder() -> tuple[int, ...]:
    raw = os.getenv("AURAID2_STEP_SIZE_LADDER", "100,50,20,10,5,1")
    parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return tuple(parts or [100, 50, 20, 10, 5, 1])


def _parse_source_ladder() -> tuple[int, ...]:
    raw = os.getenv("AURAID2_SOURCE_STEP_SIZE_LADDER", "10,5,2,1")
    parts = [int(x.strip()) for x in raw.split(",") if x.strip()]
    return tuple(x for x in parts if 1 <= x <= 10) or (10, 5, 2, 1)


STEP_SIZE_LADDER = _parse_ladder()
SOURCE_STEP_SIZE_LADDER = _parse_source_ladder()
COARSE_ALIGNMENT_STEPS = {"第四步", "第五步", "第七步"}
# 每轮强制只点击 1 次；Agent 仍负责 direction / step_size / proceed。
MAX_CLICKS_PER_ROUND = 1


def _is_coarse_sample_alignment(inputs: dict[str, Any]) -> bool:
    return inputs.get("task") == "sample_alignment" and inputs.get("step") in COARSE_ALIGNMENT_STEPS


def estimate_error_score(inputs: dict[str, Any]) -> float:
    """
    0 = 已达标，越大表示离目标越远。
    用于生成一个温和的 step size 参考；最终仍由模型根据截图和读数决定。
    """
    task = inputs.get("task", "")

    if task == "adjust_pixel_size":
        current = inputs.get("current_um")
        target = inputs.get("target_um")
        tolerance = float(inputs.get("tolerance_um", 0.1) or 0.1)
        if current is None or target is None:
            return 0.55
        delta = abs(float(current) - float(target))
        scale = max(tolerance * 8, abs(float(target)) * 0.05, 1.0)
        return min(1.0, delta / scale)

    if task == "adjust_detector_boundary":
        if inputs.get("resolution_satisfied"):
            return 0.0
        metrics = inputs.get("metrics") or {}
        if metrics.get("ok"):
            return 0.0
        width = float(metrics.get("width_ratio", 0.5))
        lo = float(inputs.get("min_width_ratio", 0.3))
        hi = float(inputs.get("max_width_ratio", 0.8))
        if width < lo:
            return min(1.0, (lo - width) / max(lo, 0.05))
        if width > hi:
            return min(1.0, (width - hi) / max(1.0 - hi, 0.05))
        return 0.25

    if task == "adjust_source_distance":
        current = inputs.get("current_mm")
        target = float(inputs.get("target_mm", -20.0))
        if current is None:
            return 0.5
        delta = abs(float(current) - target)
        return min(1.0, delta / 10.0)

    if task == "sample_alignment":
        hint = inputs.get("cv_hint") or {}
        if hint.get("aligned"):
            return 0.0
        if hint.get("trust_level") == "low" or "glue" in str(hint.get("warning", "")).lower():
            # Tape/glue can bias the local CV offset badly. Keep the hint gentle so
            # the model is not nudged into large repeated moves from a bad target.
            return 0.25
        px = hint.get("move_amount_px")
        tolerance = float(inputs.get("tolerance_px", 16.0) or 16.0)
        scale = max(tolerance * 4, 80.0)
        if px is None:
            side = hint.get("side") or hint.get("sample_side")
            return 0.45 if side not in (None, "aligned") else 0.25
        return min(1.0, float(px) / scale)

    return 0.4


def pick_step_size(error_score: float, ladder: tuple[int, ...] | None = None) -> int:
    """按误差分档选择 step size，远目标用大步，近目标用小步。"""
    steps = ladder or STEP_SIZE_LADDER
    if not steps:
        return 1
    if error_score <= 0.0:
        return steps[-1]
    thresholds = [0.65, 0.40, 0.20, 0.08]
    for idx, threshold in enumerate(thresholds):
        if error_score >= threshold and idx < len(steps):
            return steps[idx]
    return steps[-1]


def pick_click_count(_error_score: float, _step_size: int) -> int:
    """每轮固定只点击 1 次，禁止连点；下一步等界面稳定后再决策。"""
    return 1


def build_coarse_to_fine_hint(inputs: dict[str, Any]) -> dict[str, Any]:
    error = estimate_error_score(inputs)
    task = inputs.get("task", "")
    if task == "adjust_source_distance":
        ladder = SOURCE_STEP_SIZE_LADDER
    elif task == "adjust_detector_boundary":
        ladder = (100, 50, 20, 10, 5)
    elif _is_coarse_sample_alignment(inputs):
        ladder = (500, 300, 200)
    else:
        ladder = STEP_SIZE_LADDER
    step = pick_step_size(error, ladder)
    clicks = pick_click_count(error, step)
    if task == "adjust_source_distance":
        policy = "Source 调节 step_size 只能在 1-10 内选择；不允许大于 10；模型每轮根据 current_mm 与 target_mm 自行决定；每轮 click_count 强制为 1"
    elif task == "adjust_detector_boundary":
        policy = "Detector 调节 step_size 只能在 5-100 内选择；如果 current_pixel_size_um 已达到 target_resolution_um，应立即 proceed；每轮 click_count 强制为 1"
    elif _is_coarse_sample_alignment(inputs):
        policy = "粗对中 Sample X/Y/Z 调节 step_size 只能在 200-500 内选择；这是粗对中阶段，可以更大胆，不要过度保守；每轮 click_count 强制为 1"
    else:
        policy = "推荐值仅供参考，不是固定区间；模型应根据截图、读数和安全距离自行决定 step_size；每轮 click_count 强制为 1"
    return {
        "error_score": round(error, 4),
        "recommended_step_size": step,
        "recommended_click_count": clicks,
        "max_clicks_per_round": MAX_CLICKS_PER_ROUND,
        "step_size_ladder": list(ladder),
        "policy": policy,
    }


def coerce_adjustment_decision(decision: Any, inputs: dict[str, Any]) -> Any:
    """
    默认尊重模型的 direction / step_size / click_count / proceed 决策。
    本函数只做安全边界裁剪，避免无效步长或连点过多；不再用策略覆盖模型步长。
    """
    if (
        inputs.get("task") == "sample_alignment"
        and inputs.get("step") == "第四步"
        and (inputs.get("cv_hint") or {}).get("alignment_center_mode") == "ball_top"
    ):
        hint = inputs.get("cv_hint") or {}
        forced_direction = hint.get("suggested_button_direction")
        if hint.get("detected") and not hint.get("aligned") and forced_direction in {"up", "down"}:
            model_status = getattr(decision, "status", None)
            model_direction = getattr(decision, "direction", "none")
            if model_status != "adjust" or model_direction != forced_direction:
                recommended = (inputs.get("coarse_to_fine") or {}).get("recommended_step_size", 200)
                return SimpleNamespace(
                    status="adjust",
                    direction=forced_direction,
                    step_size=max(200, min(500, float(getattr(decision, "step_size", recommended) or recommended))),
                    click_count=1,
                    proceed_to_next_step=False,
                    reason=(
                        f"{getattr(decision, 'reason', '')} | "
                        f"球头模式安全修正：CV 检测球心未在红十字中心，"
                        f"应点击 {forced_direction}，覆盖模型 status={model_status}, direction={model_direction}"
                    ),
                    confidence=getattr(decision, "confidence", None),
                )

    if getattr(decision, "status", None) != "adjust":
        return decision

    if inputs.get("task") == "adjust_detector_boundary" and inputs.get("resolution_satisfied"):
        return SimpleNamespace(
            status="proceed",
            direction="none",
            step_size=5,
            click_count=0,
            proceed_to_next_step=True,
            reason=(
                f"{getattr(decision, 'reason', '')} | 当前 Pixel size 已达到目标分辨率，"
                "强制停止 detector 调节并进入下一步"
            ),
            confidence=getattr(decision, "confidence", None),
        )

    model_step = float(getattr(decision, "step_size", 1) or 1)
    model_clicks = int(getattr(decision, "click_count", 1) or 1)
    if inputs.get("task") == "adjust_source_distance":
        max_step = float(os.getenv("AURAID2_SOURCE_AGENT_MAX_STEP_SIZE", "10"))
        min_step = float(os.getenv("AURAID2_SOURCE_AGENT_MIN_STEP_SIZE", "1"))
    elif inputs.get("task") == "adjust_detector_boundary":
        max_step = float(os.getenv("AURAID2_DETECTOR_AGENT_MAX_STEP_SIZE", "100"))
        min_step = float(os.getenv("AURAID2_DETECTOR_AGENT_MIN_STEP_SIZE", "5"))
    elif _is_coarse_sample_alignment(inputs):
        max_step = float(os.getenv("AURAID2_COARSE_ALIGNMENT_MAX_STEP_SIZE", "500"))
        min_step = float(os.getenv("AURAID2_COARSE_ALIGNMENT_MIN_STEP_SIZE", "200"))
    else:
        max_step = float(os.getenv("AURAID2_AGENT_MAX_STEP_SIZE", "500"))
        min_step = float(os.getenv("AURAID2_AGENT_MIN_STEP_SIZE", "0.001"))
    final_step = min(max_step, max(min_step, model_step))
    final_clicks = min(MAX_CLICKS_PER_ROUND, max(0, model_clicks))
    final_direction = getattr(decision, "direction", "none")

    patches: list[str] = []
    if final_step != model_step:
        patches.append(f"step_size安全裁剪 {model_step:g}→{final_step:g}")
    if final_clicks != model_clicks:
        patches.append(f"click_count安全裁剪 {model_clicks}→{final_clicks}")

    if inputs.get("task") == "adjust_detector_boundary":
        current = inputs.get("current_pixel_size_um")
        target = inputs.get("target_resolution_um")
        tolerance = float(inputs.get("resolution_tolerance_um", 0.1) or 0.1)
        if current is not None and target is not None:
            delta = float(current) - float(target)
            if abs(delta) > tolerance:
                # Observed ZEISS Detector control convention:
                #   right -> Pixel Size decreases
                #   left  -> Pixel Size increases
                desired_direction = "right" if delta > 0 else "left"
                if final_direction != desired_direction:
                    patches.append(
                        f"detector方向按PixelSize修正 {final_direction}→{desired_direction} "
                        f"(current={float(current):g}, target={float(target):g})"
                    )
                    final_direction = desired_direction

    reason = getattr(decision, "reason", "")
    patched_reason = f"{reason} | {'; '.join(patches)}" if patches else reason

    return SimpleNamespace(
        status=decision.status,
        direction=final_direction,
        step_size=final_step,
        click_count=final_clicks,
        proceed_to_next_step=getattr(decision, "proceed_to_next_step", False),
        reason=patched_reason,
        confidence=getattr(decision, "confidence", None),
    )
