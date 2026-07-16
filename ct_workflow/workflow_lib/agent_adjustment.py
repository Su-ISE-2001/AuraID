from __future__ import annotations

import logging
import copy
from types import SimpleNamespace
from typing import Any, Callable

from workflow_lib.qwen_vision_agent import ADJUSTMENT_SCHEMA, agent_enabled, get_collector_agent
from workflow_lib.step_size_policy import build_coarse_to_fine_hint, coerce_adjustment_decision

logger = logging.getLogger(__name__)

FIXTURE_AS_SAMPLE_PATTERNS = (
    "胶水区域",
    "白色热熔胶中心",
    "白色热熔胶的中心",
    "透明热熔胶中心",
    "热熔胶中心",
    "白色胶水中心",
    "白色胶块中心",
    "透明胶中心",
    "半透明胶中心",
    "胶状区域中心",
    "夹具中心",
    "white hot melt glue",
    "hot melt glue",
    "white glue",
    "transparent glue",
    "固定带区域",
)

REAL_SAMPLE_MARKERS = (
    "黑色",
    "深色",
    "暗色",
    "真实样品",
    "样品主体",
    "针状",
    "棍状",
    "杆状",
    "柱状",
    "rod",
    "needle",
    "dark",
    "black",
)

IGNORE_FIXTURE_MARKERS = (
    "忽略",
    "不是样品",
    "不能作为样品",
    "不作为样品",
    "不参与判断",
    "以黑色主体为准",
    "以深色主体为准",
    "固定材料",
    "ignore",
    "not sample",
)

FIXTURE_MENTION_MARKERS = (
    "白色热熔胶",
    "透明热熔胶",
    "热熔胶",
    "白色胶水",
    "白色胶块",
    "透明胶",
    "半透明胶",
    "胶水",
    "夹具",
)

FIXTURE_AS_TARGET_MARKERS = (
    "当作样品",
    "作为样品",
    "作为中心",
    "作为对中目标",
    "以胶水为准",
    "以热熔胶为准",
    "围绕胶水",
    "围绕热熔胶",
    "中心作为样品",
    "中心作为对中",
)


def _schema_for_adjustment(inputs: dict[str, Any]) -> dict[str, Any]:
    """Return a task-aware schema so the model sees the correct step-size bounds."""
    schema = copy.deepcopy(ADJUSTMENT_SCHEMA)
    if inputs.get("task") == "adjust_source_distance":
        step_schema = schema.get("properties", {}).get("step_size")
        if isinstance(step_schema, dict):
            step_schema["minimum"] = 1
            step_schema["maximum"] = 10
            step_schema["description"] = "Source 调节只能选择 1 到 10。"
    elif inputs.get("task") == "adjust_detector_boundary":
        step_schema = schema.get("properties", {}).get("step_size")
        if isinstance(step_schema, dict):
            step_schema["minimum"] = 5
            step_schema["maximum"] = 100
            step_schema["description"] = "Detector 调节只能选择 5 到 100；达到目标分辨率时应 proceed。"
    elif inputs.get("task") == "sample_alignment":
        step_schema = schema.get("properties", {}).get("step_size")
        if isinstance(step_schema, dict) and inputs.get("step") in {"第四步", "第五步", "第七步"}:
            step_schema["minimum"] = 0
            step_schema["maximum"] = 500
            step_schema["description"] = "粗对中 Sample X/Y/Z 在 status=adjust 时只能选择 200 到 500；达到红十字中心后应 proceed，非 adjust 可填 0 或 1。"
        required = schema.setdefault("required", [])
        for field in ("visible_target", "ignored_regions", "target_center_position", "decision_trace"):
            if field not in required:
                required.append(field)
        props = schema.setdefault("properties", {})
        props["visible_target"] = {
            "type": "string",
            "description": "描述本轮识别为真实样品的目标，应与 session_sample_profile 一致。",
        }
        props["ignored_regions"] = {
            "type": "string",
            "description": "说明本轮忽略了哪些非样品区域，例如白色热熔胶、夹具、胶块。",
        }
        props["target_center_position"] = {
            "type": "string",
            "description": "说明当前样品对中点（如圆球球心、细杆中点或主体几何中心）相对红十字中心的位置。",
        }
        props["decision_trace"] = {
            "type": "string",
            "description": "简短可见调试推理：目标识别 -> 相对红十字中心位置 -> 方向/步长原因。",
        }
    return schema


def _reject_fixture_as_sample_decision(decision: Any, inputs: dict[str, Any]) -> Any:
    """Reject model decisions that explicitly treat glue/fixture as the sample."""
    if inputs.get("task") != "sample_alignment":
        return decision
    reason = str(getattr(decision, "reason", "") or "")
    fixture_mentioned = any(pattern in reason for pattern in FIXTURE_MENTION_MARKERS)
    explicit_bad_pattern = any(pattern in reason for pattern in FIXTURE_AS_SAMPLE_PATTERNS)
    explicit_fixture_target = fixture_mentioned and any(
        marker in reason for marker in FIXTURE_AS_TARGET_MARKERS
    )
    if not explicit_bad_pattern and not explicit_fixture_target:
        return decision
    if (
        any(marker in reason for marker in IGNORE_FIXTURE_MARKERS)
        and any(marker in reason for marker in REAL_SAMPLE_MARKERS)
    ):
        return decision
    patched_reason = (
        f"{reason} | 已拦截：模型把热熔胶、胶水或夹具区域当作样品中心，"
        "该判断违反样品定义。本轮不移动，请重新根据真实样品主体判断。"
    )
    logger.warning(f"[Agent对中] 拦截无效模型判断: {patched_reason}")
    return SimpleNamespace(
        status="wait",
        direction="none",
        step_size=1,
        click_count=0,
        proceed_to_next_step=False,
        reason=patched_reason,
        confidence=min(float(getattr(decision, "confidence", 0.0) or 0.0), 0.2),
    )


def _format_step_size(step_size: float | int | str) -> str:
    value = float(step_size)
    if value == int(value):
        return str(int(value))
    return str(value)


def set_axis_step_size(
    collector_: Any,
    input_xy: tuple[float, float],
    step_size: float | int | str,
    desc: str,
    cache_attr: str,
) -> str:
    """在指定 step size 输入框写入模型给出的 step size。"""
    step_text = _format_step_size(step_size)
    last_step_size = getattr(collector_, cache_attr, None)
    if last_step_size == step_text:
        logger.info(f"[Agent调节] {desc}: step size 仍为 {step_text}，跳过输入")
        return step_text

    collector_.execute_action(
        action="click",
        x=input_xy[0],
        y=input_xy[1],
        step_instruction=f"{desc}：点击当前轴的 step size 输入框",
    )
    collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction=f"{desc}：全选 step size")
    collector_.execute_action(action="press", content='"backspace"', step_instruction=f"{desc}：清空 step size")
    for ch in step_text:
        collector_.execute_action(action="press", content=f'"{ch}"', step_instruction=f"{desc}：输入 step size {ch}")
    collector_.execute_action(action="press", content='"enter"', step_instruction=f"{desc}：确认 step size")
    setattr(collector_, cache_attr, step_text)
    logger.info(f"[Agent调节] {desc}: step size -> {step_text}")
    return step_text


def apply_detector_move(
    collector_: Any,
    direction: str,
    step_size: float | int | str,
    click_count: int,
    desc: str,
    *,
    step_size_input: tuple[float, float],
    btn_left: tuple[float, float],
    btn_right: tuple[float, float],
) -> None:
    if direction not in ("left", "right") or click_count <= 0:
        return
    set_axis_step_size(
        collector_,
        step_size_input,
        step_size,
        f"{desc}：设置 detector step size",
        "_last_detector_step_size",
    )
    btn_pos = btn_right if direction == "right" else btn_left
    btn_tip = "右移" if direction == "right" else "左移"
    for idx in range(click_count):
        collector_.execute_action(
            action="click",
            x=btn_pos[0],
            y=btn_pos[1],
            step_instruction=f"{desc}：detector {btn_tip} {idx + 1}/{click_count}",
        )


def apply_source_move(
    collector_: Any,
    direction: str,
    step_size: float | int | str,
    click_count: int,
    desc: str,
    *,
    step_size_input: tuple[float, float],
    btn_right: tuple[float, float],
    wait_fn: Callable[[], None] | None = None,
) -> None:
    if direction != "right" or click_count <= 0:
        return
    set_axis_step_size(
        collector_,
        step_size_input,
        step_size,
        f"{desc}：设置 Source step size",
        "_last_source_step_size",
    )
    for idx in range(click_count):
        collector_.execute_action(
            action="click",
            x=btn_right[0],
            y=btn_right[1],
            step_instruction=f"{desc}：Source 右移 {idx + 1}/{click_count}",
        )
        if wait_fn is not None:
            wait_fn()


def apply_alignment_move(
    collector_: Any,
    direction: str,
    step_size: float | int | str,
    click_count: int,
    desc: str,
    *,
    step_size_input: tuple[float, float],
    btn_up: tuple[float, float] | None = None,
    btn_down: tuple[float, float] | None = None,
    btn_left: tuple[float, float] | None = None,
    btn_right: tuple[float, float] | None = None,
    cache_attr: str,
) -> None:
    """Sample 轴对中：写入 step size 后按方向点击移动按钮。"""
    if direction not in ("left", "right", "up", "down") or click_count <= 0:
        return
    if step_size_input != (0.0, 0.0):
        set_axis_step_size(
            collector_,
            step_size_input,
            step_size,
            f"{desc}：设置 step size",
            cache_attr,
        )
    btn_map = {
        "up": btn_up,
        "down": btn_down,
        "left": btn_left,
        "right": btn_right,
    }
    btn_pos = btn_map.get(direction)
    if btn_pos is None or btn_pos == (0.0, 0.0):
        raise RuntimeError(f"[Agent对中] {desc} 缺少方向 {direction} 的移动按钮坐标")
    tip = {"up": "上移", "down": "下移", "left": "左移", "right": "右移"}[direction]
    for idx in range(click_count):
        collector_.execute_action(
            action="click",
            x=btn_pos[0],
            y=btn_pos[1],
            step_instruction=f"{desc}：{tip} {idx + 1}/{click_count}",
        )


def run_agent_adjustment_loop(
    collector_: Any,
    *,
    task_name: str,
    prompt: str,
    max_iterations: int | None,
    build_inputs: Callable[[int, Any], dict[str, Any]],
    get_screenshot: Callable[[], Any],
    apply_decision: Callable[[Any, Any], None],
    wait_after_apply: Callable[[], None] | None = None,
    on_proceed: Callable[[Any], bool] | None = None,
) -> None:
    """
    通用 Agent 调节闭环：截图 → 模型决策 → 执行 adjust → 直到 proceed/abort。
    on_proceed(decision) 可追加本地校验；返回 False 则继续循环。
    """
    if not agent_enabled():
        raise RuntimeError("Agent 未启用，无法进入模型调节模式")

    agent = get_collector_agent(collector_)
    last_decision = None

    iteration = 0
    while max_iterations is None or iteration <= max_iterations:
        iteration += 1
        screenshot = get_screenshot()
        inputs = build_inputs(iteration, screenshot)
        inputs["coarse_to_fine"] = build_coarse_to_fine_hint(inputs)
        decision = agent.perceive(
            name=f"{task_name}_iter{iteration}",
            prompt=prompt,
            images=[screenshot],
            inputs=inputs,
            schema=_schema_for_adjustment(inputs),
        )
        raw_status = getattr(decision, "status", None)
        raw_direction = getattr(decision, "direction", None)
        raw_step = getattr(decision, "step_size", None)
        raw_clicks = getattr(decision, "click_count", None)
        raw_proceed = getattr(decision, "proceed_to_next_step", None)
        raw_reason = getattr(decision, "reason", "")
        decision = coerce_adjustment_decision(decision, inputs)
        decision = _reject_fixture_as_sample_decision(decision, inputs)
        last_decision = decision
        logger.info(
            f"[Agent调节][{task_name}] 第 {iteration} 轮模型原始输出: "
            f"status={raw_status}, direction={raw_direction}, step_size={raw_step}, "
            f"clicks={raw_clicks}, proceed={raw_proceed}, reason={raw_reason}"
        )
        if inputs.get("task") == "sample_alignment":
            logger.info(
                f"[Agent对中调试][{task_name}] 第 {iteration} 轮: "
                f"visible_target={getattr(decision, 'visible_target', '')}; "
                f"ignored_regions={getattr(decision, 'ignored_regions', '')}; "
                f"target_center_position={getattr(decision, 'target_center_position', '')}; "
                f"decision_trace={getattr(decision, 'decision_trace', '')}"
            )
        logger.info(
            f"[Agent调节][{task_name}] 第 {iteration} 轮: "
            f"status={decision.status}, direction={decision.direction}, "
            f"step_size={decision.step_size} (agent={raw_step}), "
            f"clicks={decision.click_count} (agent={raw_clicks}), "
            f"error={inputs['coarse_to_fine']['error_score']}, "
            f"proceed={decision.proceed_to_next_step}, reason={decision.reason}"
        )

        if decision.status == "abort":
            raise RuntimeError(f"[Agent调节][{task_name}] 模型中止: {decision.reason}")

        if decision.status == "wait":
            if wait_after_apply is not None:
                wait_after_apply()
            continue

        if decision.status == "proceed" or decision.proceed_to_next_step:
            if on_proceed is None or on_proceed(decision):
                logger.info(f"[Agent调节][{task_name}] 模型判定可进入下一步: {decision.reason}")
                return

        if decision.status == "adjust":
            apply_decision(decision, screenshot)
            if wait_after_apply is not None:
                wait_after_apply()
            continue

        if wait_after_apply is not None:
            wait_after_apply()

    reason = getattr(last_decision, "reason", "unknown")
    raise RuntimeError(
        f"[Agent调节][{task_name}] 达到最大迭代 {max_iterations} 仍未完成，最后决策: {reason}"
    )
