from __future__ import annotations

from pathlib import Path
from typing import Any
import threading
from pynput import keyboard

from workflow_lib.ui_action_agent import UIActionAgent

stop_event = threading.Event()

def listen_esc_key():
    with keyboard.Listener(
        on_press=lambda key: stop_event.set() if key == keyboard.Key.esc else None
    ) as listener:
        listener.join()

def check_stop_flag():
    if stop_event.is_set():
        raise KeyboardInterrupt("ESC pressed")


class LegacyCollectorAdapter:
    """Adapter from the old TrajectoryCollector API to AuraID2 WorkflowContext.

    The original LabCUA scripts call `get_observation`, `execute_action`, and
    read `last_screenshot`. This shim keeps those helpers usable while routing
    desktop side effects through `ctx.gui` so the SDK can trace each action.
    """

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.last_screenshot = None
        self.trajectory_dir = str(Path(ctx.run_dir))
        self.esc_listener_thread = threading.Thread(target=listen_esc_key, daemon=True)
        self.esc_listener_thread.start()
        self._cua_agent = UIActionAgent.from_ctx(ctx)

    def get_observation(self):
        obs = self.ctx.gui.screenshot()
        image = self.ctx.gui.open_image(obs.screenshot_path)
        self.last_screenshot = image
        return image

    def end_collect(self) -> None:
        self.ctx.trace.event("legacy.collector.end", outputs={"trajectory_dir": self.trajectory_dir})

    def execute_action(
        self,
        action: str,
        x: float | None = None,
        y: float | None = None,
        content: str = "",
        step_instruction: str = "",
        clicks: int = 1,
        button: str = "left",
        start_x: float | None = None,
        start_y: float | None = None,
        end_x: float | None = None,
        end_y: float | None = None,
        duration: float = 1.0,
        **_: Any,
    ) -> bool:
        check_stop_flag()
        name = step_instruction or action
        clean_content = self._clean_content(content)

        if action == "wait":
            self.ctx.gui.wait(float(clean_content or 1.0), name=name)
            self._refresh_observation()
            return True
        if action in {"click", "rightClick"}:
            if x is None or y is None:
                raise ValueError(f"{action} requires x/y")
            click_button = "right" if action == "rightClick" else button
            self._execute_pointer_action(
                expected_action="click",
                x=float(x),
                y=float(y),
                button=click_button,
                step_instruction=step_instruction or name,
                trace_name=name,
            )
            return True
        if action == "doubleClick":
            if x is None or y is None:
                raise ValueError("doubleClick requires x/y")
            self._execute_pointer_action(
                expected_action="double_click",
                x=float(x),
                y=float(y),
                button=button,
                step_instruction=step_instruction or name,
                trace_name=name,
            )
            return True
        if action == "moveTo":
            if x is None or y is None:
                raise ValueError("moveTo requires x/y")
            self.ctx.gui.move(x, y, name=name)
            return True
        if action == "scroll":
            if x is None or y is None:
                raise ValueError("scroll requires x/y")
            scroll_clicks = int(float(clean_content)) if clean_content else clicks
            self.ctx.gui.scroll(x, y, scroll_clicks, name=name)
            return True
        if action == "dragTo":
            if start_x is None or start_y is None or end_x is None or end_y is None:
                raise ValueError("dragTo requires start/end coordinates")
            self.ctx.gui.drag(
                start={"space": "screen_norm", "x": start_x, "y": start_y},
                end={"space": "screen_norm", "x": end_x, "y": end_y},
                button=button,
                duration=duration,
                name=name,
            )
            return True
        if action == "press":
            self.ctx.gui.action({"type": "press", "key": clean_content, "presses": clicks}, name=name)
            return True
        if action == "hotkey":
            keys = [part.strip() for part in clean_content.split("+") if part.strip()]
            self.ctx.gui.action({"type": "hotkey", "keys": keys}, name=name)
            return True
        if action == "write":
            self.ctx.gui.action({"type": "type_text", "text": clean_content}, name=name)
            return True
        raise ValueError(f"Unsupported legacy action: {action}")

    def _execute_pointer_action(
        self,
        *,
        expected_action: str,
        x: float,
        y: float,
        button: str,
        step_instruction: str,
        trace_name: str,
    ) -> None:
        with self.ctx.trace.span(
            "ui_propose_action",
            {
                "step_instruction": step_instruction,
                "mode": self._cua_agent.mode,
                "action": expected_action,
                "legacy_hint_x": x,
                "legacy_hint_y": y,
            },
        ):
            result = self._cua_agent.propose_legacy(
                step_instruction,
                expected_action,
                hint_x=x,
                hint_y=y,
                button=button,
            )
            self.ctx.trace.event(
                "ui.action_proposal",
                name=trace_name,
                outputs={
                    "action": result.action_type,
                    "step_instruction": step_instruction,
                    "x": result.x,
                    "y": result.y,
                    "source": result.source,
                    "confidence": result.confidence,
                    "reason": result.reason,
                    "legacy_hint_x": x,
                    "legacy_hint_y": y,
                },
            )
            self.ctx.state.patch(
                {
                    "ui_action_agent": {
                        trace_name: {
                            "action": result.action_type,
                            "x": result.x,
                            "y": result.y,
                            "source": result.source,
                            "confidence": result.confidence,
                        }
                    }
                }
            )

        if result.action_type == "double_click":
            self.ctx.gui.double_click(result.x, result.y, button=result.button, name=trace_name)
            return
        if expected_action == "click" or result.action_type == "click":
            self.ctx.gui.click(result.x, result.y, button=result.button, name=trace_name)
            return
        self.ctx.gui.action(result.to_gui_action(), name=trace_name)

    def _refresh_observation(self) -> None:
        obs = self.ctx.gui.screenshot()
        self.last_screenshot = self.ctx.gui.open_image(obs.screenshot_path)

    @staticmethod
    def _clean_content(content: Any) -> str:
        value = str(content)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            return value[1:-1]
        return value
