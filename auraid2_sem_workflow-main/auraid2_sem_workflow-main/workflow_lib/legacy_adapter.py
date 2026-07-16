from __future__ import annotations

from typing import Any


class LegacyCollectorAdapter:
    """Compatibility shim for old LabCUA helper functions.

    Old CV/focus helpers expect a collector with `get_observation`,
    `execute_action`, and `last_screenshot`. This adapter maps those calls onto
    the AuraID2 v3 standardized `ctx.gui` API, so the old logic can be inherited
    without keeping the old trajectory collector architecture.
    """

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.last_screenshot = None

    def get_observation(self):
        obs = self.ctx.gui.screenshot()
        image = self.ctx.gui.open_image(obs.screenshot_path)
        self.last_screenshot = image
        return image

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
        name = step_instruction or action
        if action == "wait":
            self.ctx.gui.wait(float(content or 1.0), name=name)
            return True
        if action == "click":
            if x is None or y is None:
                raise ValueError("click requires x/y")
            self.ctx.gui.action(
                {
                    "type": "click",
                    "at": {"space": "screen_norm", "x": x, "y": y},
                    "button": button,
                    "clicks": clicks,
                },
                name=name,
            )
            return True
        if action == "doubleClick":
            if x is None or y is None:
                raise ValueError("doubleClick requires x/y")
            self.ctx.gui.double_click(x, y, button=button, name=name)
            return True
        if action == "moveTo":
            if x is None or y is None:
                raise ValueError("moveTo requires x/y")
            self.ctx.gui.move(x, y, name=name)
            return True
        if action == "scroll":
            if x is None or y is None:
                raise ValueError("scroll requires x/y")
            scroll_clicks = int(content) if content else clicks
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
            self.ctx.gui.action({"type": "press", "key": content, "presses": clicks}, name=name)
            return True
        if action == "hotkey":
            keys = [part.strip() for part in content.split("+") if part.strip()]
            self.ctx.gui.action({"type": "hotkey", "keys": keys}, name=name)
            return True
        if action == "write":
            self.ctx.gui.action({"type": "type_text", "text": content}, name=name)
            return True
        raise ValueError(f"Unsupported legacy action: {action}")
