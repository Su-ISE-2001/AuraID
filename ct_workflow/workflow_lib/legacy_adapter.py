from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class LegacyCollectorAdapter:
    """Map the old trajectory collector API onto AuraID2 workflow ctx.gui."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.vision_agent = getattr(ctx, "agent", None)
        self.last_screenshot = None
        self.step_num = 0
        self.trajectory_data_per_trajectory: dict[str, Any] = {"trajectory": []}
        self.trajectory_dir = str(Path(ctx.run_dir) / "legacy_trajectory")
        Path(self.trajectory_dir).mkdir(parents=True, exist_ok=True)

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
        print(f"[workflow-gui] 执行操作: {action} - {name}")

        if action == "wait":
            wait_seconds = self._parse_wait_seconds(content, duration)
            print(f"等待 {wait_seconds} 秒")
            self.ctx.gui.wait(wait_seconds, name=name)
            self.get_observation()
            self._record(action, name, {"seconds": wait_seconds})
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
            self.get_observation()
            self._record(action, name, {"x": x, "y": y, "clicks": clicks, "button": button})
            return True

        if action == "doubleClick":
            if x is None or y is None:
                raise ValueError("doubleClick requires x/y")
            self.ctx.gui.double_click(x, y, button=button, name=name)
            self.get_observation()
            self._record(action, name, {"x": x, "y": y, "button": button})
            return True

        if action == "moveTo":
            if x is None or y is None:
                raise ValueError("moveTo requires x/y")
            self.ctx.gui.move(x, y, name=name)
            self._record(action, name, {"x": x, "y": y})
            return True

        if action == "scroll":
            if x is None or y is None:
                raise ValueError("scroll requires x/y")
            scroll_clicks = int(self._clean_key(content)) if content else clicks
            self.ctx.gui.scroll(x, y, scroll_clicks, name=name)
            self.get_observation()
            self._record(action, name, {"x": x, "y": y, "clicks": scroll_clicks})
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
            self.get_observation()
            self._record(
                action,
                name,
                {"start_x": start_x, "start_y": start_y, "end_x": end_x, "end_y": end_y},
            )
            return True

        if action == "press":
            keys = self._parse_hotkey(content)
            if len(keys) > 1:
                self.ctx.gui.action({"type": "hotkey", "keys": keys}, name=name)
            else:
                self.ctx.gui.action({"type": "press", "key": keys[0], "presses": clicks}, name=name)
            self._record(action, name, {"content": content, "keys": keys})
            return True

        if action == "hotkey":
            keys = self._parse_hotkey(content)
            self.ctx.gui.action({"type": "hotkey", "keys": keys}, name=name)
            self._record(action, name, {"keys": keys})
            return True

        if action == "write":
            self.ctx.gui.action({"type": "type_text", "text": self._clean_key(content)}, name=name)
            self._record(action, name, {"text": self._clean_key(content)})
            return True

        if action in {"success", "fail"}:
            self._record(action, name, {})
            return True

        raise ValueError(f"Unsupported legacy action: {action}")

    def end_collect(self) -> bool:
        try:
            path = Path(self.trajectory_dir) / "trajectory.json"
            path.write_text(
                json.dumps(self.trajectory_data_per_trajectory, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"轨迹已保存: {path}")
            print(f"轨迹采集完成，共 {self.step_num} 个步骤")
            return True
        except Exception as exc:
            print(f"结束采集失败：{exc}")
            return False

    def _record(self, action: str, name: str, parameters: dict[str, Any]) -> None:
        self.step_num += 1
        self.trajectory_data_per_trajectory["trajectory"].append(
            {
                "step": self.step_num,
                "instruction": name,
                "action": [{"name": action, "parameters": parameters}],
                "timestamp": time.time(),
            }
        )

    @staticmethod
    def _parse_wait_seconds(content: str, duration: float) -> float:
        if content:
            try:
                return float(str(content).strip('"'))
            except ValueError:
                pass
        return float(duration if duration is not None else 1.0)

    @staticmethod
    def _clean_key(content: str) -> str:
        value = str(content or "").strip()
        value = value.replace('"', "").replace("'", "").strip()
        return value

    @classmethod
    def _parse_hotkey(cls, content: str) -> list[str]:
        cleaned = cls._clean_key(content)
        if "+" in cleaned:
            return [part.strip().lower() for part in cleaned.split("+") if part.strip()]
        key_map = {
            "return": "enter",
            "esc": "escape",
            "del": "delete",
            " ": "space",
        }
        return [key_map.get(cleaned.lower(), cleaned)]
