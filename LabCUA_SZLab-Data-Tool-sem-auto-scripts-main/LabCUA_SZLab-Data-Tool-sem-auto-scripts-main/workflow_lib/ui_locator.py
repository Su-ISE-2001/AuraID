from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


@dataclass(frozen=True)
class LocateResult:
    x: float
    y: float
    source: str
    confidence: float | None = None
    reason: str | None = None


class UILocator:
    """Resolve UI control click points via GUIAgent, with fixed-rect fallback."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.mode = str(self._default("ui_locator_mode", "hybrid")).lower()
        self.endpoint = str(self._default("ui_locator_endpoint", "http://127.0.0.1:8766/v1/locate"))
        self.fallback_to_fixed = bool(self._default("ui_locator_fallback", True))
        self.min_confidence = float(self._default("ui_locator_min_confidence", 0.5))
        self.timeout_s = float(self._default("ui_locator_timeout_s", 30.0))

    @classmethod
    def from_ctx(cls, ctx) -> "UILocator":
        return cls(ctx)

    def locate(self, control_name: str) -> LocateResult:
        if self.mode in {"fixed", "coords", "coordinate"}:
            return self._locate_fixed(control_name)

        if self.mode in {"gui_agent", "agent", "hybrid"}:
            agent_result = self._locate_with_gui_agent(control_name)
            if agent_result is not None:
                return agent_result
            if self.fallback_to_fixed:
                fixed = self._locate_fixed(control_name)
                return LocateResult(
                    x=fixed.x,
                    y=fixed.y,
                    source="fixed_fallback",
                    confidence=fixed.confidence,
                    reason="gui_agent_unavailable",
                )
            raise RuntimeError(f"GUIAgent failed to locate control: {control_name}")

        raise ValueError(f"Unsupported ui_locator_mode: {self.mode}")

    def _default(self, key: str, default: Any) -> Any:
        return self.ctx.config.default(key, default)

    def _locate_fixed(self, control_name: str) -> LocateResult:
        rect = self.ctx.config.control(control_name)
        x = (float(rect[0]) + float(rect[2])) / 2
        y = (float(rect[1]) + float(rect[3])) / 2
        return LocateResult(x=x, y=y, source="fixed", confidence=1.0)

    def _locate_with_gui_agent(self, control_name: str) -> LocateResult | None:
        try:
            hint_rect = self.ctx.config.control(control_name)
        except Exception:
            return None

        obs = self.ctx.gui.screenshot()
        screenshot_path = obs.screenshot_path
        payload = {
            "control_id": control_name,
            "description": control_name,
            "hint_rect": hint_rect,
            "screenshot_path": screenshot_path,
        }

        try:
            response = self._post_json(self.endpoint, payload, screenshot_path=screenshot_path)
        except Exception:
            return None

        if not response.get("found", True):
            return None

        confidence = response.get("confidence")
        if confidence is not None and float(confidence) < self.min_confidence:
            return None

        x = float(response["x"])
        y = float(response["y"])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None

        return LocateResult(
            x=x,
            y=y,
            source="gui_agent",
            confidence=float(confidence) if confidence is not None else None,
            reason=response.get("reason"),
        )

    def _post_json(self, endpoint: str, payload: dict[str, Any], screenshot_path: str) -> dict[str, Any]:
        body: dict[str, Any] = dict(payload)
        if os.getenv("UI_LOCATOR_SEND_IMAGE_BASE64", "1") != "0":
            image_bytes = Path(screenshot_path).read_bytes()
            body["screenshot_base64"] = base64.b64encode(image_bytes).decode("ascii")

        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("GUI_AGENT_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = request.Request(endpoint, data=data, headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"GUIAgent HTTP {exc.code}: {detail}") from exc
