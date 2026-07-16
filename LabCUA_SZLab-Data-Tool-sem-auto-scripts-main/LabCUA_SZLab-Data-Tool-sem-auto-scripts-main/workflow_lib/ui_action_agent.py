from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


@dataclass(frozen=True)
class ProposedAction:
    action_type: str
    target_control: str
    x: float
    y: float
    source: str
    confidence: float | None = None
    reason: str | None = None
    button: str = "left"
    clicks: int = 1
    duration: float = 1.0

    def to_gui_action(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.action_type,
            "at": {"space": "screen_norm", "x": self.x, "y": self.y},
            "button": self.button,
            "clicks": self.clicks,
        }
        if self.duration:
            payload["duration"] = self.duration
        return payload


class UIActionAgent:
    """Bounded click proposal client for legacy LabCUA scripts."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        self.config = self._config_block()
        self.mode = str(self._get("mode", "hybrid")).lower()
        self.provider = str(self._get("provider", "cua_service")).lower()
        self.model = str(self._get("model", "bytedance-seed/seed-2.0-mini"))
        self.endpoint = str(self._get("endpoint", "http://127.0.0.1:8770/v1/action"))
        self.fallback_enabled = bool(self._get("fallback", True))
        self.min_confidence = float(self._get("min_confidence", 0.65))
        self.timeout_s = float(self._get("timeout_s", 30.0))
        self.temperature = float(self._get("temperature", 0.0))
        self.max_tokens = int(self._get("max_tokens", 512))
        self.legacy_hint_radius = float(self._get("legacy_hint_radius", 0.03))
        self.console_log = bool(self._get("console_log", True))

    @classmethod
    def from_ctx(cls, ctx) -> "UIActionAgent":
        return cls(ctx)

    def propose_legacy(
        self,
        step_instruction: str,
        expected_action: str,
        *,
        hint_x: float,
        hint_y: float,
        button: str = "left",
    ) -> ProposedAction:
        if self.mode in {"fixed", "coords", "coordinate"}:
            return self._legacy_coords_action(
                step_instruction,
                expected_action,
                hint_x=hint_x,
                hint_y=hint_y,
                button=button,
                source="fixed",
                reason="cua_agent.mode=fixed",
            )

        try:
            if self.provider in {"openrouter", "openai"}:
                result = self._propose_openrouter(
                    step_instruction,
                    expected_action,
                    hint_x=hint_x,
                    hint_y=hint_y,
                    button=button,
                )
            else:
                result = self._propose_cua_service(
                    step_instruction,
                    expected_action,
                    hint_x=hint_x,
                    hint_y=hint_y,
                    button=button,
                )
            if result is not None:
                return result
        except Exception as exc:
            self._log(
                "CUA request failed",
                step=step_instruction,
                action=expected_action,
                error=str(exc),
            )
            if not self.fallback_enabled:
                raise

        if not self.fallback_enabled:
            raise RuntimeError(
                f"CUA action proposal failed for step={step_instruction!r} and fallback is disabled"
            )

        self._log(
            "CUA fallback to legacy coordinates",
            step=step_instruction,
            action=expected_action,
            source="legacy_coords_fallback",
            x=hint_x,
            y=hint_y,
        )
        return self._legacy_coords_action(
            step_instruction,
            expected_action,
            hint_x=hint_x,
            hint_y=hint_y,
            button=button,
            source="legacy_coords_fallback",
            reason="cua_unavailable_or_low_confidence",
        )

    def _legacy_coords_action(
        self,
        step_instruction: str,
        expected_action: str,
        *,
        hint_x: float,
        hint_y: float,
        button: str,
        source: str,
        reason: str,
    ) -> ProposedAction:
        action_type = "double_click" if expected_action == "double_click" else "click"
        return ProposedAction(
            action_type=action_type,
            target_control=step_instruction,
            x=float(hint_x),
            y=float(hint_y),
            source=source,
            confidence=1.0,
            reason=reason,
            button=button,
            clicks=2 if action_type == "double_click" else 1,
        )

    def _propose_openrouter(
        self,
        step_instruction: str,
        expected_action: str,
        *,
        hint_x: float,
        hint_y: float,
        button: str,
    ) -> ProposedAction | None:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required when cua_agent.provider is openrouter")

        obs = self.ctx.gui.screenshot()
        image_bytes = Path(obs.screenshot_path).read_bytes()
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        data_url = f"data:image/png;base64,{image_b64}"

        prompt = (
            "You are a GUI grounding assistant for SEM desktop automation.\n"
            f"Task step: {step_instruction}\n"
            f"Required action: {expected_action}\n"
            f"Legacy hint center (normalized 0..1): x={hint_x:.4f}, y={hint_y:.4f}\n"
            "Return strict JSON only with keys: action, x, y, confidence, reason.\n"
            "Coordinates must be normalized screen coordinates between 0 and 1."
        )

        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        req = request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        self._save_artifact(step_instruction, {"request": body, "response": raw})
        parsed = self._parse_openrouter_response(raw)
        return self._validate_proposal(
            parsed,
            step_instruction=step_instruction,
            expected_action=expected_action,
            hint_x=hint_x,
            hint_y=hint_y,
            button=button,
            source=f"openrouter:{self.model}",
        )

    def _propose_cua_service(
        self,
        step_instruction: str,
        expected_action: str,
        *,
        hint_x: float,
        hint_y: float,
        button: str,
    ) -> ProposedAction | None:
        obs = self.ctx.gui.screenshot()
        payload = {
            "step_instruction": step_instruction,
            "expected_action": expected_action,
            "hint_x": hint_x,
            "hint_y": hint_y,
            "button": button,
            "screenshot_path": obs.screenshot_path,
        }
        image_bytes = Path(obs.screenshot_path).read_bytes()
        payload["screenshot_base64"] = base64.b64encode(image_bytes).decode("ascii")

        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("CUA_AGENT_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        self._save_artifact(step_instruction, {"request": payload, "response": raw})
        return self._validate_proposal(
            raw,
            step_instruction=step_instruction,
            expected_action=expected_action,
            hint_x=hint_x,
            hint_y=hint_y,
            button=button,
            source=f"cua_service:{self.endpoint}",
        )

    def _validate_proposal(
        self,
        response: dict[str, Any],
        *,
        step_instruction: str,
        expected_action: str,
        hint_x: float,
        hint_y: float,
        button: str,
        source: str,
    ) -> ProposedAction | None:
        action = str(response.get("action") or response.get("action_type") or expected_action).lower()
        if action in {"doubleclick", "double-click"}:
            action = "double_click"
        if action not in {"click", "double_click"}:
            action = "double_click" if expected_action == "double_click" else "click"

        try:
            x = float(response["x"])
            y = float(response["y"])
        except (KeyError, TypeError, ValueError):
            return None

        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            return None

        confidence = response.get("confidence")
        if confidence is not None and float(confidence) < self.min_confidence:
            return None

        if abs(x - hint_x) > self.legacy_hint_radius or abs(y - hint_y) > self.legacy_hint_radius:
            return None

        return ProposedAction(
            action_type=action,
            target_control=step_instruction,
            x=x,
            y=y,
            source=source,
            confidence=float(confidence) if confidence is not None else None,
            reason=response.get("reason"),
            button=button,
            clicks=2 if action == "double_click" else 1,
        )

    def _parse_openrouter_response(self, raw: dict[str, Any]) -> dict[str, Any]:
        content = raw["choices"][0]["message"]["content"]
        if isinstance(content, list):
            text_parts = [part.get("text", "") for part in content if isinstance(part, dict)]
            content = "\n".join(text_parts)
        text = str(content).strip()
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise RuntimeError(f"OpenRouter response did not contain JSON: {text[:500]}")
        return json.loads(match.group(0))

    def _config_block(self) -> dict[str, Any]:
        block = getattr(getattr(self.ctx, "config", None), "data", {}).get("cua_agent", {})
        return block if isinstance(block, dict) else {}

    def _get(self, key: str, default: Any) -> Any:
        if key in self.config:
            return self.config[key]
        return self.ctx.config.default(f"cua_agent_{key}", default)

    def _save_artifact(self, step_instruction: str, payload: dict[str, Any]) -> None:
        artifact_dir = Path(self.ctx.run_dir) / "artifacts" / "cua_actions"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^\w.-]+", "_", step_instruction)[:80] or "step"
        (artifact_dir / f"{safe_name}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _log(self, message: str, **fields: Any) -> None:
        if not self.console_log:
            return
        parts = " | ".join(f"{key}={value}" for key, value in fields.items())
        print(f"[UIActionAgent] {message} | {parts}")
