from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib import error, request

from PIL import Image

from workflow_lib.cluster_locate_agent import map_crop_point_to_screen, sem_crop_region


class ParticleLocateParseError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        raw_response: dict[str, Any] | None = None,
        parsed_response: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_response = raw_response or {}
        self.parsed_response = parsed_response or {}


class ParticleLocateAgent:
    """Qwen-based particle center recommendation for dynamic magnification."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        block = getattr(getattr(ctx, "config", None), "data", {}).get("particle_locate_model", {})
        self.config = block if isinstance(block, dict) else {}
        self.mode = str(self._get("mode", "disabled")).lower()
        self.provider = str(self._get("provider", "qwen_openai")).lower()
        self.endpoint = str(self._get("endpoint", "http://127.0.0.1:8784/v1/chat/completions"))
        self.model = str(self._get("model", "Qwen3.6-27B"))
        self.timeout_s = float(self._get("timeout_s", 20.0))
        self.min_confidence = float(self._get("min_confidence", 0.5))
        self.temperature = float(self._get("temperature", 0.0))
        self.max_tokens = int(self._get("max_tokens", 512))
        self.force_json_response = bool(self._get("force_json_response", True))
        self.fallback = bool(self._get("fallback", True))
        self.send_image_base64 = bool(self._get("send_image_base64", True))
        self.console_log = bool(self._get("console_log", True))
        self.reasoning_fallback_confidence = float(
            self._get("reasoning_fallback_confidence", max(self.min_confidence, 0.6))
        )
        self.default_zoom_action = str(self._get("default_zoom_action", "zoom_in")).lower()
        self.default_zoom_steps = int(self._get("default_zoom_steps", 1))
        self.max_zoom_steps_per_iter = int(self._get("max_zoom_steps_per_iter", 3))

    @classmethod
    def from_collector(cls, collector) -> "ParticleLocateAgent | None":
        ctx = getattr(collector, "ctx", None)
        if ctx is None:
            return None
        return cls(ctx)

    def is_enabled(self) -> bool:
        return self.mode not in {"disabled", "off", "none", "opencv"}

    def locate_from_screenshot(
        self,
        screenshot,
        *,
        crop_region: tuple[float, float, float, float] | None = None,
        output_dir: str | Path | None = None,
    ) -> tuple[float | None, float | None, float | None, str | None, str, int]:
        if not self.is_enabled():
            return None, None, None, None, self.default_zoom_action, self.default_zoom_steps

        width, height = screenshot.width, screenshot.height
        region = crop_region or sem_crop_region(width, height)
        cropped = self._crop_image(screenshot, region)
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            cropped.save(out / "particle_locate_crop.png")

        try:
            crop_x, crop_y, confidence, reason, zoom_action, zoom_steps, raw = self._request_locate(cropped)
        except Exception as exc:
            self._trace("particle_locate.error", {"error": str(exc), "endpoint": self.endpoint})
            self._log("error", error=str(exc), endpoint=self.endpoint)
            if output_dir is not None:
                raw_payload: dict[str, Any] = {}
                parsed_payload: dict[str, Any] = {}
                if isinstance(exc, ParticleLocateParseError):
                    raw_payload = exc.raw_response
                    parsed_payload = exc.parsed_response
                self._save_failure_artifact(Path(output_dir), cropped, str(exc), raw_payload, parsed_payload)
            return None, None, None, None, self.default_zoom_action, self.default_zoom_steps

        if confidence is not None and confidence < self.min_confidence:
            # Keep this as telemetry only. User explicitly wants to use Qwen output directly.
            self._trace(
                "particle_locate.low_confidence",
                {"confidence": confidence, "min_confidence": self.min_confidence, "reason": reason},
            )
            self._log("low_confidence_but_use", confidence=confidence, min_confidence=self.min_confidence, reason=reason)

        sample_x, sample_y = map_crop_point_to_screen(crop_x, crop_y, region, width, height)
        self._log(
            "success",
            sample_x=round(sample_x, 6),
            sample_y=round(sample_y, 6),
            confidence=confidence,
            reason=reason,
            zoom_action=zoom_action,
            zoom_steps=zoom_steps,
            source=f"{self.provider}:{self.endpoint}",
        )
        self._trace(
            "particle_locate.success",
            {
                "crop_x": crop_x,
                "crop_y": crop_y,
                "sample_x": sample_x,
                "sample_y": sample_y,
                "crop_region": list(region),
                "screen_size": [width, height],
                "confidence": confidence,
                "reason": reason,
                "zoom_action": zoom_action,
                "zoom_steps": zoom_steps,
            },
        )
        if output_dir is not None:
            self._save_artifact(
                Path(output_dir),
                cropped,
                raw,
                sample_x,
                sample_y,
                confidence,
                reason,
                zoom_action,
                zoom_steps,
            )
        return sample_x, sample_y, confidence, reason, zoom_action, zoom_steps

    def _crop_image(self, screenshot, crop_region: tuple[float, float, float, float]) -> Image.Image:
        left, top, right, bottom = crop_region
        x1 = int(left * screenshot.width)
        y1 = int(top * screenshot.height)
        x2 = int(right * screenshot.width)
        y2 = int(bottom * screenshot.height)
        return screenshot.crop((x1, y1, x2, y2))

    def _request_locate(
        self,
        crop_image: Image.Image,
    ) -> tuple[float, float, float | None, str | None, str, int, dict[str, Any]]:
        prompt = self._build_prompt()
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if self.send_image_base64:
            buffer = io.BytesIO()
            crop_image.save(buffer, format="PNG")
            image_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}})

        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if self.force_json_response:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("PARTICLE_LOCATE_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("QWEN_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = request.Request(self.endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Particle locate HTTP {exc.code}: {detail}") from exc

        parsed = self._parse_chat_response(raw)
        try:
            px, py = self._parse_point(parsed, crop_image.width, crop_image.height)
        except RuntimeError as exc:
            reasoning_text = self._extract_reasoning_text(raw)
            fallback_point = self._extract_point_from_text(reasoning_text, crop_image.width, crop_image.height)
            if fallback_point is None:
                raise ParticleLocateParseError(
                    str(exc),
                    raw_response=raw,
                    parsed_response=parsed,
                ) from exc
            px, py = fallback_point
            parsed = {
                "x": px,
                "y": py,
                "coord_type": "pixel",
                "confidence": self.reasoning_fallback_confidence,
                "reason": "fallback_from_reasoning_text",
                "zoom_action": self.default_zoom_action,
                "zoom_steps": self.default_zoom_steps,
            }
            self._log(
                "reasoning_fallback",
                point_x=round(px, 2),
                point_y=round(py, 2),
                finish_reason=self._finish_reason(raw),
            )
        confidence = self._safe_float(parsed.get("confidence"))
        reason = parsed.get("reason")
        reason_str = str(reason) if reason is not None else None
        zoom_action, zoom_steps = self._parse_zoom_decision(parsed)
        return px, py, confidence, reason_str, zoom_action, zoom_steps, {"chat_raw": raw, "parsed": parsed}

    def _build_prompt(self) -> str:
        return (
            "You are assisting SU8600 SEM scanning automation.\n"
            "The image is a cropped SEM field of view containing powder particles.\n"
            "Particle morphology is highly diverse: irregular, elongated, agglomerated, porous, concave, and overlapping shapes are all possible.\n"
            "Choose a stable, representative particle center suitable for recentering and subsequent zoom-in.\n"
            "Avoid border-touching artifacts and avoid tiny noisy speckles.\n"
            "Do not output analysis or chain-of-thought.\n"
            "Return strict JSON only:\n"
            '{"x": <number>, "y": <number>, "coord_type": <"normalized"|"pixel">, "zoom_action": <"zoom_in"|"zoom_out"|"stop"|"stay">, "zoom_steps": <int 0..3>, "confidence": <0..1>, "reason": <string>}\n'
            "If coord_type is normalized, x/y are in [0,1] relative to this cropped image."
        )

    @staticmethod
    def _parse_chat_response(raw: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        text = raw.get("response") or raw.get("text") or raw.get("output") or raw.get("message")
        if text is None and isinstance(raw.get("choices"), list) and raw["choices"]:
            choice0 = raw["choices"][0]
            if isinstance(choice0, dict):
                message = choice0.get("message")
                if isinstance(message, dict):
                    text = message.get("content")
                    if text is None:
                        text = message.get("reasoning")
        if isinstance(text, list):
            parts: list[str] = []
            for item in text:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            text = "".join(parts)
        if isinstance(text, dict):
            return text
        return ParticleLocateAgent._extract_json(str(text) if text is not None else "")

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        text = text.strip()
        if not text:
            return {}
        try:
            maybe = json.loads(text)
            if isinstance(maybe, dict):
                return maybe
        except Exception:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {}
        try:
            maybe = json.loads(text[start : end + 1])
            return maybe if isinstance(maybe, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _extract_reasoning_text(raw: dict[str, Any]) -> str:
        if not isinstance(raw, dict):
            return ""
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        choice0 = choices[0]
        if not isinstance(choice0, dict):
            return ""
        message = choice0.get("message")
        if not isinstance(message, dict):
            return ""
        reasoning = message.get("reasoning")
        if reasoning is None:
            return ""
        return str(reasoning)

    @staticmethod
    def _finish_reason(raw: dict[str, Any]) -> str | None:
        if not isinstance(raw, dict):
            return None
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        choice0 = choices[0]
        if not isinstance(choice0, dict):
            return None
        value = choice0.get("finish_reason")
        return str(value) if value is not None else None

    @staticmethod
    def _extract_point_from_text(text: str, crop_w: int, crop_h: int) -> tuple[float, float] | None:
        if not text:
            return None
        # Pattern 1: "(x, y)"
        m = re.search(r"\(\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)", text)
        if m:
            x = float(m.group(1))
            y = float(m.group(2))
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                return x * crop_w, y * crop_h
            return max(0.0, min(crop_w - 1.0, x)), max(0.0, min(crop_h - 1.0, y))

        # Pattern 2: "x=..., y=..."
        m = re.search(r"x\s*[:=]\s*([0-9]*\.?[0-9]+).{0,20}?y\s*[:=]\s*([0-9]*\.?[0-9]+)", text, flags=re.I | re.S)
        if m:
            x = float(m.group(1))
            y = float(m.group(2))
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                return x * crop_w, y * crop_h
            return max(0.0, min(crop_w - 1.0, x)), max(0.0, min(crop_h - 1.0, y))
        return None

    @staticmethod
    def _parse_point(parsed: dict[str, Any], crop_w: int, crop_h: int) -> tuple[float, float]:
        x = ParticleLocateAgent._safe_float(parsed.get("x"))
        y = ParticleLocateAgent._safe_float(parsed.get("y"))
        if x is None or y is None:
            raise RuntimeError(f"Particle locate missing x/y: {parsed}")

        coord_type = str(parsed.get("coord_type", "normalized")).strip().lower()
        if coord_type in {"normalized", "norm", "ratio"}:
            x = max(0.0, min(1.0, x)) * crop_w
            y = max(0.0, min(1.0, y)) * crop_h
            return x, y

        # pixel mode fallback
        return max(0.0, min(float(crop_w - 1), x)), max(0.0, min(float(crop_h - 1), y))

    def _parse_zoom_decision(self, parsed: dict[str, Any]) -> tuple[str, int]:
        action = str(parsed.get("zoom_action") or parsed.get("action") or self.default_zoom_action).strip().lower()
        if action in {"in", "zoomin"}:
            action = "zoom_in"
        elif action in {"out", "zoomout"}:
            action = "zoom_out"
        allowed = {"zoom_in", "zoom_out", "stop", "stay"}
        if action not in allowed:
            action = self.default_zoom_action

        steps_raw = parsed.get("zoom_steps", parsed.get("steps", self.default_zoom_steps))
        try:
            steps = int(round(float(steps_raw)))
        except (TypeError, ValueError):
            steps = self.default_zoom_steps
        steps = max(0, min(self.max_zoom_steps_per_iter, steps))
        if action in {"stop", "stay"}:
            steps = 0
        elif steps == 0:
            steps = max(1, self.default_zoom_steps)
        return action, steps

    def _get(self, key: str, default: Any) -> Any:
        if key in self.config:
            return self.config[key]
        return self.ctx.config.default(f"particle_locate_model_{key}", default)

    def _trace(self, name: str, payload: dict[str, Any]) -> None:
        trace = getattr(self.ctx, "trace", None)
        if trace is not None:
            trace.event(name, inputs=payload)

    def _save_artifact(
        self,
        output_dir: Path,
        crop_image: Image.Image,
        raw: dict[str, Any],
        sample_x: float,
        sample_y: float,
        confidence: float | None,
        reason: str | None,
        zoom_action: str,
        zoom_steps: int,
    ) -> None:
        artifact = {
            "endpoint": self.endpoint,
            "provider": self.provider,
            "model": self.model,
            "response": raw,
            "mapped_click": {"x": sample_x, "y": sample_y},
            "confidence": confidence,
            "reason": reason,
            "zoom_action": zoom_action,
            "zoom_steps": zoom_steps,
        }
        (output_dir / "particle_locate_result.json").write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        crop_image.save(output_dir / "particle_locate_marked.png")

    def _save_failure_artifact(
        self,
        output_dir: Path,
        crop_image: Image.Image,
        error_message: str,
        raw_response: dict[str, Any],
        parsed_response: dict[str, Any],
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact = {
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "error": error_message,
            "raw_response": raw_response,
            "parsed_response": parsed_response,
        }
        (output_dir / "particle_locate_error.json").write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        crop_image.save(output_dir / "particle_locate_error_crop.png")

    def _log(self, event: str, **fields: Any) -> None:
        if not self.console_log:
            return
        parts = " | ".join(f"{k}={fields[k]}" for k in fields)
        print(f"[ParticleLocateAgent] event={event} | {parts}")
