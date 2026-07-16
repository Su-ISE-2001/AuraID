from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


@dataclass(frozen=True)
class PostFocusParamRecommendation:
    parameters: dict[str, str]
    detector: str | None
    scan_speed: str | None
    run_abcc: bool
    confidence: float | None
    reason: str | None
    source: str


class PostFocusParamAgent:
    """Model-based post-focus parameter recommendation for SU8600."""

    _PARAMETER_KEYS = [
        "AcceleratingVoltage",
        "EmissionCurrent",
        "SpotIntensity",
        "ApertureSize",
        "WorkingDistance",
        "DetectorType",
        "Magnification",
        "ScanMode",
        "ImageResolution",
        "ScanTime",
        "Brightness",
        "Contrast",
        "AutoBrightnessContrast",
    ]
    _ALLOWED_DETECTORS = {"SE", "UD", "LOW", "TOPO"}
    _ALLOWED_SCAN_SPEEDS = {"Fast1", "Fast2", "Slow1", "Slow2", "Slow3", "Slow4", "Red H", "Red M"}

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        block = getattr(getattr(ctx, "config", None), "data", {}).get("post_focus_param_model", {})
        self.config = block if isinstance(block, dict) else {}
        self.mode = str(self._get("mode", "disabled")).lower()
        self.provider = str(self._get("provider", "qwen_openai")).lower()
        self.endpoint = str(self._get("endpoint", "http://127.0.0.1:8783/v1/chat/completions"))
        self.model = str(self._get("model", "Qwen3.6-27B"))
        self.timeout_s = float(self._get("timeout_s", 20.0))
        self.min_confidence = float(self._get("min_confidence", 0.5))
        self.temperature = float(self._get("temperature", 0.0))
        self.max_tokens = int(self._get("max_tokens", 512))
        self.send_image_base64 = bool(self._get("send_image_base64", True))
        self.image_crop_name = str(self._get("image_crop_name", "sem_post_focus"))
        self.image_crop_region_name = str(self._get("image_crop_region_name", "sem_main_image"))

    @classmethod
    def from_collector(cls, collector) -> "PostFocusParamAgent | None":
        ctx = getattr(collector, "ctx", None)
        if ctx is None:
            return None
        return cls(ctx)

    def recommend(
        self,
        *,
        current_detector: str,
        current_scan_speed: str,
    ) -> PostFocusParamRecommendation | None:
        if self.mode in {"disabled", "off", "none"}:
            return None

        payload = {
            "phase": "post_focus_params",
            "provider": self.provider,
            "metrics": {
                "current_detector": str(current_detector),
                "current_scan_speed": str(current_scan_speed),
            },
        }
        try:
            response = self._request(payload)
        except Exception as exc:
            self._trace("post_focus_param.error", {"error": str(exc)})
            return None

        confidence = response.get("confidence")
        if confidence is not None:
            try:
                if float(confidence) < self.min_confidence:
                    self._trace(
                        "post_focus_param.low_confidence",
                        {
                            "confidence": float(confidence),
                            "min_confidence": self.min_confidence,
                        },
                    )
                    return None
            except (TypeError, ValueError):
                confidence = None

        parameters = self._normalize_parameters(response)

        detector = parameters.get("DetectorType")
        if detector not in self._ALLOWED_DETECTORS:
            detector = None

        scan_speed = parameters.get("ScanMode")
        if scan_speed not in self._ALLOWED_SCAN_SPEEDS:
            scan_speed = None

        run_abcc = self._parse_bool(parameters.get("AutoBrightnessContrast"))
        reason = response.get("reason")
        if reason is not None:
            reason = str(reason)

        recommendation = PostFocusParamRecommendation(
            parameters=parameters,
            detector=detector,
            scan_speed=scan_speed,
            run_abcc=run_abcc,
            confidence=float(confidence) if confidence is not None else None,
            reason=reason,
            source=str(response.get("_source") or f"{self.provider}:{self.endpoint}"),
        )
        self._trace(
            "post_focus_param.recommendation",
            {
                "parameters": recommendation.parameters,
                "detector": recommendation.detector,
                "scan_speed": recommendation.scan_speed,
                "run_abcc": recommendation.run_abcc,
                "confidence": recommendation.confidence,
                "source": recommendation.source,
                "reason": recommendation.reason,
            },
        )
        return recommendation

    def _get(self, key: str, default: Any) -> Any:
        if key in self.config:
            return self.config[key]
        return self.ctx.config.default(f"post_focus_param_model_{key}", default)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        screenshot_path: str | None = None
        image_b64: str | None = None
        if self.send_image_base64:
            screenshot_path, image_bytes = self._capture_model_screenshot()
            image_b64 = base64.b64encode(image_bytes).decode("ascii")

        content: list[dict[str, Any]] = [{"type": "text", "text": self._build_chat_prompt(payload)}]
        if image_b64:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}})
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": content}],
        }

        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("POST_FOCUS_PARAM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("QWEN_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Post-focus param HTTP {exc.code}: {detail}") from exc

        parsed = self._parse_chat_response(raw)
        parsed["_source"] = parsed.get("_source") or f"{self.provider}:{self.endpoint}"
        self._save_artifact(payload, body, raw, parsed, screenshot_path)
        return parsed

    def _capture_model_screenshot(self) -> tuple[str, bytes]:
        crop_region = self._resolve_image_crop_region()
        crop_name = self.image_crop_name
        obs = self.ctx.gui.screenshot(crops={crop_name: crop_region})
        crop_path = obs.crops.get(crop_name)
        path = Path(crop_path) if crop_path else Path(obs.screenshot_path)
        return str(path), path.read_bytes()

    def _resolve_image_crop_region(self) -> list[float]:
        explicit = self.config.get("image_crop_region")
        if isinstance(explicit, (list, tuple)) and len(explicit) == 4:
            return [float(v) for v in explicit]
        try:
            return [float(v) for v in self.ctx.config.region(self.image_crop_region_name)]
        except Exception:
            return [0.001302, 0.124074, 0.333333, 0.907407]

    def _build_chat_prompt(self, payload: dict[str, Any]) -> str:
        metrics = payload.get("metrics", {}) if isinstance(payload.get("metrics"), dict) else {}
        current_detector = str(metrics.get("current_detector", "UD"))
        current_speed = str(metrics.get("current_scan_speed", "Fast2"))
        detectors = sorted(self._ALLOWED_DETECTORS)
        speeds = sorted(self._ALLOWED_SCAN_SPEEDS)
        return (
            "You are an SEM image quality assistant for SU8600.\n"
            "Input image is a focused SEM sample image.\n"
            f"Current detector: {current_detector}\n"
            f"Current scan_speed: {current_speed}\n"
            f"Allowed detector values: {detectors}\n"
            f"Allowed scan_speed values: {speeds}\n"
            "Task: Recommend SEM parameters.\n"
            "Return strict JSON only with these keys exactly:\n"
            '{"AcceleratingVoltage":"","EmissionCurrent":"","SpotIntensity":"","ApertureSize":"","WorkingDistance":"","DetectorType":"","Magnification":"","ScanMode":"","ImageResolution":"","ScanTime":"","Brightness":"","Contrast":"","AutoBrightnessContrast":"","confidence":0.0,"reason":""}\n'
            "Use empty string when uncertain.\n"
            "DetectorType must be one of the allowed detector values.\n"
            "ScanMode must be one of the allowed scan speed values."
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
            parsed = text
        else:
            parsed = PostFocusParamAgent._extract_json(str(text) if text is not None else "")
        return parsed if isinstance(parsed, dict) else {}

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

    def _save_artifact(
        self,
        payload: dict[str, Any],
        request_body: dict[str, Any],
        raw_response: dict[str, Any],
        parsed_response: dict[str, Any],
        screenshot_path: str | None,
    ) -> None:
        try:
            self.ctx.artifacts.save_json(
                "post_focus_param/recommendation.json",
                {
                    "request": {"phase": payload.get("phase"), "provider": payload.get("provider"), "metrics": payload.get("metrics")},
                    "chat_request": request_body,
                    "chat_response": raw_response,
                    "parsed_response": parsed_response,
                },
            )
            if screenshot_path:
                source = Path(screenshot_path)
                if source.exists():
                    self.ctx.artifacts.copy_file(
                        "post_focus_param/image.png",
                        source,
                        meta={"phase": payload.get("phase")},
                    )
        except Exception:
            return

    def _normalize_parameters(self, response: dict[str, Any]) -> dict[str, str]:
        params: dict[str, str] = {}
        for key in self._PARAMETER_KEYS:
            value = response.get(key, "")
            if value is None:
                params[key] = ""
            else:
                params[key] = str(value).strip()

        # Backward-compatible aliases if model still returns old keys.
        if not params["DetectorType"]:
            old_detector = response.get("detector")
            if old_detector is not None:
                params["DetectorType"] = str(old_detector).strip()
        if not params["ScanMode"]:
            old_scan_speed = response.get("scan_speed")
            if old_scan_speed is not None:
                params["ScanMode"] = str(old_scan_speed).strip()
        if not params["AutoBrightnessContrast"] and "run_abcc" in response:
            params["AutoBrightnessContrast"] = "true" if self._parse_bool(response.get("run_abcc")) else "false"
        return params

    @staticmethod
    def _parse_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        text = str(value).strip().lower()
        return text in {"1", "true", "yes", "on", "enable", "enabled", "auto"}

    def _trace(self, event: str, outputs: dict[str, Any]) -> None:
        try:
            self.ctx.trace.event(event, outputs=outputs)
        except Exception:
            return
