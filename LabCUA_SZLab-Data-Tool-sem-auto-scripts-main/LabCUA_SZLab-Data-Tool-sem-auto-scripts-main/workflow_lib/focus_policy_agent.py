from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


@dataclass(frozen=True)
class FocusStepDecision:
    action: str
    step_pixels: int


class FocusPolicyAgent:
    """Optional model policy for zoom-gate and focus algorithm selection."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        block = getattr(getattr(ctx, "config", None), "data", {}).get("focus_policy_model", {})
        self.config = block if isinstance(block, dict) else {}
        self.mode = str(self._get("mode", "disabled")).lower()
        self.provider = str(self._get("provider", "internvl_service")).lower()
        self.endpoint = str(self._get("endpoint", "http://127.0.0.1:8782/v1/focus_policy"))
        self.timeout_s = float(self._get("timeout_s", 20.0))
        self.min_confidence = float(self._get("min_confidence", 0.5))
        self.fallback = bool(self._get("fallback", True))
        self.enable_zoom_gate = bool(self._get("enable_zoom_gate", True))
        self.enable_algorithm_picker = bool(self._get("enable_algorithm_picker", True))
        self.enable_step_decision = bool(self._get("enable_step_decision", True))
        self.enable_step_pixels = bool(self._get("enable_step_pixels", True))
        self.step_pixels_min = int(self._get("step_pixels_min", 10))
        self.step_pixels_max = int(self._get("step_pixels_max", 100))
        self.send_image_base64 = bool(self._get("send_image_base64", True))
        self.vision_only = bool(self._get("vision_only", True))
        self.image_crop_name = str(self._get("image_crop_name", "model_view"))
        self.include_history = bool(self._get("include_history", True))
        self.include_metrics_in_prompt = bool(self._get("include_metrics_in_prompt", True))
        self.history_max_items = int(self._get("history_max_items", 24))
        self.history_phase_window = int(self._get("history_phase_window", 8))
        self.save_raw_response = bool(self._get("save_raw_response", True))
        self.console_log = bool(self._get("console_log", True))
        self._history: list[dict[str, Any]] = []

    @classmethod
    def from_collector(cls, collector) -> "FocusPolicyAgent | None":
        ctx = getattr(collector, "ctx", None)
        if ctx is None:
            return None
        return cls(ctx)

    def choose_zoom_gate(
        self,
        *,
        x_ratio: float,
        y_ratio: float,
        zoom_steps: int,
        default_should_zoom: bool,
    ) -> bool:
        if self.mode in {"disabled", "off", "none"} or not self.enable_zoom_gate:
            return default_should_zoom

        payload = {
            "phase": "zoom_gate",
            "provider": self.provider,
            "metrics": {
                "x_ratio": float(x_ratio),
                "y_ratio": float(y_ratio),
                "zoom_steps": int(zoom_steps),
                "default_should_zoom": bool(default_should_zoom),
            },
        }
        try:
            response = self._request(payload)
        except Exception as exc:
            self._trace("focus_policy.zoom_gate.error", {"error": str(exc), "default": default_should_zoom})
            return default_should_zoom if self.fallback else False

        confidence = response.get("confidence")
        if confidence is not None and float(confidence) < self.min_confidence:
            self._trace(
                "focus_policy.zoom_gate.low_confidence",
                {"confidence": float(confidence), "min_confidence": self.min_confidence, "default": default_should_zoom},
            )
            return default_should_zoom

        decision = response.get("continue_zoom")
        if decision is None:
            decision = response.get("zoom_more")
        if decision is None:
            decision = default_should_zoom

        result = bool(decision)
        self._trace(
            "focus_policy.zoom_gate",
            {
                "x_ratio": x_ratio,
                "y_ratio": y_ratio,
                "zoom_steps": zoom_steps,
                "default_should_zoom": default_should_zoom,
                "decision": result,
                "confidence": confidence,
                "source": response.get("_source") or self.provider,
            },
        )
        self._log(
            "zoom_gate",
            decision=result,
            confidence=response.get("confidence"),
            reason=response.get("reason"),
            source=response.get("_source") or self.provider,
        )
        self._remember(
            phase="zoom_gate",
            metrics=payload.get("metrics", {}),
            decision={"continue_zoom": result},
            response=response,
        )
        return result

    def choose_focus_algorithm(
        self,
        *,
        check_region: tuple[float, float, float, float],
        default_algorithm: int,
    ) -> int:
        if self.mode in {"disabled", "off", "none"} or not self.enable_algorithm_picker:
            return default_algorithm

        payload = {
            "phase": "focus_algorithm",
            "provider": self.provider,
            "metrics": {
                "default_algorithm": int(default_algorithm),
                "check_region": [float(v) for v in check_region],
            },
        }
        try:
            response = self._request(payload)
        except Exception as exc:
            self._trace("focus_policy.algorithm.error", {"error": str(exc), "default": default_algorithm})
            return default_algorithm

        confidence = response.get("confidence")
        if confidence is not None and float(confidence) < self.min_confidence:
            self._trace(
                "focus_policy.algorithm.low_confidence",
                {"confidence": float(confidence), "min_confidence": self.min_confidence, "default": default_algorithm},
            )
            return default_algorithm

        candidate = response.get("algorithm")
        try:
            algorithm = int(candidate)
        except (TypeError, ValueError):
            algorithm = int(default_algorithm)
        if algorithm not in {1, 2, 3, 4, 5}:
            algorithm = int(default_algorithm)

        self._trace(
            "focus_policy.algorithm",
            {
                "default_algorithm": default_algorithm,
                "algorithm": algorithm,
                "confidence": confidence,
                "source": response.get("_source") or self.provider,
            },
        )
        self._log(
            "focus_algorithm",
            algorithm=algorithm,
            confidence=response.get("confidence"),
            reason=response.get("reason"),
            source=response.get("_source") or self.provider,
        )
        self._remember(
            phase="focus_algorithm",
            metrics=payload.get("metrics", {}),
            decision={"algorithm": algorithm},
            response=response,
        )
        return algorithm

    def choose_focus_step(
        self,
        *,
        iteration: int,
        max_iterations: int,
        current_sharpness: float,
        left_sharpness: float,
        right_sharpness: float,
        consecutive_best: int,
        required_consecutive: int,
        default_action: str,
        default_step_pixels: int,
    ) -> FocusStepDecision:
        default_step = self.clamp_step_pixels(default_step_pixels)
        fallback = FocusStepDecision(action=default_action, step_pixels=default_step)
        if self.mode in {"disabled", "off", "none"} or not self.enable_step_decision:
            return fallback

        payload = {
            "phase": "focus_step",
            "provider": self.provider,
            "metrics": {
                "iteration": int(iteration),
                "max_iterations": int(max_iterations),
                "current_sharpness": float(current_sharpness),
                "left_sharpness": float(left_sharpness),
                "right_sharpness": float(right_sharpness),
                "consecutive_best": int(consecutive_best),
                "required_consecutive": int(required_consecutive),
                "default_action": str(default_action),
                "default_step_pixels": int(default_step),
                "step_pixels_min": int(self.step_pixels_min),
                "step_pixels_max": int(self.step_pixels_max),
            },
        }
        try:
            response = self._request(payload)
        except Exception as exc:
            self._trace("focus_policy.step.error", {"error": str(exc), "default": default_action, "default_step_pixels": default_step})
            return fallback

        confidence = response.get("confidence")
        if confidence is not None and float(confidence) < self.min_confidence:
            self._trace(
                "focus_policy.step.low_confidence",
                {
                    "confidence": float(confidence),
                    "min_confidence": self.min_confidence,
                    "default": default_action,
                    "default_step_pixels": default_step,
                },
            )
            return fallback

        action = str(response.get("action") or response.get("next_action") or default_action).lower()
        allowed = {"move_left", "move_right", "stay", "stop"}
        if action not in allowed:
            action = default_action

        if self.enable_step_pixels and action in {"move_left", "move_right"}:
            step_pixels = self.clamp_step_pixels(response.get("step_pixels", default_step))
        else:
            step_pixels = default_step

        self._trace(
            "focus_policy.step",
            {
                "iteration": iteration,
                "default_action": default_action,
                "action": action,
                "default_step_pixels": default_step,
                "step_pixels": step_pixels,
                "confidence": confidence,
                "source": response.get("_source") or self.provider,
            },
        )
        self._log(
            "focus_step",
            action=action,
            step_pixels=step_pixels,
            confidence=response.get("confidence"),
            reason=response.get("reason"),
            source=response.get("_source") or self.provider,
        )
        self._remember(
            phase="focus_step",
            metrics=payload.get("metrics", {}),
            decision={"action": action, "step_pixels": step_pixels},
            response=response,
        )
        return FocusStepDecision(action=action, step_pixels=step_pixels)

    def clamp_step_pixels(self, value: Any, default: int | None = None) -> int:
        fallback = int(default if default is not None else self.step_pixels_min)
        try:
            pixels = int(round(float(value)))
        except (TypeError, ValueError):
            pixels = fallback
        low = min(self.step_pixels_min, self.step_pixels_max)
        high = max(self.step_pixels_min, self.step_pixels_max)
        return max(low, min(high, pixels))

    def _get(self, key: str, default: Any) -> Any:
        if key in self.config:
            return self.config[key]
        return self.ctx.config.default(f"focus_policy_model_{key}", default)

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload)
        phase = str(payload.get("phase", ""))
        history_context = self._history_for_phase(phase)
        body["history"] = history_context
        image_b64: str | None = None
        screenshot_path: str | None = None
        if self.send_image_base64:
            screenshot_path, image_bytes = self._capture_model_screenshot()
            image_b64 = base64.b64encode(image_bytes).decode("ascii")
            body["screenshot_path"] = screenshot_path
            body["screenshot_crop"] = self._resolve_image_crop_region()
            if not self.vision_only:
                body["screenshot_base64"] = image_b64

        # Support three protocols:
        # 1) structured focus policy endpoint (/v1/focus_policy)
        # 2) InternVL /chat endpoint that requires {prompt, images}
        # 3) OpenAI-compatible /v1/chat/completions for VLMs (e.g., Qwen3.6-VL)
        if self._uses_internvl_chat():
            prompt = self._build_chat_prompt(phase, payload, history_context)
            chat_body: dict[str, Any] = {"prompt": prompt, "images": []}
            if image_b64:
                chat_body["images"] = [image_b64]
            data = json.dumps(chat_body).encode("utf-8")
        elif self._uses_openai_chat():
            prompt = self._build_chat_prompt(phase, payload, history_context)
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            if image_b64:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}})
            model = str(self._get("model", "Qwen3.6-27B"))
            temperature = float(self._get("temperature", 0.0))
            max_tokens = int(self._get("max_tokens", 512))
            chat_body = {
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": content}],
            }
            data = json.dumps(chat_body).encode("utf-8")
        else:
            api_body = {"phase": payload.get("phase"), "provider": payload.get("provider")}
            if not self.vision_only:
                api_body.update(body)
            if image_b64:
                api_body["screenshot_base64"] = image_b64
            data = json.dumps(api_body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = (
            os.getenv("FOCUS_POLICY_API_KEY")
            or os.getenv("INTERNVL_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("QWEN_API_KEY")
        )
        if api_key:
            if self._uses_openai_chat():
                headers["Authorization"] = f"Bearer {api_key}"
            else:
                headers["Authorization"] = f"Bearer {api_key}"
        req = request.Request(self.endpoint, data=data, headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Focus policy HTTP {exc.code}: {detail}") from exc

        if self._uses_internvl_chat() or self._uses_openai_chat():
            response = self._parse_chat_response(raw, payload)
        else:
            response = raw if isinstance(raw, dict) else {}

        reasoning = self._extract_reasoning(raw)
        if reasoning:
            response["_reasoning"] = reasoning
        response["_source"] = response.get("_source") or f"{self.provider}:{self.endpoint}"
        self._save_artifact(payload, response, raw)
        return response

    def _uses_internvl_chat(self) -> bool:
        return self.endpoint.rstrip("/").endswith("/chat") or self.provider in {"internvl_chat", "internvl"}

    def _uses_openai_chat(self) -> bool:
        endpoint = self.endpoint.rstrip("/")
        return endpoint.endswith("/v1/chat/completions") or self.provider in {
            "openai_chat",
            "openai_compatible",
            "qwen_openai",
            "qwen_chat",
        }

    def _resolve_image_crop_region(self) -> list[float]:
        explicit = self.config.get("image_crop_region")
        if isinstance(explicit, (list, tuple)) and len(explicit) == 4:
            return [float(v) for v in explicit]

        region_name = str(self._get("image_crop_region_name", "left_screen"))
        try:
            return [float(v) for v in self.ctx.config.region(region_name)]
        except Exception:
            # Dual-monitor virtual desktop: keep left half by default.
            return [0.0, 0.0, 0.5, 1.0]

    def _capture_model_screenshot(self) -> tuple[str, bytes]:
        crop_region = self._resolve_image_crop_region()
        crop_name = self.image_crop_name
        obs = self.ctx.gui.screenshot(crops={crop_name: crop_region})
        crop_path = obs.crops.get(crop_name)
        if crop_path:
            path = Path(crop_path)
            return str(path), path.read_bytes()
        path = Path(obs.screenshot_path)
        return str(path), path.read_bytes()

    def _build_chat_prompt(
        self,
        phase: str,
        payload: dict[str, Any],
        history_context: list[dict[str, Any]],
    ) -> str:
        step_min = self.step_pixels_min
        step_max = self.step_pixels_max
        metrics = payload.get("metrics", {}) if isinstance(payload.get("metrics"), dict) else {}
        history_json = json.dumps(history_context, ensure_ascii=False)
        metrics_json = json.dumps(metrics, ensure_ascii=False)
        common = (
            "You are a vision-only focus policy assistant for SU8600 SEM automation.\n"
            "The attached image is the LEFT screen only (SEM UI), not the full dual-screen desktop.\n"
            "Infer particle size, sharpness, and focus state only from the image.\n"
            "Return strict JSON only.\n"
        )
        context_block = ""
        if self.include_metrics_in_prompt:
            context_block += f"Current metrics(JSON): {metrics_json}\n"
        if self.include_history:
            context_block += f"Recent decision history(JSON): {history_json}\n"
        if phase == "zoom_gate":
            return (
                f"{common}"
                f"{context_block}"
                "Task: decide whether to continue zooming in before focus adjustment.\n"
                'Output: {"continue_zoom": <bool>, "confidence": <0..1>, "reason": <str>}'
            )
        if phase == "focus_algorithm":
            return (
                f"{common}"
                f"{context_block}"
                "Task: pick the best sharpness metric for autofocus on this sample.\n"
                "1=Laplacian, 2=Tenengrad, 3=Brenner, 4=variance, 5=FID.\n"
                'Output: {"algorithm": <1|2|3|4|5>, "confidence": <0..1>, "reason": <str>}'
            )
        if phase == "focus_step":
            return (
                f"{common}"
                f"{context_block}"
                "Task: decide the next focus drag direction and pixel step for the focus slider.\n"
                f"step_pixels must be an integer between {step_min} and {step_max}.\n"
                "Use larger steps when clearly out of focus, smaller steps near best focus.\n"
                'Output: {"action": <"move_left"|"move_right"|"stay"|"stop">, '
                f'"step_pixels": <int {step_min}..{step_max}>, "confidence": <0..1>, "reason": <str>}}'
            )
        return f"{common}Unknown phase={phase!r}. Return JSON with a short reason."

    @staticmethod
    def _parse_chat_response(raw: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        # Common chat server fields: response/text/output/message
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
                    if "text" in item:
                        parts.append(str(item.get("text", "")))
                    else:
                        parts.append(str(item))
                else:
                    parts.append(str(item))
            text = "".join(parts)
        if isinstance(text, dict):
            parsed = text
        else:
            parsed = FocusPolicyAgent._extract_json(str(text) if text is not None else "")

        if not isinstance(parsed, dict):
            parsed = {}
        # Add phase-aware defaults for robustness
        phase = str(payload.get("phase", ""))
        if phase == "zoom_gate" and "continue_zoom" not in parsed:
            parsed["continue_zoom"] = payload.get("metrics", {}).get("default_should_zoom", True)
        if phase == "focus_algorithm" and "algorithm" not in parsed:
            parsed["algorithm"] = payload.get("metrics", {}).get("default_algorithm", 4)
        if phase == "focus_step" and "action" not in parsed:
            parsed["action"] = payload.get("metrics", {}).get("default_action", "stay")
        if phase == "focus_step" and "step_pixels" not in parsed:
            parsed["step_pixels"] = payload.get("metrics", {}).get("default_step_pixels", 10)
        return parsed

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

    def _save_artifact(self, payload: dict[str, Any], response: dict[str, Any], raw_response: dict[str, Any]) -> None:
        try:
            stem = self._artifact_stem(payload)
            artifact_request = {
                "phase": payload.get("phase"),
                "provider": payload.get("provider"),
                "vision_only": self.vision_only,
                "screenshot_crop": payload.get("screenshot_crop"),
                "metrics": payload.get("metrics"),
                "history": payload.get("history"),
            }
            artifact_payload: dict[str, Any] = {"request": artifact_request, "response": response}
            if self.save_raw_response:
                artifact_payload["raw_response"] = raw_response
            self.ctx.artifacts.save_json(f"focus_policy/{stem}.json", artifact_payload)
            screenshot_path = payload.get("screenshot_path")
            if isinstance(screenshot_path, str) and screenshot_path.strip():
                source = Path(screenshot_path)
                if source.exists():
                    self.ctx.artifacts.copy_file(
                        f"focus_policy/images/{stem}.png",
                        source,
                        meta={"phase": payload.get("phase")},
                    )
        except Exception:
            return

    @staticmethod
    def _extract_reasoning(raw: dict[str, Any]) -> str | None:
        if not isinstance(raw, dict):
            return None
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        choice0 = choices[0]
        if not isinstance(choice0, dict):
            return None
        message = choice0.get("message")
        if not isinstance(message, dict):
            return None

        # Common fields used by OpenAI-compatible reasoning models.
        direct = message.get("reasoning") or message.get("reasoning_content")
        if isinstance(direct, str) and direct.strip():
            return direct
        if isinstance(direct, list):
            parts: list[str] = []
            for item in direct:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            text = "".join(parts).strip()
            if text:
                return text
        return None

    @staticmethod
    def _artifact_stem(payload: dict[str, Any]) -> str:
        phase = str(payload.get("phase", "unknown"))
        metrics = payload.get("metrics", {}) if isinstance(payload.get("metrics"), dict) else {}
        if isinstance(metrics.get("iteration"), (int, float)):
            return f"{phase}_iter_{int(metrics['iteration']):04d}"
        if isinstance(metrics.get("zoom_steps"), (int, float)):
            return f"{phase}_zoom_{int(metrics['zoom_steps']):04d}"
        return phase

    def _trace(self, event: str, outputs: dict[str, Any]) -> None:
        try:
            self.ctx.trace.event(event, outputs=outputs)
        except Exception:
            return

    def _log(self, phase: str, **fields: Any) -> None:
        if not self.console_log:
            return
        parts = " | ".join(f"{k}={fields[k]}" for k in fields)
        print(f"[FocusPolicyAgent] phase={phase} | {parts}")

    def _history_for_phase(self, _phase: str) -> list[dict[str, Any]]:
        if not self.include_history:
            return []
        recent = self._history[-max(1, self.history_phase_window) :]
        return recent

    def _remember(
        self,
        *,
        phase: str,
        metrics: dict[str, Any],
        decision: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        if not self.include_history:
            return
        entry = {
            "phase": phase,
            "metrics": metrics,
            "decision": decision,
            "confidence": response.get("confidence"),
            "reason": response.get("reason"),
            "source": response.get("_source") or self.provider,
        }
        self._history.append(entry)
        max_items = max(4, self.history_max_items)
        if len(self._history) > max_items:
            self._history = self._history[-max_items:]
