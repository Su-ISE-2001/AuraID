from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

DEFAULT_API_BASE = "http://118.145.32.160:21280/v1"
DEFAULT_MODEL = "Qwen3.6-27B"
DEFAULT_MAX_CLICKS_PER_ROUND = 1
logger = logging.getLogger(__name__)
SAVE_FULL_REQUEST = os.getenv("AURAID2_AGENT_SAVE_FULL_REQUEST", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
PRINT_MODEL_TRACE = os.getenv("AURAID2_AGENT_PRINT_TRACE", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
PRINT_RAW_RESPONSE = os.getenv("AURAID2_AGENT_PRINT_RAW_RESPONSE", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
TRACE_MAX_CHARS = int(os.getenv("AURAID2_AGENT_TRACE_MAX_CHARS", "6000"))


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}

ADJUSTMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["status", "direction", "step_size", "click_count", "proceed_to_next_step", "reason"],
    "properties": {
        "status": {"enum": ["adjust", "proceed", "abort", "wait"]},
        "direction": {"enum": ["left", "right", "up", "down", "none"]},
        "step_size": {"type": "number", "minimum": 0.001, "maximum": 500},
        "click_count": {"type": "integer", "minimum": 0, "maximum": DEFAULT_MAX_CLICKS_PER_ROUND},
        "proceed_to_next_step": {"type": "boolean"},
        "reason": {"type": "string"},
        "visible_target": {"type": "string"},
        "ignored_regions": {"type": "string"},
        "target_center_position": {"type": "string"},
        "decision_trace": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


def agent_enabled() -> bool:
    flag = os.getenv("AURAID2_AGENT_ENABLED", "1").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return bool(os.getenv("AURAID2_AGENT_API_BASE", DEFAULT_API_BASE).strip())


def _image_to_base64_png(image: Image.Image | str | Path) -> str:
    if isinstance(image, (str, Path)):
        with open(image, "rb") as handle:
            return base64.b64encode(handle.read()).decode("ascii")
    buf = io.BytesIO()
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGB")
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Agent returned empty content")
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError(f"Agent output must be a JSON object, got {type(data).__name__}")
    return data


def _validate_schema(data: dict[str, Any], schema: dict[str, Any] | None) -> None:
    if not schema:
        return
    missing = [key for key in schema.get("required", []) if key not in data]
    if missing:
        raise ValueError(f"Agent output missing required fields: {missing}")


def _json_preview(value: Any, max_chars: int | None = None) -> str:
    limit = TRACE_MAX_CHARS if max_chars is None else max_chars
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except TypeError:
        text = str(value)
    if len(text) > limit:
        return text[:limit] + f"\n... <truncated {len(text) - limit} chars>"
    return text


class QwenVisionAgent:
    """OpenAI-compatible multimodal agent backed by Qwen3.6-27B."""

    def __init__(
        self,
        workspace_root: Path | None = None,
        artifacts: Any | None = None,
        trace: Any | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root or Path(__file__).resolve().parents[1])
        self.artifacts = artifacts
        self.trace = trace
        self.api_base = os.getenv("AURAID2_AGENT_API_BASE", DEFAULT_API_BASE).rstrip("/")
        self.model = os.getenv("AURAID2_AGENT_MODEL", DEFAULT_MODEL)
        self.timeout_s = float(os.getenv("AURAID2_AGENT_TIMEOUT_S", "300"))
        self.temperature = float(os.getenv("AURAID2_AGENT_TEMPERATURE", "0.2"))
        self.max_tokens = int(os.getenv("AURAID2_AGENT_MAX_TOKENS", "1024"))
        self.enable_thinking = _env_flag("AURAID2_AGENT_ENABLE_THINKING", True)
        self.agent_call_count = 0
        self.total_model_api_seconds = 0.0
        self.total_thinking_seconds = 0.0
        self._last_call_debug: dict[str, Any] | None = None

    def perceive(
        self,
        name: str,
        prompt: str,
        images: list[str | Image.Image | Path] | None = None,
        inputs: dict[str, Any] | None = None,
        schema: dict[str, Any] | None = None,
    ) -> SimpleNamespace:
        prompt_path = self.workspace_root / prompt
        prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else prompt
        inputs = inputs or {}
        schema = schema or ADJUSTMENT_SCHEMA

        mock_raw = os.getenv("AURAID2_AGENT_MOCK_JSON")
        if mock_raw:
            data = json.loads(mock_raw)
            self._last_call_debug = {
                "mode": "mock",
                "mock_raw": mock_raw,
                "parsed_output": data,
            }
        elif not agent_enabled():
            raise RuntimeError("Agent disabled via AURAID2_AGENT_ENABLED=0")
        else:
            data = self._call_api(prompt_text, images or [], inputs, schema)

        _validate_schema(data, schema)
        call_debug = self._last_call_debug or {}
        artifact_path = None
        if self.artifacts is not None:
            artifact = self.artifacts.save_json(
                f"agent/{name}.json",
                {
                    "name": name,
                    "prompt": prompt_text,
                    "images": [str(item) for item in (images or [])],
                    "inputs": inputs,
                    "output": data,
                    "schema": schema,
                    "call_debug": call_debug,
                },
            )
            artifact_path = getattr(artifact, "path", artifact)
        if self.trace is not None:
            self.trace.event(
                "agent.call",
                name=name,
                inputs={"prompt": prompt, "images": [str(item) for item in (images or [])], "inputs": inputs},
                outputs=data,
                artifacts=[artifact_path] if artifact_path else [],
            )
        if PRINT_MODEL_TRACE:
            self._log_model_trace(
                name=name,
                prompt=prompt,
                inputs=inputs,
                output=data,
                call_debug=call_debug,
                artifact_path=artifact_path,
            )
        return SimpleNamespace(**data)

    def _log_model_trace(
        self,
        *,
        name: str,
        prompt: str,
        inputs: dict[str, Any],
        output: dict[str, Any],
        call_debug: dict[str, Any],
        artifact_path: Any | None,
    ) -> None:
        raw_content = str(call_debug.get("raw_content", "") or "")
        raw_reasoning = str(call_debug.get("raw_reasoning", "") or "")
        parsed = call_debug.get("parsed_output", output)
        image_debug = call_debug.get("image_debug", [])
        timing = call_debug.get("timing", {})
        model = call_debug.get("model", self.model)
        mode = call_debug.get("mode", "unknown")
        artifact_text = f"\nartifact={artifact_path}" if artifact_path else ""

        logger.info(
            "[Qwen推理][%s] mode=%s model=%s thinking=%s call_time=%ss total_thinking=%ss "
            "prompt=%s images=%s%s\n输入摘要:\n%s\n模型JSON:\n%s",
            name,
            mode,
            model,
            timing.get("thinking_enabled", self.enable_thinking),
            timing.get("api_elapsed_seconds", "未知"),
            timing.get("total_thinking_time_seconds", "未知"),
            prompt,
            _json_preview(image_debug, 1200),
            artifact_text,
            _json_preview(inputs),
            _json_preview(parsed),
        )
        if PRINT_RAW_RESPONSE:
            if raw_content:
                logger.info("[Qwen原始输出][%s] content:\n%s", name, raw_content)
            if raw_reasoning:
                logger.info("[Qwen原始推理][%s] reasoning_content:\n%s", name, raw_reasoning)
            if not raw_content and not raw_reasoning:
                note = call_debug.get("note") or "API 未返回可打印的原始 content/reasoning_content。"
                logger.info("[Qwen原始输出][%s] %s", name, note)

    def _call_api(
        self,
        prompt_text: str,
        images: list[str | Image.Image | Path],
        inputs: dict[str, Any],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        image_debug: list[dict[str, Any]] = []
        for image in images:
            b64 = _image_to_base64_png(image)
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            image_debug.append(
                {
                    "source": str(image),
                    "base64_length": len(b64),
                    "saved_in_full_request": SAVE_FULL_REQUEST,
                }
            )

        user_text = (
            f"{prompt_text.strip()}\n\n"
            f"## 当前上下文\n```json\n{json.dumps(inputs, ensure_ascii=False, indent=2)}\n```\n\n"
            f"## 输出要求\n"
            f"只返回一个 JSON 对象，不要 markdown 解释。字段 schema:\n"
            f"```json\n{json.dumps(schema, ensure_ascii=False, indent=2)}\n```"
        )
        content.append({"type": "text", "text": user_text})

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        request_debug = payload if SAVE_FULL_REQUEST else _redact_payload_images(payload)
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started_at = datetime.now().isoformat(timespec="seconds")
        started_perf = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.load(resp)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Agent API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Agent API unreachable: {exc}") from exc
        api_elapsed = time.perf_counter() - started_perf
        ended_at = datetime.now().isoformat(timespec="seconds")
        self.agent_call_count += 1
        self.total_model_api_seconds += api_elapsed
        counted_thinking = api_elapsed if self.enable_thinking else 0.0
        self.total_thinking_seconds += counted_thinking
        timing = {
            "call_index": self.agent_call_count,
            "started_at": started_at,
            "ended_at": ended_at,
            "api_elapsed_seconds": round(api_elapsed, 3),
            "thinking_enabled": self.enable_thinking,
            "thinking_time_seconds": round(counted_thinking, 3),
            "total_model_api_seconds": round(self.total_model_api_seconds, 3),
            "total_thinking_time_seconds": round(self.total_thinking_seconds, 3),
        }

        message = body["choices"][0]["message"]
        raw_content = message.get("content") or ""
        raw_reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        text = raw_content or raw_reasoning
        parsed = _extract_json(text)
        self._last_call_debug = {
            "mode": "api",
            "api_base": self.api_base,
            "model": self.model,
            "enable_thinking": self.enable_thinking,
            "request": request_debug,
            "image_debug": image_debug,
            "timing": timing,
            "raw_response": body,
            "model_message": message,
            "raw_content": raw_content,
            "raw_reasoning": raw_reasoning,
            "extracted_text_for_json": text,
            "parsed_output": parsed,
            "note": (
                "Only reasoning fields returned by the API can be saved; hidden/internal reasoning "
                "that the provider does not expose is not available to this script."
            ),
        }
        return parsed


def _redact_payload_images(payload: dict[str, Any]) -> dict[str, Any]:
    redacted = json.loads(json.dumps(payload, ensure_ascii=False))
    for message in redacted.get("messages", []):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url":
                url = part.get("image_url", {}).get("url", "")
                part["image_url"] = {
                    "url": f"<redacted data URL length={len(url)}>",
                }
    return redacted


def get_collector_agent(collector_: Any) -> QwenVisionAgent:
    agent = getattr(collector_, "vision_agent", None)
    if agent is not None:
        return agent
    ctx = getattr(collector_, "ctx", None)
    if ctx is not None and getattr(ctx, "agent", None) is not None:
        agent = ctx.agent
    else:
        run_dir = os.getenv("AURAID2_WORKFLOW_RUN_DIR")
        artifacts = SimpleNamespace(
            save_json=lambda rel_path, payload: _save_local_agent_json(run_dir, rel_path, payload)
        )
        agent = QwenVisionAgent(workspace_root=Path(__file__).resolve().parents[1], artifacts=artifacts, trace=None)
    collector_.vision_agent = agent
    return agent


def install_agent_on_ctx(ctx: Any) -> QwenVisionAgent:
    agent = QwenVisionAgent(workspace_root=ctx.config.root, artifacts=ctx.artifacts, trace=ctx.trace)
    ctx.agent = agent
    return agent


def _save_local_agent_json(run_dir: str | None, rel_path: str, payload: dict[str, Any]) -> str:
    if run_dir:
        path = Path(run_dir) / "artifacts" / rel_path
    else:
        artifact_dir = Path(os.getenv("AURAID2_AGENT_ARTIFACT_DIR", "agent_artifacts"))
        path = artifact_dir / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)
