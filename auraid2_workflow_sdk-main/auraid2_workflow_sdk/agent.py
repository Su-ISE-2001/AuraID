from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any


class AgentClient:
    """MVP multimodal decision API.

    The concrete model backend is intentionally left behind this interface. For
    now, workflows can use `AURAID2_AGENT_MOCK_JSON` to test trace/schema flow.
    """

    def __init__(self, workspace_root: Path, artifacts, trace) -> None:
        self.workspace_root = workspace_root
        self.artifacts = artifacts
        self.trace = trace

    def perceive(
        self,
        name: str,
        prompt: str,
        images: list[str] | None = None,
        inputs: dict[str, Any] | None = None,
        schema: dict[str, Any] | None = None,
    ) -> Any:
        prompt_path = self.workspace_root / prompt
        prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else prompt
        raw = os.getenv("AURAID2_AGENT_MOCK_JSON")
        if raw:
            data = json.loads(raw)
        else:
            data = {"status": "disabled", "reason": "No model backend configured in MVP"}
        self._validate_minimal(data, schema)
        artifact = self.artifacts.save_json(
            f"agent/{name}.json",
            {"prompt": prompt_text, "images": images or [], "inputs": inputs or {}, "output": data, "schema": schema},
        )
        self.trace.event(
            "agent.call",
            name=name,
            inputs={"prompt": prompt, "images": images or [], "inputs": inputs or {}, "schema": schema},
            outputs=data,
            artifacts=[artifact],
        )
        return SimpleNamespace(**data)

    def _validate_minimal(self, data: dict[str, Any], schema: dict[str, Any] | None) -> None:
        if not schema:
            return
        required = schema.get("required", [])
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Agent output missing required fields: {missing}")
