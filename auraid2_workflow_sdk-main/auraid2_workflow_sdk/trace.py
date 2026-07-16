from __future__ import annotations

import json
import time
import traceback
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int((time.time() % 1) * 1000):03d}Z"


class TraceRecorder:
    def __init__(self, run_id: str, run_dir: Path) -> None:
        self.run_id = run_id
        self.run_dir = run_dir
        self.path = run_dir / "run.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stack: list[str] = []
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"evt_{self._counter:06d}"

    def event(
        self,
        event_type: str,
        name: str | None = None,
        status: str = "ok",
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        artifacts: list[Any] | None = None,
        diagnostics: dict[str, Any] | None = None,
        state_patch: dict[str, Any] | None = None,
        ts_start: str | None = None,
    ) -> dict[str, Any]:
        event = {
            "id": self._next_id(),
            "run_id": self.run_id,
            "parent_id": self._stack[-1] if self._stack else None,
            "type": event_type,
            "name": name,
            "ts_start": ts_start or now_iso(),
            "ts_end": now_iso(),
            "status": status,
            "inputs": inputs or {},
            "outputs": outputs or {},
            "state_patch": state_patch or {},
            "artifacts": artifacts or [],
            "diagnostics": diagnostics or {},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    @contextmanager
    def span(self, name: str, meta: dict[str, Any] | None = None) -> Iterator[None]:
        span_id = self._next_id()
        parent_id = self._stack[-1] if self._stack else None
        start_event = {
            "id": span_id,
            "run_id": self.run_id,
            "parent_id": parent_id,
            "type": "span.start",
            "name": name,
            "ts_start": now_iso(),
            "ts_end": now_iso(),
            "status": "ok",
            "inputs": meta or {},
            "outputs": {},
            "state_patch": {},
            "artifacts": [],
            "diagnostics": {},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(start_event, ensure_ascii=False) + "\n")
        self._stack.append(span_id)
        try:
            yield
            self.event("span.end", name=name, outputs={"span_id": span_id})
        except Exception as exc:
            self.event(
                "span.end",
                name=name,
                status="error",
                outputs={"span_id": span_id},
                diagnostics={"error": str(exc), "traceback": traceback.format_exc()},
            )
            raise
        finally:
            if self._stack and self._stack[-1] == span_id:
                self._stack.pop()

    def new_run_id(self) -> str:
        return "run_" + uuid.uuid4().hex[:12]
