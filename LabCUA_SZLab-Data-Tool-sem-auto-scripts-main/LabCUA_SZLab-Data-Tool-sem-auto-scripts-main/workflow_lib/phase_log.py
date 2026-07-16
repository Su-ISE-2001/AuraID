"""Structured phase banners for workflow.log and trace events."""

from __future__ import annotations

import time
from contextlib import contextmanager
from logging import Logger
from typing import Any, Iterator


_BANNER = "=" * 78


class PhaseLogger:
    """Emit clear START/END markers so workflow.log can be read by stage."""

    def __init__(self, logger: Logger, ctx: Any | None = None) -> None:
        self.logger = logger
        self.ctx = ctx
        self._counter = 0
        self._stack: list[tuple[str, str, float, dict[str, Any]]] = []

    def _trace(self, event: str, outputs: dict[str, Any]) -> None:
        if self.ctx is None:
            return
        try:
            self.ctx.trace.event(event, outputs=outputs)
        except Exception:
            return

    def begin(self, phase_id: str, title: str, **meta: Any) -> str:
        self._counter += 1
        stage = self._counter
        meta = {k: v for k, v in meta.items() if v is not None}
        label = f"[PHASE {stage:02d} START] {phase_id} | {title}"
        self.logger.info(_BANNER)
        self.logger.info(label)
        if meta:
            self.logger.info(f"[PHASE META] {meta}")
        self.logger.info(_BANNER)
        self._stack.append((phase_id, title, time.monotonic(), meta))
        self._trace(
            "workflow.phase.start",
            {"stage": stage, "phase_id": phase_id, "title": title, **meta},
        )
        return phase_id

    def end(self, phase_id: str, title: str | None = None, *, status: str = "ok", **meta: Any) -> None:
        started = None
        if self._stack and self._stack[-1][0] == phase_id:
            pid, stored_title, t0, start_meta = self._stack.pop()
            title = title or stored_title
            started = time.monotonic() - t0
            meta = {**start_meta, **{k: v for k, v in meta.items() if v is not None}}
        else:
            meta = {k: v for k, v in meta.items() if v is not None}

        stage = self._counter
        duration_s = round(started, 2) if started is not None else None
        label = f"[PHASE {stage:02d} END]   {phase_id} | {title or phase_id} | status={status}"
        if duration_s is not None:
            label += f" | duration={duration_s}s"
        self.logger.info(_BANNER)
        self.logger.info(label)
        if meta:
            self.logger.info(f"[PHASE META] {meta}")
        self.logger.info(_BANNER)
        self._trace(
            "workflow.phase.end",
            {
                "stage": stage,
                "phase_id": phase_id,
                "title": title or phase_id,
                "status": status,
                "duration_s": duration_s,
                **meta,
            },
        )

    @contextmanager
    def phase(self, phase_id: str, title: str, **meta: Any) -> Iterator[None]:
        self.begin(phase_id, title, **meta)
        try:
            yield
        except Exception as exc:
            self.end(phase_id, title, status="error", error=str(exc))
            raise
        else:
            self.end(phase_id, title, status="ok")
