from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class WorkflowFail(Exception):
    def __init__(self, reason: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details or {}


class WorkflowAbort(Exception):
    def __init__(self, reason: str = "aborted", details: dict[str, Any] | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details or {}


@dataclass
class WorkflowResult:
    status: str
    data: dict[str, Any] = field(default_factory=dict)
