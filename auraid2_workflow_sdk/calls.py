from __future__ import annotations

import traceback
from typing import Any, Callable


class PythonCaller:
    def __init__(self, trace) -> None:
        self.trace = trace

    def python(self, name: str, fn: Callable[..., Any], **kwargs: Any) -> Any:
        try:
            result = fn(**kwargs)
            self.trace.event("python.call", name=name, inputs=self._safe(kwargs), outputs=self._safe_result(result))
            return result
        except Exception as exc:
            self.trace.event(
                "python.call",
                name=name,
                status="error",
                inputs=self._safe(kwargs),
                diagnostics={"error": str(exc), "traceback": traceback.format_exc()},
            )
            raise

    def _safe(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {k: self._safe(v) for k, v in value.items()}
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        if isinstance(value, (list, tuple)):
            return [self._safe(v) for v in value]
        return repr(value)

    def _safe_result(self, value: Any) -> dict[str, Any]:
        return {"result": self._safe(value)}
