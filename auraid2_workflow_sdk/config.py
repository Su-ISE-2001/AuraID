from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class WorkspaceConfig:
    def __init__(self, path: str | Path, data: dict[str, Any]) -> None:
        self.path = Path(path).resolve()
        self.root = self.path.parent
        self.data = data

    @classmethod
    def load(cls, path: str | Path) -> "WorkspaceConfig":
        path = Path(path).resolve()
        text = path.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            try:
                import yaml  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "workspace.yaml is not JSON-compatible and PyYAML is not installed. "
                    "For MVP, keep workspace.yaml JSON-compatible or install pyyaml."
                ) from exc
            data = yaml.safe_load(text)
        return cls(path, data)

    def region(self, name: str) -> list[float]:
        return self.data["regions"][name]

    def control(self, name: str) -> list[float]:
        return self.data["controls"][name]

    def default(self, name: str, fallback: Any = None) -> Any:
        return self.data.get("defaults", {}).get(name, fallback)

    def runtime(self, name: str, fallback: Any = None) -> Any:
        return self.data.get("runtime", {}).get(name, fallback)

    def python_paths(self) -> list[str]:
        return list(self.data.get("python", {}).get("paths", []))

    @property
    def entrypoint(self) -> str:
        return self.data["entrypoint"]
