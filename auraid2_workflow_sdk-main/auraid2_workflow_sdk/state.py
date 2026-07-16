from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class StateStore:
    def __init__(self, run_dir: Path, trace) -> None:
        self.run_dir = run_dir
        self.state_dir = run_dir / "state"
        self.checkpoint_dir = self.state_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.trace = trace
        self.data: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.trace.event("state.patch", name=key, state_patch={key: value})

    def patch(self, patch: dict[str, Any]) -> None:
        self.data.update(patch)
        self.trace.event("state.patch", state_patch=patch)

    def snapshot(self, name: str) -> Path:
        path = self.checkpoint_dir / f"{name}.json"
        path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.trace.event("checkpoint", name=name, outputs={"path": str(path.relative_to(self.run_dir))})
        return path

    def restore(self, name: str) -> None:
        path = self.checkpoint_dir / f"{name}.json"
        self.data = json.loads(path.read_text(encoding="utf-8"))
        self.trace.event("checkpoint", name=f"restore:{name}", outputs={"path": str(path.relative_to(self.run_dir))})

    def save_final(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "final.json").write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
