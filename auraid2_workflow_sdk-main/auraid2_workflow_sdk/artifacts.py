from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path
from typing import Any


class ArtifactManager:
    def __init__(self, run_dir: Path, trace) -> None:
        self.run_dir = run_dir
        self.root = run_dir / "artifacts"
        self.root.mkdir(parents=True, exist_ok=True)
        self.trace = trace
        self._counter = 0
        self.links: dict[str, str] = {}

    def _artifact(self, kind: str, path: Path, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        self._counter += 1
        return {
            "id": f"art_{self._counter:06d}",
            "kind": kind,
            "path": str(path.relative_to(self.run_dir)),
            "mime": "image/png" if kind == "image" else "application/json",
            "meta": meta or {},
        }

    def save_png_bytes(self, relative_path: str, data: bytes, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        artifact = self._artifact("image", path, meta)
        self.trace.event("artifact.save", name=relative_path, artifacts=[artifact])
        return artifact

    def save_png_base64(self, relative_path: str, data: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.save_png_bytes(relative_path, base64.b64decode(data), meta)

    def save_image(self, relative_path: str, image: Any, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="PNG")
        artifact = self._artifact("image", path, meta)
        self.trace.event("artifact.save", name=relative_path, artifacts=[artifact])
        return artifact

    def save_json(self, relative_path: str, data: Any, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        artifact = self._artifact("json", path, meta)
        self.trace.event("artifact.save", name=relative_path, artifacts=[artifact])
        return artifact

    def copy_file(self, relative_path: str, source: str | Path, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        source = Path(source)
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, path)
        artifact = self._artifact("file", path, meta)
        self.trace.event("artifact.save", name=relative_path, artifacts=[artifact])
        return artifact

    def abs_path(self, artifact: dict[str, Any]) -> Path:
        return self.run_dir / artifact["path"]

    def link(self, name: str, artifact_or_path: dict[str, Any] | str) -> None:
        path = artifact_or_path["path"] if isinstance(artifact_or_path, dict) else artifact_or_path
        self.links[name] = path
        (self.run_dir / "artifact_links.json").write_text(json.dumps(self.links, indent=2), encoding="utf-8")
