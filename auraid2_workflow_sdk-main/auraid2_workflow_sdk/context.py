from __future__ import annotations

from pathlib import Path

from .agent import AgentClient
from .artifacts import ArtifactManager
from .calls import PythonCaller
from .gui import GuiClient
from .state import StateStore
from .trace import TraceRecorder


class WorkflowContext:
    def __init__(self, config, run_id: str, run_dir: Path) -> None:
        self.config = config
        self.run_id = run_id
        self.run_dir = run_dir
        self.trace = TraceRecorder(run_id, run_dir)
        self.artifacts = ArtifactManager(run_dir, self.trace)
        self.state = StateStore(run_dir, self.trace)
        self.gui = GuiClient(config.runtime("gui_endpoint", "http://127.0.0.1:8765"), config, self.artifacts, self.trace)
        self.agent = AgentClient(config.root, self.artifacts, self.trace)
        self.call = PythonCaller(self.trace)

    def checkpoint(self, name: str) -> None:
        self.state.snapshot(name)

    def log(self, message: str, **data) -> None:
        self.trace.event("log", name=message, outputs=data)
