"""Independent xTALView EBSD automation agent."""

__version__ = "0.1.0"

from .config import AgentConfig, load_config
from .controller import WorkflowController

__all__ = ["AgentConfig", "WorkflowController", "__version__", "load_config"]
