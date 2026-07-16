from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SDK_ROOT = PROJECT_ROOT.parent / "auraid2_workflow_sdk-main"
if str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from auraid2_workflow_sdk.runner import main


if __name__ == "__main__":
    main()
