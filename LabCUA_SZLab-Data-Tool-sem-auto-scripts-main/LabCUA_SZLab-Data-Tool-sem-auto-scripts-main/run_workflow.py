from pathlib import Path
import sys


sdk_root = Path(__file__).resolve().parents[2] / "auraid2_workflow_sdk-main"
if str(sdk_root) not in sys.path:
    sys.path.insert(0, str(sdk_root))

from auraid2_workflow_sdk.runner import main


if __name__ == "__main__":
    main()
