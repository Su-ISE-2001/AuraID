from __future__ import annotations

from pathlib import Path
import sys


def _add_local_sdk_to_path() -> None:
    """Locate the SDK in both source-checkout and standalone layouts."""

    project_root = Path(__file__).resolve().parent
    candidates = (
        project_root.parent / "auraid2_workflow_sdk-main",
        project_root.parent / "auraid2_workflow_sdk",
        project_root / "auraid2_workflow_sdk-main",
        project_root / "auraid2_workflow_sdk",
    )
    for sdk_root in candidates:
        if (sdk_root / "auraid2_workflow_sdk" / "runner.py").is_file():
            sdk_path = str(sdk_root)
            if sdk_path not in sys.path:
                sys.path.insert(0, sdk_path)
            return


_add_local_sdk_to_path()

try:
    from auraid2_workflow_sdk.runner import main
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "AuraID2 workflow SDK was not found. Keep this project next to "
        "auraid2_workflow_sdk-main or install auraid2_workflow_sdk."
    ) from exc


if __name__ == "__main__":
    main()
