from __future__ import annotations

from typing import Any, Callable


InvokeTool = Callable[[str, dict[str, Any]], dict[str, Any]]


def run_file_export_workflow(*, invoke_tool: InvokeTool) -> dict[str, Any]:
    """Export HDF5 first, reuse its base name for ANG, and acknowledge both."""

    trace: list[dict[str, Any]] = []

    def invoke(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = dict(invoke_tool(name, dict(arguments or {})))
        trace.append({"function": name, "arguments": arguments or {}, "result": result})
        return result

    def require(step: str, result: dict[str, Any], predicate) -> None:
        if not predicate(result):
            raise FileExportWorkflowError(step, result)

    try:
        stage = invoke("xtal_is_map_inspection_stage")
        require("verify_map_inspection_stage", stage, lambda row: row.get("is_current_stage") is True)

        selected_hdf5 = invoke("xtal_select_export_hdf5")
        require("select_export_hdf5", selected_hdf5, _clicked)

        confirmed_hdf5 = invoke("xtal_read_hdf5_save_location_and_confirm")
        require(
            "read_hdf5_save_location_and_confirm",
            confirmed_hdf5,
            lambda row: _clicked(row)
            and row.get("copied") is True
            and bool(row.get("save_location"))
            and bool(row.get("file_name_without_extension")),
        )
        hdf5_save_location = str(confirmed_hdf5["save_location"])
        base_name = str(confirmed_hdf5["file_name_without_extension"])

        hdf5_ok = invoke("xtal_acknowledge_export_success", {"export_format": "hdf5"})
        require("acknowledge_hdf5_success", hdf5_ok, _clicked)

        selected_ang = invoke("xtal_select_export_ang")
        require("select_export_ang", selected_ang, _clicked)

        saved_ang = invoke(
            "xtal_save_ang_using_hdf5_filename",
            {"hdf5_save_location": hdf5_save_location},
        )
        require(
            "save_ang_using_hdf5_filename",
            saved_ang,
            lambda row: _clicked(row)
            and row.get("pasted") is True
            and row.get("file_name_without_extension") == base_name,
        )

        ang_ok = invoke("xtal_acknowledge_export_success", {"export_format": "ang"})
        require("acknowledge_ang_success", ang_ok, _clicked)
        return {
            "workflow": "file_export",
            "status": "success",
            "phase": "FILE_EXPORT_SUCCEEDED",
            "hdf5_save_location": hdf5_save_location,
            "shared_file_name_without_extension": base_name,
            "ang_output_file_name": saved_ang.get("ang_output_file_name"),
            "hdf5_success_observation": hdf5_ok.get("success_observation"),
            "ang_success_observation": ang_ok.get("success_observation"),
            "trace": trace,
            "error": None,
        }
    except FileExportWorkflowError as exc:
        return {
            "workflow": "file_export",
            "status": "failed",
            "phase": "FILE_EXPORT_FAILED",
            "trace": trace,
            "error": {"step": exc.step, "result": exc.result},
        }


def _clicked(result: dict[str, Any]) -> bool:
    return result.get("status") == "success" and result.get("clicked") is True


class FileExportWorkflowError(RuntimeError):
    def __init__(self, step: str, result: dict[str, Any]) -> None:
        super().__init__(step)
        self.step = step
        self.result = result


__all__ = ["run_file_export_workflow"]
