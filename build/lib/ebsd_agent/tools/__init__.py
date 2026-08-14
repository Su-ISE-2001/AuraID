from .detector import register_xtalview_detector_tools
from .file_export import register_xtalview_file_export_tools
from .live_points import register_xtalview_live_points_tools
from .map_acquisition import register_xtalview_map_acquisition_tools
from .runtime import (
    register_xtalview_acquire_new_image_tool,
    register_xtalview_flat_field_calibration_run_tool,
    register_xtalview_processing_tool,
    register_xtalview_stage_tools,
)
from .stage_navigation import register_xtalview_stage_navigation_tool

__all__ = [name for name in globals() if name.startswith("register_")]
