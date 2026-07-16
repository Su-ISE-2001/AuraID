"""Shared ZEISS Scout-and-Scan screen regions.

All regions are normalized as (left, top, right, bottom) against the full
desktop screenshot.
"""

from __future__ import annotations


# Main VLC camera viewport used by ZEISS SmartShield / visual-light setup.
# This matches the central camera screenshot area in current ZEISS full-screen
# captures, including the black side areas and the sample view.
ZEISS_VLC_IMAGE_REGION: tuple[float, float, float, float] = (0.344271, 0.159048, 0.492708, 0.636190)

# Step 6 right-side preview/target region, kept separate because some older
# flows used the right preview area instead of the central VLC viewport.
ZEISS_STEP6_TARGET_REGION: tuple[float, float, float, float] = (0.70, 0.08, 0.98, 0.82)
