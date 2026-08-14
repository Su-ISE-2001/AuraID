from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .gui import (
    capture_desktop_bgr,
    click_desktop_point,
    ctrl_click_desktop_point,
    find_and_focus_window,
    hover_desktop_point,
    paste_text_desktop_point,
    primary_screen_size,
    replace_numeric_text_desktop_point,
    right_click_desktop_point,
    scroll_desktop_point,
    set_clipboard_text,
)


@dataclass
class LiveDesktop:
    """Windows providers used by all registered xTALView functions."""

    window_title: str = "xTALView"

    def prepare(
        self,
        reference_size_px: tuple[int, int],
        *,
        allow_scaled_profile: bool = False,
    ) -> dict[str, Any]:
        window = find_and_focus_window(self.window_title)
        screen = primary_screen_size()
        if screen != reference_size_px and not allow_scaled_profile:
            raise RuntimeError(
                f"Primary screen {screen} does not match calibrated xTALView layout {reference_size_px}"
            )
        left, top, right, bottom = window["window_bbox_px"]
        if left > 2 or top > 2 or right < screen[0] - 2 or bottom < int(screen[1] * 0.90):
            raise RuntimeError(
                f"xTALView is not maximized in the calibrated layout: {(left, top, right, bottom)}"
            )
        return {
            **window,
            "screen_size_px": screen,
            "reference_size_px": reference_size_px,
            "scaled_profile": screen != reference_size_px,
            "layout_verified": True,
        }

    @staticmethod
    def screenshot():
        return capture_desktop_bgr()

    @staticmethod
    def click(x: int, y: int) -> None:
        click_desktop_point(x, y)

    @staticmethod
    def hover(x: int, y: int) -> None:
        hover_desktop_point(x, y)

    @staticmethod
    def right_click(x: int, y: int) -> None:
        right_click_desktop_point(x, y)

    @staticmethod
    def phase_click(x: int, y: int, additive: bool) -> None:
        (ctrl_click_desktop_point if additive else click_desktop_point)(x, y)

    @staticmethod
    def scroll(x: int, y: int, delta: int) -> None:
        scroll_desktop_point(x, y, delta)

    @staticmethod
    def enter_numeric(x: int, y: int, value: str) -> None:
        replace_numeric_text_desktop_point(x, y, value)

    @staticmethod
    def copy_text(value: str) -> None:
        set_clipboard_text(value)

    @staticmethod
    def paste_text(x: int, y: int, value: str) -> None:
        paste_text_desktop_point(x, y, value)


__all__ = ["LiveDesktop"]
