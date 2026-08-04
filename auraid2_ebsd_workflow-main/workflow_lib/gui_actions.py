from __future__ import annotations

from pathlib import Path


def click_control(ctx, control_name: str, *, button: str = "left", name: str | None = None):
    rect = ctx.config.control(control_name)
    x, y = rect_center(rect)
    return ctx.gui.click(
        x,
        y,
        button=button,
        name=name or f"click_{control_name}",
    )


def move_to_control(ctx, control_name: str, *, name: str | None = None):
    rect = ctx.config.control(control_name)
    x, y = rect_center(rect)
    return ctx.gui.move(
        x,
        y,
        name=name or f"move_to_{control_name}",
    )


def click_region_point(
    ctx,
    region_name: str,
    x: float,
    y: float,
    *,
    name: str,
):
    if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
        raise ValueError("region point coordinates must be between 0 and 1")
    left, top, right, bottom = (
        float(value) for value in ctx.config.region(region_name)
    )
    screen_x = left + x * (right - left)
    screen_y = top + y * (bottom - top)
    return ctx.gui.click(screen_x, screen_y, name=name)


def replace_control_text(
    ctx,
    control_name: str,
    value: str | int | float,
    *,
    wait_s: float = 0.0,
    name: str | None = None,
) -> None:
    action_name = name or f"set_{control_name}"
    click_control(ctx, control_name, name=f"{action_name}:focus")
    hotkey(ctx, "ctrl", "a", name=f"{action_name}:select_all")
    type_text(ctx, str(value), name=f"{action_name}:type")
    press(ctx, "enter", name=f"{action_name}:commit")
    wait_chunked(ctx, wait_s, name=f"{action_name}:wait")


def choose_combo_index(
    ctx,
    control_name: str,
    index: int,
    *,
    wait_s: float = 0.0,
    name: str | None = None,
) -> None:
    if index < 0:
        raise ValueError("combo index cannot be negative")
    action_name = name or f"choose_{control_name}"
    click_control(ctx, control_name, name=f"{action_name}:open")
    press(ctx, "home", name=f"{action_name}:home")
    if index:
        press(ctx, "down", presses=index, name=f"{action_name}:down")
    press(ctx, "enter", name=f"{action_name}:commit")
    wait_chunked(ctx, wait_s, name=f"{action_name}:wait")


def hotkey(ctx, *keys: str, name: str = "hotkey"):
    return ctx.gui.action(
        {"type": "hotkey", "keys": list(keys)},
        name=name,
    )


def press(ctx, key: str, *, presses: int = 1, name: str | None = None):
    return ctx.gui.action(
        {"type": "press", "key": key, "presses": presses},
        name=name or f"press_{key}",
    )


def type_text(ctx, text: str, *, name: str = "type_text"):
    return ctx.gui.action(
        {"type": "type_text", "text": text},
        name=name,
    )


def right_click_region_center(ctx, region_name: str, *, name: str):
    x, y = rect_center(ctx.config.region(region_name))
    return ctx.gui.click(x, y, button="right", name=name)


def wait_chunked(ctx, seconds: float, *, name: str, chunk_s: float = 30.0) -> None:
    remaining = max(0.0, float(seconds))
    part = 0
    while remaining > 0:
        part += 1
        duration = min(chunk_s, remaining)
        ctx.gui.wait(duration, name=f"{name}:{part}")
        remaining -= duration


def rect_center(rect) -> tuple[float, float]:
    left, top, right, bottom = (float(value) for value in rect)
    return (left + right) / 2.0, (top + bottom) / 2.0


def safe_export_name(sample_name: str, timestamp: str, extension: str) -> str:
    invalid = '<>:"/\\|?*'
    clean = "".join("_" if char in invalid else char for char in sample_name)
    clean = clean.replace("..", "_").strip(" ._") or "sample"
    suffix = extension if extension.startswith(".") else f".{extension}"
    return f"{clean}_{timestamp}{suffix}"


def absolute_export_path(directory: Path, filename: str) -> Path:
    if not directory.is_dir():
        raise ValueError(f"export directory does not exist: {directory}")
    return (directory / filename).resolve()
