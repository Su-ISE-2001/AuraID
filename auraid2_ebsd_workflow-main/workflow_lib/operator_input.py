from __future__ import annotations

import math


def prompt_float(prompt: str) -> float:
    value = input(prompt).strip()
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("value must be finite")
    return result


def prompt_duration_seconds(prompt: str) -> float:
    value = input(prompt).strip()
    if ":" not in value:
        seconds = float(value)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("duration must be positive")
        return seconds

    parts = value.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError("duration must be seconds, MM:SS, or HH:MM:SS")
    numbers = [int(part) for part in parts]
    if any(number < 0 for number in numbers):
        raise ValueError("duration cannot be negative")
    if len(numbers) == 2:
        minutes, seconds = numbers
        hours = 0
    else:
        hours, minutes, seconds = numbers
    if minutes >= 60 or seconds >= 60:
        raise ValueError("minutes and seconds must be below 60")
    total = float(hours * 3600 + minutes * 60 + seconds)
    if total <= 0:
        raise ValueError("duration must be positive")
    return total


def prompt_yes_no(prompt: str) -> bool:
    value = input(prompt).strip().casefold()
    if value in {"y", "yes"}:
        return True
    if value in {"n", "no"}:
        return False
    raise ValueError("response must be yes/y or no/n")


def prompt_detector_move_result(prompt: str) -> str:
    value = input(prompt).strip().casefold().replace("-", "_").replace(" ", "_")
    aliases = {
        "complete": "complete_clear",
        "complete_clear": "complete_clear",
        "stop": "stopped_by_operator",
        "stopped": "stopped_by_operator",
        "stopped_by_operator": "stopped_by_operator",
        "abort": "abort",
    }
    if value not in aliases:
        raise ValueError("response must be complete, stopped, or abort")
    return aliases[value]
