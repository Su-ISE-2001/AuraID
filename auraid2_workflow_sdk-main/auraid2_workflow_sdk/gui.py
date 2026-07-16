from __future__ import annotations

import json
import random
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Observation:
    screenshot_path: str
    width: int
    height: int
    crops: dict[str, str]

    def crop(self, name: str) -> str:
        return self.crops[name]


class GuiClient:
    def __init__(self, endpoint: str, config, artifacts, trace) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.config = config
        self.artifacts = artifacts
        self.trace = trace
        self._shot_counter = 0

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"GUI Runtime not reachable at {self.endpoint}: {exc}") from exc

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(self.endpoint + "/health", timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def screenshot(self, target: str = "screen", crops: dict[str, list[float]] | None = None) -> Observation:
        self._shot_counter += 1
        payload = self._post("/screenshot", {"target": target, "crops": crops or {}})
        prefix = f"screenshots/shot_{self._shot_counter:04d}"
        screen_art = self.artifacts.save_png_base64(f"{prefix}.png", payload["screenshot_png_base64"])
        crop_paths: dict[str, str] = {}
        crop_artifacts = []
        for name, crop_payload in payload.get("crops", {}).items():
            art = self.artifacts.save_png_base64(
                f"crops/shot_{self._shot_counter:04d}_{name}.png",
                crop_payload["png_base64"],
                meta={"rect_px": crop_payload.get("rect_px")},
            )
            crop_paths[name] = str(self.artifacts.abs_path(art))
            crop_artifacts.append(art)
        obs = Observation(
            screenshot_path=str(self.artifacts.abs_path(screen_art)),
            width=int(payload["width"]),
            height=int(payload["height"]),
            crops=crop_paths,
        )
        self.trace.event(
            "gui.screenshot",
            inputs={"target": target, "crops": list((crops or {}).keys())},
            outputs={"width": obs.width, "height": obs.height, "screenshot_path": obs.screenshot_path},
            artifacts=[screen_art, *crop_artifacts],
        )
        return obs

    def action(self, action: dict[str, Any], name: str | None = None) -> dict[str, Any]:
        result = self._post("/action", action)
        self.trace.event("gui.action", name=name or action.get("type"), inputs=action, outputs=result)
        return result

    def wait(self, seconds: float, name: str = "wait") -> dict[str, Any]:
        return self.action({"type": "wait", "seconds": seconds}, name=name)

    def click(self, x: float, y: float, button: str = "left", name: str | None = None) -> dict[str, Any]:
        return self.action({"type": "click", "at": {"space": "screen_norm", "x": x, "y": y}, "button": button}, name=name)

    def double_click(self, x: float, y: float, button: str = "left", name: str | None = None) -> dict[str, Any]:
        return self.action({"type": "double_click", "at": {"space": "screen_norm", "x": x, "y": y}, "button": button}, name=name)

    def move(self, x: float, y: float, name: str | None = None) -> dict[str, Any]:
        return self.action({"type": "move", "at": {"space": "screen_norm", "x": x, "y": y}}, name=name)

    def scroll(self, x: float, y: float, clicks: int, name: str | None = None) -> dict[str, Any]:
        return self.action({"type": "scroll", "at": {"space": "screen_norm", "x": x, "y": y}, "clicks": clicks}, name=name)

    def drag(
        self,
        start: dict[str, Any],
        end: dict[str, Any],
        duration: float = 1.0,
        button: str = "left",
        name: str | None = None,
    ) -> dict[str, Any]:
        return self.action({"type": "drag", "start": start, "end": end, "duration": duration, "button": button}, name=name)

    def click_rect(self, control_name: str, sample: str = "random", name: str | None = None) -> dict[str, Any]:
        x, y = self._sample_rect(self.config.control(control_name), sample)
        return self.click(x, y, name=name or f"click_{control_name}")

    def double_click_rect(self, control_name: str, sample: str = "random", name: str | None = None) -> dict[str, Any]:
        x, y = self._sample_rect(self.config.control(control_name), sample)
        return self.double_click(x, y, name=name or f"double_click_{control_name}")

    def scroll_rect(self, control_name: str, clicks: int, sample: str = "random", name: str | None = None) -> dict[str, Any]:
        x, y = self._sample_rect(self.config.control(control_name), sample)
        return self.scroll(x, y, clicks=clicks, name=name or f"scroll_{control_name}")

    def double_click_region(
        self,
        region: str,
        x: float,
        y: float,
        space: str = "region_norm",
        name: str | None = None,
    ) -> dict[str, Any]:
        if space == "region_norm":
            left, top, right, bottom = self.config.region(region)
            x = left + x * (right - left)
            y = top + y * (bottom - top)
        elif space != "screen_norm":
            raise ValueError(f"Unsupported region click space: {space}")
        return self.double_click(x, y, name=name or f"double_click_{region}")

    def _sample_rect(self, rect: list[float], sample: str) -> tuple[float, float]:
        left, top, right, bottom = rect
        if sample == "center":
            return (left + right) / 2, (top + bottom) / 2
        return random.uniform(left, right), random.uniform(top, bottom)

    def open_image(self, path: str | Path):
        from PIL import Image

        return Image.open(path).convert("RGB")
