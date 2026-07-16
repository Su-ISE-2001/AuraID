from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any
from urllib import error, request

from PIL import Image


def sem_crop_region(width: int, height: int) -> tuple[float, float, float, float]:
    """Same crop as legacy find_cluster / select_sample_from_sem."""
    return (5 / width, 134 / height, 1222 / width, 980 / height)


def map_crop_point_to_screen(
    crop_x: float,
    crop_y: float,
    crop_region: tuple[float, float, float, float],
    screen_width: int,
    screen_height: int,
) -> tuple[float, float]:
    left, top, _, _ = crop_region
    x1 = left * screen_width
    y1 = top * screen_height
    return (x1 + crop_x) / screen_width, (y1 + crop_y) / screen_height


class ClusterLocateAgent:
    """LocateAnything-backed cluster center finder for find_cluster."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx
        block = getattr(getattr(ctx, "config", None), "data", {}).get("cluster_locate_model", {})
        self.config = block if isinstance(block, dict) else {}
        self.mode = str(self._get("mode", "disabled")).lower()
        self.provider = str(self._get("provider", "locate_anything")).lower()
        self.endpoint = str(
            self._get("endpoint", "https://dock-enlarge-door-terms.trycloudflare.com/predict/json")
        )
        self.model = str(self._get("model", "Qwen3.6-27B"))
        self.prompt = str(
            self._get("prompt", "the center of the densest powder particle cluster")
        )
        self.task = str(self._get("task", "ground_gui"))
        self.output_type = str(self._get("output_type", "point"))
        self.generation_mode = str(self._get("generation_mode", "hybrid"))
        self.temperature = float(self._get("temperature", 0.0))
        self.max_tokens = int(self._get("max_tokens", 512))
        self.timeout_s = float(self._get("timeout_s", 60.0))
        self.min_confidence = float(self._get("min_confidence", 0.5))
        self.fallback = bool(self._get("fallback", True))
        self.quiet = bool(self._get("quiet", True))
        self.console_log = bool(self._get("console_log", True))

    @classmethod
    def from_collector(cls, collector) -> ClusterLocateAgent | None:
        ctx = getattr(collector, "ctx", None)
        if ctx is None:
            return None
        return cls(ctx)

    def is_enabled(self) -> bool:
        return self.mode not in {"disabled", "off", "none", "opencv"}

    def locate_from_screenshot(
        self,
        screenshot,
        *,
        crop_region: tuple[float, float, float, float] | None = None,
        output_dir: str | Path | None = None,
    ) -> tuple[float | None, float | None]:
        if not self.is_enabled():
            return None, None

        width, height = screenshot.width, screenshot.height
        region = crop_region or sem_crop_region(width, height)
        cropped = self._crop_image(screenshot, region)
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            cropped.save(out / "cluster_locate_crop.png")

        try:
            crop_x, crop_y, confidence, reason, response = self._request_locate(cropped)
        except Exception as exc:
            self._trace("cluster_locate.error", {"error": str(exc), "endpoint": self.endpoint})
            self._log("error", error=str(exc), endpoint=self.endpoint)
            return None, None
        if confidence is not None and confidence < self.min_confidence:
            self._trace(
                "cluster_locate.low_confidence",
                {
                    "confidence": confidence,
                    "min_confidence": self.min_confidence,
                    "reason": reason,
                },
            )
            self._log("low_confidence", confidence=confidence, min_confidence=self.min_confidence, reason=reason)
            return None, None

        sample_x, sample_y = map_crop_point_to_screen(crop_x, crop_y, region, width, height)
        self._log(
            "success",
            sample_x=round(sample_x, 6),
            sample_y=round(sample_y, 6),
            confidence=confidence,
            reason=reason,
            source=f"{self.provider}:{self.endpoint}",
        )
        self._trace(
            "cluster_locate.success",
            {
                "crop_x": crop_x,
                "crop_y": crop_y,
                "sample_x": sample_x,
                "sample_y": sample_y,
                "crop_region": list(region),
                "screen_size": [width, height],
                "parsed_count": len(response.get("parsed") or []),
                "elapsed_ms": response.get("elapsed_ms"),
                "confidence": confidence,
                "reason": reason,
            },
        )
        if output_dir is not None:
            self._save_artifact(Path(output_dir), cropped, response, sample_x, sample_y, confidence, reason)
        return sample_x, sample_y

    def locate_from_crop_image(
        self,
        crop_image: Image.Image,
        *,
        screen_width: int,
        screen_height: int,
        crop_region: tuple[float, float, float, float] | None = None,
        output_dir: str | Path | None = None,
    ) -> tuple[float | None, float | None]:
        """Test helper: crop already extracted; map back with known screen size."""
        region = crop_region or sem_crop_region(screen_width, screen_height)
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            crop_image.save(Path(output_dir) / "cluster_locate_crop.png")

        try:
            crop_x, crop_y, confidence, reason, response = self._request_locate(crop_image)
        except Exception as exc:
            self._trace("cluster_locate.error", {"error": str(exc)})
            return None, None
        if confidence is not None and confidence < self.min_confidence:
            self._trace(
                "cluster_locate.low_confidence",
                {
                    "confidence": confidence,
                    "min_confidence": self.min_confidence,
                    "reason": reason,
                },
            )
            return None, None

        sample_x, sample_y = map_crop_point_to_screen(crop_x, crop_y, region, screen_width, screen_height)
        if output_dir is not None:
            self._save_artifact(Path(output_dir), crop_image, response, sample_x, sample_y, confidence, reason)
        return sample_x, sample_y

    def _crop_image(self, screenshot, crop_region: tuple[float, float, float, float]) -> Image.Image:
        left, top, right, bottom = crop_region
        x1 = int(left * screenshot.width)
        y1 = int(top * screenshot.height)
        x2 = int(right * screenshot.width)
        y2 = int(bottom * screenshot.height)
        return screenshot.crop((x1, y1, x2, y2))

    def _request_locate(self, image: Image.Image) -> tuple[float, float, float | None, str | None, dict[str, Any]]:
        if self._uses_openai_chat():
            return self._request_locate_with_openai_chat(image)
        return self._request_locate_with_locate_anything(image)

    def _request_locate_with_locate_anything(
        self,
        image: Image.Image,
    ) -> tuple[float, float, float | None, str | None, dict[str, Any]]:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = {
            "image_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
            "task": self.task,
            "prompt": self.prompt,
            "output_type": self.output_type,
            "generation_mode": self.generation_mode,
            "temperature": self.temperature,
            "quiet": self.quiet,
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("CLUSTER_LOCATE_API_KEY") or os.getenv("LOCATE_ANYTHING_API_KEY")
        if api_key:
            headers["X-API-Key"] = api_key

        req = request.Request(self.endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Cluster locate HTTP {exc.code}: {detail}") from exc

        if not isinstance(raw, dict) or not raw.get("ok", True):
            raise RuntimeError(f"Cluster locate bad response: {raw}")

        crop_x, crop_y = self._parse_point(raw, image.width, image.height)
        return crop_x, crop_y, None, None, raw

    def _request_locate_with_openai_chat(
        self,
        image: Image.Image,
    ) -> tuple[float, float, float | None, str | None, dict[str, Any]]:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        image_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
        prompt = self._build_chat_prompt()
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv("CLUSTER_LOCATE_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("QWEN_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = request.Request(self.endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Cluster locate(openai chat) HTTP {exc.code}: {detail}") from exc

        parsed = self._parse_chat_response(raw)
        crop_x, crop_y = self._parse_point(parsed, image.width, image.height)
        confidence = self._safe_float(parsed.get("confidence"))
        reason = parsed.get("reason")
        return crop_x, crop_y, confidence, str(reason) if reason is not None else None, {
            "chat_raw": raw,
            "parsed": parsed,
        }

    def _parse_point(self, response: dict[str, Any], crop_width: int, crop_height: int) -> tuple[float, float]:
        coord_type = str(response.get("coord_type", "")).strip().lower()
        if "x" in response and "y" in response and coord_type in {"normalized", "norm", "ratio"}:
            x = max(0.0, min(1.0, float(response["x"]))) * crop_width
            y = max(0.0, min(1.0, float(response["y"]))) * crop_height
            return x, y
        if "x" in response and "y" in response and coord_type in {"pixel", "pixels"}:
            x = max(0.0, min(float(crop_width - 1), float(response["x"])))
            y = max(0.0, min(float(crop_height - 1), float(response["y"])))
            return x, y

        parsed = response.get("parsed") or []
        points: list[tuple[float, float]] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            if "x" in item and "y" in item:
                points.append((float(item["x"]), float(item["y"])))
            elif {"x1", "y1", "x2", "y2"}.issubset(item.keys()):
                cx = (float(item["x1"]) + float(item["x2"])) / 2.0
                cy = (float(item["y1"]) + float(item["y2"])) / 2.0
                points.append((cx, cy))

        if not points:
            raise RuntimeError(f"Cluster locate returned no point: {response.get('raw_answer', response)}")

        if len(points) == 1:
            return points[0]

        # Multiple points: use centroid (logged via trace metadata).
        cx = sum(p[0] for p in points) / len(points)
        cy = sum(p[1] for p in points) / len(points)
        self._trace(
            "cluster_locate.multi_point",
            {"count": len(points), "centroid": [cx, cy], "crop_size": [crop_width, crop_height]},
        )
        return cx, cy

    def _uses_openai_chat(self) -> bool:
        endpoint = self.endpoint.rstrip("/")
        return endpoint.endswith("/v1/chat/completions") or self.provider in {
            "qwen_openai",
            "qwen_chat",
            "openai_chat",
            "openai_compatible",
        }

    def _build_chat_prompt(self) -> str:
        return (
            "You are assisting SU8600 SEM scanning automation.\n"
            "The image is a cropped SEM field of view.\n"
            "Samples may be clustered OR region-like (smooth metal sheet, filament-like structures across the whole view, irregular non-cluster patterns).\n"
            "Choose a stable representative center for recentering the stage/view, not necessarily a cluster centroid.\n"
            "Avoid border-touching artifacts and tiny noise.\n"
            f"Target hint: {self.prompt}\n"
            "Return strict JSON only:\n"
            '{"x": <number>, "y": <number>, "coord_type": <"normalized"|"pixel">, "confidence": <0..1>, "reason": <string>}'
        )

    @staticmethod
    def _parse_chat_response(raw: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, dict):
            return {}
        text = raw.get("response") or raw.get("text") or raw.get("output") or raw.get("message")
        if text is None and isinstance(raw.get("choices"), list) and raw["choices"]:
            choice0 = raw["choices"][0]
            if isinstance(choice0, dict):
                message = choice0.get("message")
                if isinstance(message, dict):
                    text = message.get("content")
                    if text is None:
                        text = message.get("reasoning")
        if isinstance(text, list):
            parts: list[str] = []
            for item in text:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            text = "".join(parts)
        if isinstance(text, dict):
            return text
        return ClusterLocateAgent._extract_json(str(text) if text is not None else "")

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        text = text.strip()
        if not text:
            return {}
        try:
            maybe = json.loads(text)
            if isinstance(maybe, dict):
                return maybe
        except Exception:
            pass
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {}
        try:
            maybe = json.loads(text[start : end + 1])
            return maybe if isinstance(maybe, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _get(self, key: str, default: Any) -> Any:
        if key in self.config:
            return self.config[key]
        return self.ctx.config.default(f"cluster_locate_model_{key}", default)

    def _trace(self, name: str, payload: dict[str, Any]) -> None:
        trace = getattr(self.ctx, "trace", None)
        if trace is not None:
            trace.event(name, inputs=payload)

    def _log(self, event: str, **fields: Any) -> None:
        if not self.console_log:
            return
        parts = " | ".join(f"{k}={fields[k]}" for k in fields)
        print(f"[ClusterLocateAgent] event={event} | {parts}")

    def _save_artifact(
        self,
        output_dir: Path,
        crop_image: Image.Image,
        response: dict[str, Any],
        sample_x: float,
        sample_y: float,
        confidence: float | None,
        reason: str | None,
    ) -> None:
        artifact = {
            "provider": self.provider,
            "model": self.model,
            "endpoint": self.endpoint,
            "prompt": self.prompt,
            "task": self.task,
            "output_type": self.output_type,
            "response": {k: response.get(k) for k in ("ok", "parsed", "raw_answer", "elapsed_ms", "image_width", "image_height")},
            "mapped_click": {"x": sample_x, "y": sample_y},
            "confidence": confidence,
            "reason": reason,
        }
        (output_dir / "cluster_locate_result.json").write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        marked = crop_image.copy()
        parsed = response.get("parsed") or []
        if parsed and "x" in parsed[0] and "y" in parsed[0]:
            from PIL import ImageDraw

            draw = ImageDraw.Draw(marked)
            px, py = float(parsed[0]["x"]), float(parsed[0]["y"])
            r = 12
            draw.ellipse((px - r, py - r, px + r, py + r), outline="red", width=3)
        marked.save(output_dir / "cluster_locate_marked.png")


class _OfflineClusterLocateAgent(ClusterLocateAgent):
    """Minimal agent for offline tests without WorkflowContext."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.ctx = None
        self.config = config or {}
        self.mode = str(self.config.get("mode", "hybrid"))
        self.provider = str(self.config.get("provider", "locate_anything"))
        self.endpoint = str(
            self.config.get("endpoint", "https://dock-enlarge-door-terms.trycloudflare.com/predict/json")
        )
        self.model = str(self.config.get("model", "Qwen3.6-27B"))
        self.prompt = str(self.config.get("prompt", "the center of the densest powder particle cluster"))
        self.task = str(self.config.get("task", "ground_gui"))
        self.output_type = str(self.config.get("output_type", "point"))
        self.generation_mode = str(self.config.get("generation_mode", "hybrid"))
        self.temperature = float(self.config.get("temperature", 0.0))
        self.max_tokens = int(self.config.get("max_tokens", 512))
        self.timeout_s = float(self.config.get("timeout_s", 60.0))
        self.min_confidence = float(self.config.get("min_confidence", 0.5))
        self.fallback = bool(self.config.get("fallback", True))
        self.quiet = bool(self.config.get("quiet", True))

    def _get(self, key: str, default: Any) -> Any:
        return self.config.get(key, default)

    def _trace(self, name: str, payload: dict[str, Any]) -> None:
        print(f"[{name}] {json.dumps(payload, ensure_ascii=False)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test cluster locate on a cropped SEM image.")
    parser.add_argument(
        "--image",
        default=(
            "/data/wangzhihui/zaq/auraid2_workflow_sdk-main-20260525/"
            "LabCUA_SZLab-Data-Tool-sem-auto-scripts-main/LabCUA_SZLab-Data-Tool-sem-auto-scripts-main/"
            "su8600/output/20260525182727_find_particle/step1_cropped.png"
        ),
    )
    parser.add_argument("--screen-width", type=int, default=3840)
    parser.add_argument("--screen-height", type=int, default=1080)
    parser.add_argument("--output-dir", default="su8600/output/cluster_locate_test")
    args = parser.parse_args()

    agent = _OfflineClusterLocateAgent({"mode": "hybrid"})
    crop = Image.open(args.image)
    region = sem_crop_region(args.screen_width, args.screen_height)
    x, y = agent.locate_from_crop_image(
        crop,
        screen_width=args.screen_width,
        screen_height=args.screen_height,
        crop_region=region,
        output_dir=args.output_dir,
    )
    print(f"crop_region={region}")
    if x is None or y is None:
        print("mapped_click=None (locate failed)")
        raise SystemExit(1)
    print(f"mapped_click=({x:.6f}, {y:.6f})")
    if x is not None:
        px = int(x * args.screen_width)
        py = int(y * args.screen_height)
        print(f"mapped_pixels=({px}, {py})")
