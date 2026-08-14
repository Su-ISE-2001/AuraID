from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class OcrToken:
    text: str
    confidence: float
    bbox_px: tuple[int, int, int, int]

    @property
    def center_px(self) -> tuple[float, float]:
        left, top, right, bottom = self.bbox_px
        return ((left + right) / 2.0, (top + bottom) / 2.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhaseRow:
    name: str
    formula: str | None
    row_center_y_px: float
    click_point_px: tuple[int, int]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


OcrProvider = Callable[[np.ndarray, float], list[OcrToken]]


class RapidOcrReader:
    """Lazy local OCR backend returning text boxes in source-image pixels."""

    def __init__(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError(
                "rapidocr_onnxruntime is required for live xTALView OCR; "
                "install the project with: python -m pip install -e ."
            ) from exc
        self._engine = RapidOCR()

    def __call__(self, image_bgr: np.ndarray, scale: float = 1.0) -> list[OcrToken]:
        if not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            raise ValueError("OCR image must be a non-empty numpy array")
        scale = float(scale)
        if scale <= 0:
            raise ValueError("OCR scale must be positive")
        image = image_bgr
        if scale != 1.0:
            image = cv2.resize(
                image_bgr,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
        result, _elapsed = self._engine(image)
        tokens: list[OcrToken] = []
        for box, text, confidence in result or []:
            points = np.asarray(box, dtype=np.float64) / scale
            left = int(math.floor(float(np.min(points[:, 0]))))
            top = int(math.floor(float(np.min(points[:, 1]))))
            right = int(math.ceil(float(np.max(points[:, 0]))))
            bottom = int(math.ceil(float(np.max(points[:, 1]))))
            tokens.append(
                OcrToken(
                    text=str(text).strip(),
                    confidence=float(confidence),
                    bbox_px=(left, top, right, bottom),
                )
            )
        return tokens


def parse_phase_rows(tokens: list[OcrToken], roi_size_px: tuple[int, int]) -> list[PhaseRow]:
    """Parse visible phase-name/formula rows from the Add Phases table OCR."""

    width, height = roi_size_px
    if width <= 0 or height <= 0:
        raise ValueError("roi_size_px must be positive")
    name_tokens = []
    formula_tokens = []
    for token in tokens:
        text = token.text.strip()
        normalized = normalize_phase_text(text)
        center_x, center_y = token.center_px
        if not text or center_y < height * 0.045:
            continue
        if width * 0.07 <= center_x <= width * 0.40:
            if normalized not in {"name", "am"} and not normalized.isdigit():
                name_tokens.append(token)
        elif width * 0.40 < center_x <= width * 0.68:
            if normalized not in {"chemicalformula", "formula"} and not normalized.isdigit():
                formula_tokens.append(token)

    rows: list[PhaseRow] = []
    for name_token in name_tokens:
        _name_x, name_y = name_token.center_px
        candidates = [
            token
            for token in formula_tokens
            if abs(token.center_px[1] - name_y) <= max(8.0, height * 0.02)
        ]
        formula_token = min(candidates, key=lambda token: abs(token.center_px[1] - name_y), default=None)
        rows.append(
            PhaseRow(
                name=name_token.text.strip(),
                formula=None if formula_token is None else formula_token.text.strip(),
                row_center_y_px=float(name_y),
                click_point_px=(int(round(name_token.center_px[0])), int(round(name_y))),
                confidence=round(
                    min(
                        name_token.confidence,
                        1.0 if formula_token is None else formula_token.confidence,
                    ),
                    4,
                ),
            )
        )
    rows.sort(key=lambda row: row.row_center_y_px)
    return rows


def match_phase_targets(
    targets: list[str] | tuple[str, ...],
    rows: list[PhaseRow],
) -> dict[str, list[PhaseRow]]:
    """Match exact formula, full phase name, or base phase name aliases."""

    matches: dict[str, list[PhaseRow]] = {}
    for target in targets:
        normalized_target = normalize_phase_text(target)
        if not normalized_target:
            raise ValueError("Phase targets cannot be blank")
        target_matches = []
        for row in rows:
            aliases = {
                normalize_phase_text(row.name),
                normalize_phase_text(re.sub(r"\s*\([^)]*\)\s*$", "", row.name)),
            }
            if row.formula:
                aliases.add(normalize_phase_text(row.formula))
            if normalized_target in aliases:
                target_matches.append(row)
        matches[str(target)] = target_matches
    return matches


def parse_index_quality(tokens: list[OcrToken]) -> tuple[float, str, float]:
    """Parse one finite Index Quality value from OCR text."""

    candidates: list[tuple[float, str, float]] = []
    pattern = re.compile(r"index\s*quality\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
    for token in tokens:
        match = pattern.search(token.text)
        if match:
            value = float(match.group(1))
            if math.isfinite(value) and value >= 0:
                candidates.append((value, token.text, token.confidence))
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one Index Quality value; found {len(candidates)}")
    return candidates[0]


def normalize_phase_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())
