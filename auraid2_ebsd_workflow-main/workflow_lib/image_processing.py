from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def calculate_laplacian_sharpness(image_path: str | Path) -> float:
    data = np.fromfile(Path(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise ValueError(f"Cannot read detector image: {image_path}")
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def rotate_quarter_turn(image_path: str | Path, angle_deg: int) -> Image.Image:
    if angle_deg not in {0, 90, 180, 270}:
        raise ValueError("angle_deg must be 0, 90, 180, or 270")
    image = Image.open(image_path).convert("RGB")
    if angle_deg == 0:
        return image.copy()
    return image.rotate(angle_deg, expand=True)
