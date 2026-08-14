from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from ebsd_agent.observations import (
    FullInsertCollisionConfig,
    analyze_full_insert_collision,
)


class EbsdFullHoverCollisionTests(unittest.TestCase):
    def test_clear_synthetic_gap_is_allowed(self) -> None:
        image = _synthetic_ccd(sample_right=165, indicator_x=215)
        result, _ = analyze_full_insert_collision(image, _config(safety_margin_px=10))
        self.assertEqual("clear", result.verdict)
        self.assertTrue(result.safe_to_move)
        self.assertGreater(result.clearance_px or 0, 10)

    def test_touching_synthetic_gap_is_blocked(self) -> None:
        image = _synthetic_ccd(sample_right=209, indicator_x=215)
        result, _ = analyze_full_insert_collision(image, _config(safety_margin_px=10))
        self.assertEqual("collision_risk", result.verdict)
        self.assertFalse(result.safe_to_move)
        self.assertLessEqual(result.clearance_px or 999, 10)
        self.assertIsNotNone(result.signed_row_clearance_px)

    def test_clearance_equal_to_3px_threshold_is_allowed(self) -> None:
        image = _synthetic_ccd(sample_right=209, indicator_x=215)
        result, _ = analyze_full_insert_collision(image, _config(safety_margin_px=3))
        self.assertEqual(3.0, result.clearance_px)
        self.assertEqual("clear", result.verdict)
        self.assertTrue(result.safe_to_move)
        self.assertEqual("clearance_at_or_above_safety_margin", result.reason)

    def test_clearance_below_3px_threshold_is_blocked(self) -> None:
        image = _synthetic_ccd(sample_right=210, indicator_x=215)
        result, _ = analyze_full_insert_collision(image, _config(safety_margin_px=3))
        self.assertEqual(2.0, result.clearance_px)
        self.assertEqual("collision_risk", result.verdict)
        self.assertFalse(result.safe_to_move)
        self.assertEqual("clearance_strictly_below_safety_margin", result.reason)

    def test_missing_indicator_is_unknown_and_blocked(self) -> None:
        image = _synthetic_ccd(sample_right=165, indicator_x=None)
        result, _ = analyze_full_insert_collision(image, _config())
        self.assertEqual("unknown", result.verdict)
        self.assertFalse(result.safe_to_move)
        self.assertEqual("full_position_indicator_not_detected", result.reason)

    def test_missing_sample_is_unknown_and_blocked(self) -> None:
        image = np.full((240, 400, 3), 205, dtype=np.uint8)
        cv2.polylines(
            image,
            [np.asarray([(250, 65), (215, 65), (215, 190), (260, 205)])],
            False,
            (0, 0, 255),
            4,
        )
        result, _ = analyze_full_insert_collision(image, _config())
        self.assertEqual("unknown", result.verdict)
        self.assertFalse(result.safe_to_move)
        self.assertEqual("sample_not_detected_in_calibrated_search_region", result.reason)

    def test_red_label_frame_at_border_is_not_used_as_indicator(self) -> None:
        image = _synthetic_ccd(sample_right=165, indicator_x=None)
        cv2.rectangle(image, (0, 0), (image.shape[1] - 1, image.shape[0] - 1), (0, 0, 255), 3)
        result, _ = analyze_full_insert_collision(image, _config())
        self.assertEqual("unknown", result.verdict)
        self.assertFalse(result.safe_to_move)

    def test_supplied_full_hover_fixture_is_detected(self) -> None:
        fixture = (
            Path(__file__).resolve().parents[1]
            / "fixtures"
            / "EBSD_interface_DetectorSetup_Full.png"
        )
        encoded = np.fromfile(fixture, dtype=np.uint8)
        screenshot = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        self.assertIsNotNone(screenshot)
        ccd = screenshot[663:1100, 793:1572]
        result, _ = analyze_full_insert_collision(ccd, FullInsertCollisionConfig())
        self.assertEqual("clear", result.verdict)
        self.assertTrue(result.safe_to_move)
        self.assertEqual(3.0, result.clearance_px)
        self.assertGreater(result.indicator_pixels, 1000)
        self.assertGreater(result.sample_pixels, 10000)
        self.assertIsNotNone(result.clearance_px)


def _config(*, safety_margin_px: float = 10) -> FullInsertCollisionConfig:
    return FullInsertCollisionConfig(
        safety_margin_px=safety_margin_px,
        min_indicator_pixels=100,
        dark_threshold=75,
        sample_search_bbox_norm=(0.20, 0.20, 0.58, 0.92),
        sample_seed_norm=(0.38, 0.58),
        sample_min_area_fraction=0.005,
        sample_max_seed_distance_fraction=0.35,
    )


def _synthetic_ccd(*, sample_right: int, indicator_x: int | None) -> np.ndarray:
    height, width = 240, 400
    image = np.full((height, width, 3), 205, dtype=np.uint8)
    # Add stable grayscale structure so the sample is not the only texture.
    cv2.line(image, (20, 30), (360, 30), (180, 180, 180), 2)
    cv2.rectangle(image, (100, 80), (sample_right, 190), (25, 25, 25), -1)
    if indicator_x is not None:
        cv2.polylines(
            image,
            [np.asarray([(indicator_x + 35, 65), (indicator_x, 65), (indicator_x, 190), (indicator_x + 45, 205)])],
            False,
            (0, 0, 255),
            4,
        )
    return image


if __name__ == "__main__":
    unittest.main()
