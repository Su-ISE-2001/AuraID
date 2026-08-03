from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from label_components import (  # noqa: E402
    DetectionConfig,
    build_result,
    detect_red_frames,
    load_component_names,
    make_tags,
    process_screenshot,
    write_image,
)


def make_screenshot() -> np.ndarray:
    image = np.full((360, 640, 3), 235, dtype=np.uint8)
    cv2.rectangle(image, (30, 30), (160, 90), (0, 0, 255), 3)
    cv2.rectangle(image, (260, 35), (430, 105), (0, 0, 255), 3)
    cv2.rectangle(image, (80, 200), (300, 310), (0, 0, 255), 3)

    # Red content that is not a hollow rectangular selection must be ignored.
    cv2.circle(image, (560, 70), 10, (0, 0, 255), -1)
    cv2.rectangle(image, (500, 220), (525, 245), (0, 0, 255), -1)
    return image


class RedFrameDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DetectionConfig(line_thickness=3)

    def test_detects_rectangles_and_rejects_red_noise(self) -> None:
        frames, mask = detect_red_frames(make_screenshot(), self.config)

        self.assertEqual(3, len(frames))
        self.assertEqual((360, 640), mask.shape)
        self.assertLess(frames[0].left, frames[1].left)
        self.assertLess(frames[1].top, frames[2].top)
        for frame in frames:
            self.assertGreaterEqual(frame.side_coverage, 0.72)
            self.assertLessEqual(frame.interior_ratio, 0.25)
            self.assertLessEqual(frame.interior_span, 0.60)

    def test_touching_rectangles_are_detected_separately(self) -> None:
        image = np.full((180, 360, 3), 235, dtype=np.uint8)
        cv2.rectangle(image, (20, 20), (160, 120), (0, 0, 255), 3)
        cv2.rectangle(image, (160, 20), (300, 120), (0, 0, 255), 3)

        frames, _ = detect_red_frames(image, self.config)

        self.assertEqual(2, len(frames))
        self.assertLess(frames[0].left, frames[1].left)

    def test_grid_and_border_frame_survive_connected_red_lines(self) -> None:
        image = np.full((260, 420, 3), 235, dtype=np.uint8)
        cv2.line(image, (0, 22), (419, 22), (0, 0, 255), 1)
        cv2.rectangle(image, (30, 0), (170, 22), (0, 0, 255), 3)
        cv2.rectangle(image, (40, 35), (120, 70), (0, 0, 255), 3)
        cv2.rectangle(image, (123, 35), (180, 70), (0, 0, 255), 3)
        cv2.rectangle(image, (0, 90), (200, 170), (0, 0, 255), 3)
        cv2.rectangle(image, (201, 90), (400, 170), (0, 0, 255), 3)
        cv2.rectangle(image, (0, 172), (200, 255), (0, 0, 255), 3)
        cv2.rectangle(image, (201, 172), (400, 255), (0, 0, 255), 3)

        frames, _ = detect_red_frames(image, self.config)

        self.assertEqual(7, len(frames))
        self.assertEqual((30, 0, 171, 23), (
            frames[0].left,
            frames[0].top,
            frames[0].right,
            frames[0].bottom,
        ))

    def test_custom_tag_count_must_match(self) -> None:
        self.assertEqual(["start", "save"], make_tags(2, ["start", "save"]))
        with self.assertRaisesRegex(ValueError, "Detected 2 components"):
            make_tags(2, ["only_one"])
        with self.assertRaisesRegex(ValueError, "unique"):
            make_tags(2, ["same", "same"])

    def test_result_contains_pixel_and_normalized_controls(self) -> None:
        image = make_screenshot()
        frames, _ = detect_red_frames(image, self.config)

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "source.png"
            write_image(image_path, image)
            result = build_result(
                image_path,
                image,
                frames,
                ["first", "second", "third"],
                line_thickness=3,
            )

        self.assertEqual(640, result["image_size"]["width_px"])
        self.assertEqual(360, result["image_size"]["height_px"])
        self.assertEqual(3, result["component_count"])
        first = result["components"][0]
        self.assertEqual("first", first["tag"])
        self.assertEqual(result["controls"]["first"], first["interaction_bbox_norm"])
        self.assertTrue(all(0.0 <= value <= 1.0 for value in result["controls"]["first"]))

    def test_component_names_are_optional_and_may_repeat(self) -> None:
        image = make_screenshot()
        frames, _ = detect_red_frames(image, self.config)

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "source.png"
            write_image(image_path, image)
            result = build_result(
                image_path,
                image,
                frames,
                ["first", "second", "third"],
                line_thickness=3,
                component_names={
                    "first": "菜单栏",
                    "second": "重复名称",
                    "third": "重复名称",
                },
            )

        self.assertEqual(
            ["菜单栏", "重复名称", "重复名称"],
            [item["name"] for item in result["components"]],
        )

    def test_component_names_file_supports_null_and_rejects_unknown_tags(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            names_path = root / "names.json"
            names_path.write_text(
                json.dumps(
                    {"first": "菜单栏", "second": None},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            names = load_component_names(names_path)

            self.assertEqual({"first": "菜单栏", "second": None}, names)

            image = make_screenshot()
            frames, _ = detect_red_frames(image, self.config)
            image_path = root / "source.png"
            write_image(image_path, image)
            with self.assertRaisesRegex(ValueError, "unknown tags"):
                build_result(
                    image_path,
                    image,
                    frames,
                    ["first", "third", "fourth"],
                    line_thickness=3,
                    component_names=names,
                )

    def test_end_to_end_supports_unicode_windows_style_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "界面截图.png"
            output_dir = root / "输出"
            write_image(image_path, make_screenshot())

            result, paths = process_screenshot(
                image_path,
                output_dir,
                config=self.config,
                tag_prefix="ebsd",
            )

            self.assertEqual(3, result["component_count"])
            self.assertEqual(
                ["ebsd_001", "ebsd_002", "ebsd_003"],
                [item["tag"] for item in result["components"]],
            )
            self.assertTrue(all(item["name"] is None for item in result["components"]))
            self.assertTrue(all(path.is_file() for path in paths.values()))
            saved = json.loads(paths["result"].read_text(encoding="utf-8"))
            self.assertEqual(result["controls"], saved["controls"])

    def test_no_detection_writes_a_diagnostic_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "blank.png"
            output_dir = root / "output"
            write_image(
                image_path,
                np.full((100, 160, 3), 255, dtype=np.uint8),
            )

            with self.assertRaisesRegex(ValueError, "Diagnostic mask"):
                process_screenshot(
                    image_path,
                    output_dir,
                    config=self.config,
                )

            self.assertTrue((output_dir / "blank_red_mask.png").is_file())


if __name__ == "__main__":
    unittest.main()
