import os
import re
import shutil
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image


OCR_ENGINE = os.getenv("OCR_ENGINE", "trocr").strip().lower()
OCR_USE_GPU = os.getenv("OCR_USE_GPU", "0").strip().lower() in {"1", "true", "yes", "on"}
OCR_MIN_CONFIDENCE = float(os.getenv("OCR_MIN_CONFIDENCE", "0.35"))
OCR_SCALE_TARGET_MIN = int(os.getenv("OCR_SCALE_TARGET_MIN", "140"))
OCR_SCALE_MAX = int(os.getenv("OCR_SCALE_MAX", "10"))
OCR_PAD_PX = int(os.getenv("OCR_PAD_PX", "10"))
OCR_ALLOWLIST = os.getenv("OCR_ALLOWLIST", "").strip() or None
OCR_TROCR_MODEL = os.getenv("OCR_TROCR_MODEL", "microsoft/trocr-small-printed").strip()
OCR_TROCR_MAX_NEW_TOKENS = int(os.getenv("OCR_TROCR_MAX_NEW_TOKENS", "24"))
OCR_RED_TEXT_PREPROCESS = (
    os.getenv("OCR_RED_TEXT_PREPROCESS", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
OCR_RED_TEXT_MIN_PIXELS = int(os.getenv("OCR_RED_TEXT_MIN_PIXELS", "8"))
OCR_ENABLE_TESSERACT_FALLBACK = (
    os.getenv("OCR_ENABLE_TESSERACT_FALLBACK", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
TROCR_REQUIRED_FILES = [
    "config.json",
    "preprocessor_config.json",
    "sentencepiece.bpe.model",
    "tokenizer_config.json",
]
TROCR_WEIGHT_FILES = ["model.safetensors", "pytorch_model.bin"]


def _is_valid_local_trocr_model_dir(model_path: str) -> bool:
    return (
        os.path.isdir(model_path)
        and all(os.path.exists(os.path.join(model_path, name)) for name in TROCR_REQUIRED_FILES)
        and any(os.path.exists(os.path.join(model_path, name)) for name in TROCR_WEIGHT_FILES)
    )


def _resolve_local_trocr_model_dir(model_path: str) -> str:
    if not os.path.isdir(model_path):
        return model_path

    candidates = [
        model_path,
        os.path.join(model_path, "trocr-small-printed"),
    ]
    for candidate in candidates:
        if _is_valid_local_trocr_model_dir(candidate):
            return os.path.abspath(candidate)
    return model_path


def _validate_local_trocr_model_dir(model_path: str) -> None:
    if not os.path.isdir(model_path):
        return
    missing = [name for name in TROCR_REQUIRED_FILES if not os.path.exists(os.path.join(model_path, name))]
    has_weights = any(os.path.exists(os.path.join(model_path, name)) for name in TROCR_WEIGHT_FILES)
    if missing or not has_weights:
        details = []
        if missing:
            details.append(f"missing files: {', '.join(missing)}")
        if not has_weights:
            details.append(f"missing weights: one of {', '.join(TROCR_WEIGHT_FILES)}")
        raise RuntimeError(f"Invalid local TrOCR model directory '{model_path}' ({'; '.join(details)})")


def _validate_crop_region(crop_region: tuple) -> None:
    if not isinstance(crop_region, tuple) or len(crop_region) != 4:
        raise ValueError("crop_region must be a tuple: (left, top, right, bottom)")

    for idx, val in enumerate(["left", "top", "right", "bottom"]):
        if not (0.0 <= crop_region[idx] <= 1.0):
            raise ValueError(f"{val} coordinate ({crop_region[idx]}) is outside 0..1")

    left, top, right, bottom = crop_region
    if left >= right or top >= bottom:
        raise ValueError("Invalid crop_region: left < right and top < bottom are required")


def _crop_to_rgb_array(screenshot: Image.Image, crop_region: tuple) -> np.ndarray:
    if not isinstance(screenshot, Image.Image):
        raise TypeError("screenshot must be a PIL Image")
    _validate_crop_region(crop_region)

    img_width, img_height = screenshot.size
    left, top, right, bottom = crop_region
    x1 = int(round(left * img_width))
    y1 = int(round(top * img_height))
    x2 = int(round(right * img_width))
    y2 = int(round(bottom * img_height))

    try:
        cropped_img = screenshot.crop((x1, y1, x2, y2)).convert("RGB")
    except Exception as e:
        raise RuntimeError(f"Failed to crop image: {e}") from e

    return np.array(cropped_img)


def _scale_crop(rgb_img: np.ndarray) -> np.ndarray:
    height, width = rgb_img.shape[:2]
    target = max(48, OCR_SCALE_TARGET_MIN)
    scale = max(2, int(np.ceil(target / max(1, min(height, width)))))
    scale = min(scale, max(2, OCR_SCALE_MAX))
    return cv2.resize(rgb_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _pad_gray(gray: np.ndarray) -> np.ndarray:
    pad = max(0, OCR_PAD_PX)
    if not pad:
        return gray
    return cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def _red_text_variants_for_ui_ocr(rgb_img: np.ndarray) -> list[np.ndarray]:
    """Extract red UI text and convert it to high-contrast OCR inputs."""
    if not OCR_RED_TEXT_PREPROCESS:
        return []

    enlarged = _scale_crop(rgb_img)
    hsv = cv2.cvtColor(enlarged, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    r, g, b = cv2.split(enlarged)

    hsv_red = (((h <= 12) | (h >= 165)) & (s >= 45) & (v >= 45))
    rgb_red = (
        (r.astype(np.int16) > g.astype(np.int16) + 18)
        & (r.astype(np.int16) > b.astype(np.int16) + 18)
        & (r >= 70)
    )
    red_mask = (hsv_red | rgb_red).astype(np.uint8) * 255

    red_pixels = int(np.count_nonzero(red_mask))
    if red_pixels < max(1, OCR_RED_TEXT_MIN_PIXELS):
        return []

    red_mask = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )
    thick_mask = cv2.dilate(
        red_mask,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        iterations=1,
    )

    variants_gray: list[np.ndarray] = []
    for mask in (red_mask, thick_mask):
        black_on_white = np.full(mask.shape, 255, dtype=np.uint8)
        black_on_white[mask > 0] = 0
        variants_gray.append(_pad_gray(black_on_white))
        variants_gray.append(_pad_gray(cv2.bitwise_not(black_on_white)))

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h_box = cv2.boundingRect(np.vstack(contours))
        margin = max(4, int(round(max(w, h_box) * 0.20)))
        x0 = max(0, x - margin)
        y0 = max(0, y - margin)
        x1 = min(red_mask.shape[1], x + w + margin)
        y1 = min(red_mask.shape[0], y + h_box + margin)
        tight = np.full((y1 - y0, x1 - x0), 255, dtype=np.uint8)
        tight[red_mask[y0:y1, x0:x1] > 0] = 0
        variants_gray.append(_pad_gray(tight))

    return [cv2.cvtColor(item, cv2.COLOR_GRAY2RGB) for item in variants_gray]


def _enhanced_variants_for_ui_ocr(rgb_img: np.ndarray) -> list[np.ndarray]:
    """Build several OCR inputs for tiny anti-aliased UI text."""
    enlarged = _scale_crop(rgb_img)
    gray = cv2.cvtColor(enlarged, cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, h=5)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharp = cv2.filter2D(clahe, -1, sharpen_kernel)

    variants_gray: list[np.ndarray] = []
    for candidate in (gray, clahe, sharp):
        padded = _pad_gray(candidate)
        variants_gray.append(padded)

        _, binary = cv2.threshold(padded, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants_gray.append(binary)
        variants_gray.append(cv2.bitwise_not(binary))

        adaptive = cv2.adaptiveThreshold(
            padded,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7,
        )
        variants_gray.append(adaptive)
        variants_gray.append(cv2.bitwise_not(adaptive))

    deduped: list[np.ndarray] = []
    seen: set[bytes] = set()
    for item in variants_gray:
        key = item.tobytes()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cv2.cvtColor(item, cv2.COLOR_GRAY2RGB))
    return deduped


@lru_cache(maxsize=1)
def _get_paddle_ocr():
    try:
        from paddleocr import PaddleOCR
    except Exception as e:
        raise RuntimeError("paddleocr is not installed. Run: pip install paddleocr") from e

    try:
        return PaddleOCR(
            lang="en",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="gpu" if OCR_USE_GPU else "cpu",
        )
    except TypeError:
        return PaddleOCR(
            lang="en",
            use_angle_cls=False,
            use_gpu=OCR_USE_GPU,
            show_log=False,
        )


@lru_cache(maxsize=1)
def _get_easyocr_reader():
    try:
        import easyocr
    except Exception as e:
        raise RuntimeError("easyocr is not installed. Run: pip install easyocr") from e

    return easyocr.Reader(["en"], gpu=OCR_USE_GPU)


def _allowed_text(text: str, allowlist: str | None) -> str:
    text = text.strip()
    if not allowlist:
        return text
    return "".join(ch for ch in text if ch in allowlist)


def _extract_paddle_text(result, allowlist: str | None = None) -> list[tuple[str, float]]:
    texts: list[tuple[str, float]] = []

    def visit(obj) -> None:
        if obj is None:
            return
        if isinstance(obj, dict):
            rec_texts = obj.get("rec_texts")
            rec_scores = obj.get("rec_scores")
            if isinstance(rec_texts, list):
                for idx, text in enumerate(rec_texts):
                    score = rec_scores[idx] if isinstance(rec_scores, list) and idx < len(rec_scores) else 1.0
                    cleaned = _allowed_text(str(text), allowlist)
                    if cleaned and float(score) >= OCR_MIN_CONFIDENCE:
                        texts.append((cleaned, float(score)))
                return
            for value in obj.values():
                visit(value)
            return
        if isinstance(obj, (list, tuple)):
            if len(obj) >= 2 and isinstance(obj[1], (list, tuple)) and obj[1]:
                text = obj[1][0]
                score = obj[1][1] if len(obj[1]) > 1 else 1.0
                cleaned = _allowed_text(str(text), allowlist)
                if cleaned and float(score) >= OCR_MIN_CONFIDENCE:
                    texts.append((cleaned, float(score)))
                return
            for item in obj:
                visit(item)

    visit(result)
    return texts


OcrCandidate = tuple[str, float, str]


@lru_cache(maxsize=1)
def _get_trocr_model():
    try:
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except Exception as e:
        raise RuntimeError("TrOCR dependencies are not installed. Run: pip install transformers torch") from e

    try:
        import os as _os
        model_path = _resolve_local_trocr_model_dir(OCR_TROCR_MODEL)
        _is_local = _os.path.isdir(model_path)
        if _is_local:
            _validate_local_trocr_model_dir(model_path)
        processor = TrOCRProcessor.from_pretrained(
            model_path,
            local_files_only=_is_local,
            use_fast=False,
        )
        model = VisionEncoderDecoderModel.from_pretrained(model_path, local_files_only=_is_local)
    except Exception as e:
        if getattr(e, "winerror", None) == 1455 or "os error 1455" in str(e).lower():
            raise RuntimeError(
                f"Failed to load TrOCR model '{OCR_TROCR_MODEL}': Windows page file/virtual memory "
                "is too small for loading model weights. Increase the Windows paging file size, "
                "then restart Python/IDE and run again."
            ) from e
        raise RuntimeError(f"Failed to load TrOCR model '{OCR_TROCR_MODEL}': {e}") from e

    device = "cuda" if OCR_USE_GPU and torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return processor, model, torch, device


def _recognize_with_trocr(rgb_img: np.ndarray, allowlist: str | None) -> list[OcrCandidate]:
    processor, model, torch, device = _get_trocr_model()
    pil_img = Image.fromarray(rgb_img).convert("RGB")

    try:
        inputs = processor(images=pil_img, return_tensors="pt")
        pixel_values = inputs.pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                pixel_values,
                max_new_tokens=OCR_TROCR_MAX_NEW_TOKENS,
            )
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    except Exception as e:
        raise RuntimeError(f"TrOCR failed: {e}") from e

    cleaned = _allowed_text(text, allowlist)
    if not cleaned:
        return []
    return [(cleaned, 0.8, "trocr")]


def _recognize_with_paddle(rgb_img: np.ndarray, allowlist: str | None) -> list[OcrCandidate]:
    ocr = _get_paddle_ocr()
    try:
        if hasattr(ocr, "predict"):
            result = ocr.predict(rgb_img)
        else:
            result = ocr.ocr(rgb_img, cls=False)
    except Exception as e:
        raise RuntimeError(f"PaddleOCR failed: {e}") from e

    return [(text, conf, "paddle") for text, conf in _extract_paddle_text(result, allowlist)]


def _recognize_with_easyocr(rgb_img: np.ndarray, allowlist: str | None) -> list[OcrCandidate]:
    reader = _get_easyocr_reader()
    try:
        raw = reader.readtext(
            rgb_img,
            detail=1,
            paragraph=False,
            min_size=5,
            contrast_ths=0.05,
            add_margin=0.12,
            allowlist=allowlist,
        )
    except Exception as e:
        raise RuntimeError(f"EasyOCR failed: {e}") from e

    texts: list[OcrCandidate] = []
    for item in raw:
        if not item or len(item) < 2:
            continue
        text = _allowed_text(str(item[1]), allowlist)
        conf = float(item[2]) if len(item) > 2 else 1.0
        if text and conf >= OCR_MIN_CONFIDENCE:
            texts.append((text, conf, "easyocr"))
    return texts


@lru_cache(maxsize=1)
def _get_tesseract_cmd() -> str | None:
    detected = shutil.which("tesseract")
    if detected:
        return detected
    common_path = "C:/Program Files/Tesseract-OCR/tesseract.exe"
    if os.path.exists(common_path):
        return common_path
    return None


def _recognize_with_tesseract(rgb_img: np.ndarray, allowlist: str | None) -> list[OcrCandidate]:
    try:
        import pytesseract
    except Exception:
        return []

    cmd = _get_tesseract_cmd()
    if not cmd:
        return []
    pytesseract.pytesseract.tesseract_cmd = cmd

    pil_img = Image.fromarray(rgb_img)
    extra = ""
    if allowlist:
        extra = f" -c tessedit_char_whitelist={allowlist}"

    texts: list[OcrCandidate] = []
    for psm in (7, 6, 11, 13):
        config = f"--oem 1 --psm {psm}{extra}"
        text = pytesseract.image_to_string(pil_img, lang="eng", config=config).strip()
        cleaned = _allowed_text(text, allowlist)
        if cleaned:
            texts.append((cleaned, 0.5, f"tesseract-psm{psm}"))
    return texts


def _normalize_for_vote(text: str, allowlist: str | None) -> str:
    compact = re.sub(r"\s+", "", text).strip()
    if allowlist:
        compact = "".join(ch for ch in compact if ch in allowlist)
    return compact.upper()


def _score_text(text: str, conf: float, allowlist: str | None) -> float:
    score = conf
    compact = re.sub(r"\s+", "", text)
    if allowlist:
        kept = sum(1 for ch in compact if ch in allowlist)
        score += kept * 0.08
    if re.search(r"\d", compact):
        score += 0.3
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%?", compact):
        score += 0.4
    if len(compact) > 0:
        score += min(len(compact), 12) * 0.02
    return score


def _choose_best_text(candidates: list[OcrCandidate], allowlist: str | None) -> str:
    if not candidates:
        return ""

    grouped: dict[str, dict[str, object]] = {}
    engine_weights = {
        "trocr": 1.25,
        "paddle": 1.15,
        "easyocr": 1.05,
    }
    for text, conf, source in candidates:
        normalized = _normalize_for_vote(text, allowlist)
        if not normalized:
            continue
        group = grouped.setdefault(
            normalized,
            {
                "texts": [],
                "score": 0.0,
                "sources": set(),
            },
        )
        source_root = source.split("-", 1)[0]
        weight = engine_weights.get(source_root, 0.85)
        group["texts"].append((text, conf, source))
        group["score"] = float(group["score"]) + _score_text(text, conf, allowlist) * weight
        group["sources"].add(source_root)

    if grouped:
        for group in grouped.values():
            sources = group["sources"]
            if isinstance(sources, set) and len(sources) > 1:
                group["score"] = float(group["score"]) + 0.75 * (len(sources) - 1)

        best_group = max(grouped.values(), key=lambda item: float(item["score"]))
        best_text, _, _ = max(
            best_group["texts"],
            key=lambda item: _score_text(item[0], item[1], allowlist),
        )
    else:
        best_text, _, _ = max(candidates, key=lambda item: _score_text(item[0], item[1], allowlist))
    return re.sub(r"\s+", " ", best_text).strip()


def ocr_recognize(
    screenshot: Image.Image,
    crop_region: tuple,
    allowlist: str | None = None,
    engine: str | None = None,
) -> str:
    """
    Recognize text in a normalized crop region of a PIL screenshot.

    Useful environment variables:
    - OCR_ENGINE: trocr (default), ensemble, paddle, easyocr, or auto
    - OCR_TROCR_MODEL: default microsoft/trocr-small-printed
    - OCR_ENABLE_TESSERACT_FALLBACK: 1/0, default 1
    - OCR_SCALE_TARGET_MIN, OCR_SCALE_MAX, OCR_PAD_PX
    - OCR_ALLOWLIST: default character allowlist if allowlist is not passed
    """
    effective_allowlist = allowlist or OCR_ALLOWLIST
    effective_engine = (engine or OCR_ENGINE).strip().lower()
    cropped_rgb = _crop_to_rgb_array(screenshot, crop_region)
    variants = _red_text_variants_for_ui_ocr(cropped_rgb) + _enhanced_variants_for_ui_ocr(cropped_rgb)

    engines: list[str]
    if effective_engine == "trocr":
        engines = ["trocr"]
    elif effective_engine in {"auto", "ensemble"}:
        engines = ["paddle", "easyocr"]
    elif effective_engine in {"paddle", "easyocr"}:
        engines = [effective_engine]
    else:
        raise ValueError("OCR_ENGINE only supports trocr, ensemble, paddle, easyocr, or auto")

    candidates: list[OcrCandidate] = []
    errors: list[str] = []
    for variant in variants:
        for name in engines:
            try:
                if name == "trocr":
                    candidates.extend(_recognize_with_trocr(variant, effective_allowlist))
                elif name == "easyocr":
                    candidates.extend(_recognize_with_easyocr(variant, effective_allowlist))
                else:
                    candidates.extend(_recognize_with_paddle(variant, effective_allowlist))
            except Exception as exc:
                errors.append(str(exc))

        if OCR_ENABLE_TESSERACT_FALLBACK:
            candidates.extend(_recognize_with_tesseract(variant, effective_allowlist))

    best = _choose_best_text(candidates, effective_allowlist)
    if best:
        return best
    if errors:
        raise RuntimeError("; ".join(dict.fromkeys(errors)))
    return ""
