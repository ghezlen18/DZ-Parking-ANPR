"""Digit-only OCR wrapper (RapidOCR / PaddleOCR) tuned for Algerian numeric plates."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import List, Tuple

from src.postprocess.dz_plate_validator import clean_plate_digits, parse_dz_plate

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OCRRead:
    raw_text: str
    digits: str
    confidence: float
    is_valid_dz: bool
    formatted: str = ""


class PlateOCR:
    """Reads left-to-right digits from a preprocessed Algerian license plate crop."""

    def __init__(self, engine: str = "rapidocr", digits_only: bool = True) -> None:
        self.engine = engine.lower().strip()
        self.digits_only = digits_only
        self._reader = None

    def _ensure_loaded(self):
        if self._reader is not None:
            return self._reader

        if self.engine == "rapidocr":
            try:
                from rapidocr import RapidOCR

                logger.info("Initializing RapidOCR v2+ (ONNX Runtime)")
                self._reader = RapidOCR()
            except ImportError:
                from rapidocr_onnxruntime import RapidOCR

                logger.info("Initializing legacy rapidocr-onnxruntime")
                self._reader = RapidOCR()
        elif self.engine == "paddleocr":
            from paddleocr import PaddleOCR

            logger.info("Initializing PaddleOCR")
            self._reader = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
        else:
            raise ValueError(f"Unsupported OCR engine: {self.engine}")
        return self._reader

    def _run_single_pass(self, image) -> Tuple[str, float]:
        reader = self._ensure_loaded()
        tokens: List[Tuple[float, str, float]] = []

        if self.engine == "rapidocr":
            output = reader(image)
            # RapidOCR v2/v3 returns a RapidOCROutput object with .boxes/.txts/.scores
            if hasattr(output, "txts") and hasattr(output, "boxes"):
                txts = output.txts or []
                boxes = output.boxes if output.boxes is not None else []
                scores = output.scores if getattr(output, "scores", None) is not None else [1.0] * len(txts)
                for box, text, score in zip(boxes, txts, scores):
                    x_center = sum(float(pt[0]) for pt in box) / max(1, len(box))
                    tokens.append((x_center, str(text), float(score)))
            elif isinstance(output, tuple) and len(output) >= 1 and output[0]:
                # Legacy rapidocr_onnxruntime returns ([[box, text, score], ...], elapse)
                for item in output[0]:
                    box, text, score = item[0], str(item[1]), float(item[2])
                    x_center = sum(float(pt[0]) for pt in box) / max(1, len(box))
                    tokens.append((x_center, text, score))
        elif self.engine == "paddleocr":
            result = reader.ocr(image, cls=False)
            if result and result[0]:
                for item in result[0]:
                    box = item[0]
                    text, score = str(item[1][0]), float(item[1][1])
                    x_center = sum(pt[0] for pt in box) / max(1, len(box))
                    tokens.append((x_center, text, score))

        if not tokens:
            return "", 0.0

        # Sort strictly left-to-right so serial, type+year, and wilaya stay in order
        tokens.sort(key=lambda t: t[0])
        joined = " ".join(t[1] for t in tokens)
        weights = [max(1, len(t[1])) for t in tokens]
        weighted_conf = sum(t[2] * w for t, w in zip(tokens, weights)) / float(sum(weights))
        return joined, round(weighted_conf, 4)

    def _to_ocr_read(self, raw_text: str, conf: float) -> OCRRead:
        digits = clean_plate_digits(raw_text) if self.digits_only else raw_text.strip()
        parsed = parse_dz_plate(digits)
        return OCRRead(
            raw_text=raw_text,
            digits=digits,
            confidence=conf,
            is_valid_dz=(parsed is not None),
            formatted=parsed.formatted if parsed else "",
        )

    def read_plate(self, crop) -> OCRRead:
        """Run multi-variant OCR on a preprocessed plate crop for distant/glare/yellow plates."""
        if crop is None or crop.size == 0:
            return OCRRead("", "", 0.0, False, "")

        candidates: List[OCRRead] = []

        # Pass 1: Enhanced color super-resolved crop
        raw1, conf1 = self._run_single_pass(crop)
        read1 = self._to_ocr_read(raw1, conf1)
        if read1.is_valid_dz and read1.confidence >= 0.78:
            return read1
        candidates.append(read1)

        import cv2

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop

        # Pass 2: Contrast-stretched grayscale (great for yellow Algerian rear plates & glare)
        norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        raw2, conf2 = self._run_single_pass(norm)
        read2 = self._to_ocr_read(raw2, conf2)
        if read2.is_valid_dz and read2.confidence >= 0.78:
            return read2
        candidates.append(read2)

        # Pass 3: Sharpened high-contrast CLAHE grayscale with white border padding
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 4)).apply(norm)
        padded = cv2.copyMakeBorder(clahe, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=235)
        raw3, conf3 = self._run_single_pass(padded)
        candidates.append(self._to_ocr_read(raw3, conf3))

        # Rank: valid DZ plate first, then digit count near 10-11, then confidence
        def _rank(r: OCRRead):
            len_bonus = 1 if len(r.digits) in (10, 11) else 0
            return (int(r.is_valid_dz), len_bonus, min(11, len(r.digits)), r.confidence)

        return max(candidates, key=_rank)
