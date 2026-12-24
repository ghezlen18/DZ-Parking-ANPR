"""AI Super-Resolution (Real-ESRGAN ONNX) and Multi-Frame Super-Resolution (ECC fusion) for distant CCTV plates."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)


def sharpen_plate_clean(crop, denoise: bool = True):
    """Sharpen digit edges without halo artifacts (optional bilateral denoise for non-SR crops)."""
    import cv2

    if crop is None or crop.size == 0:
        return crop

    base = cv2.bilateralFilter(crop, d=5, sigmaColor=22, sigmaSpace=22) if denoise else crop
    blur_fine = cv2.GaussianBlur(base, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(base, 1.45, blur_fine, -0.45, 0)


class PlateSuperResolver:
    """Runs lightweight ONNX Super-Resolution (e.g. Real-ESRGAN x4v3) on distant plate crops.

    Automatically handles dynamic or fixed-shape ONNX models and falls back cleanly
    to Lanczos4 + clean edge sharpening if no ONNX weights file is present.
    """

    def __init__(
        self,
        model_path: str = "models/realesr-general-x4v3.onnx",
        trigger_below_width_px: int = 240,
        max_output_width_px: int = 420,
        intra_op_threads: int = 2,
    ) -> None:
        self.model_path = model_path
        self.trigger_below_width_px = int(trigger_below_width_px)
        self.max_output_width_px = int(max_output_width_px)
        self.intra_op_threads = int(intra_op_threads)
        self._session = None
        self._input_name: Optional[str] = None
        self._input_dtype = "float32"
        self._fixed_hw: Optional[tuple[int, int]] = None
        self._mode: Optional[str] = None

    @property
    def mode(self) -> str:
        self._ensure_loaded()
        return self._mode or "lanczos"

    def _ensure_loaded(self) -> None:
        if self._mode is not None:
            return
        path = Path(self.model_path)
        if not path.exists():
            logger.info("Super-resolution ONNX model '%s' not found; using Lanczos+sharpen fallback.", path)
            self._mode = "lanczos"
            return

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_op_threads
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            self._input_dtype = "float16" if "float16" in str(inp.type).lower() else "float32"
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self._fixed_hw = (int(shape[2]), int(shape[3]))
            self._mode = "onnx_sr"
            logger.info("Loaded AI Super-Resolution model: %s (input=%s, fixed_hw=%s)", path.name, shape, self._fixed_hw)
        except Exception as exc:
            logger.warning("Failed to load SR ONNX model '%s' (%s); falling back to Lanczos.", path, exc)
            self._session = None
            self._mode = "lanczos"

    def upscale(self, crop, force: bool = False):
        """Super-resolve a BGR plate crop when its width is below `trigger_below_width_px`."""
        import cv2
        import numpy as np

        if crop is None or crop.size == 0:
            return crop

        h, w = crop.shape[:2]
        if not force and w >= self.trigger_below_width_px:
            return sharpen_plate_clean(crop)

        self._ensure_loaded()
        if len(crop.shape) == 2:
            bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        else:
            bgr = crop

        used_onnx = False
        if self._mode == "onnx_sr" and self._session is not None and self._input_name is not None:
            sr_out = self._run_onnx(bgr)
            # Blend 70% AI SR + 30% Lanczos4 to preserve faint optical digits without painterly smoothing
            lanczos = cv2.resize(bgr, (sr_out.shape[1], sr_out.shape[0]), interpolation=cv2.INTER_LANCZOS4)
            out = cv2.addWeighted(sr_out, 0.70, lanczos, 0.30, 0)
            used_onnx = True
        else:
            scale = max(2.0, min(4.0, float(self.max_output_width_px) / max(1.0, float(w))))
            out = cv2.resize(
                bgr,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_LANCZOS4,
            )

        # Keep output in the optimal OCR width band (avoid oversized 1000px strips)
        oh, ow = out.shape[:2]
        if self.max_output_width_px > 0 and ow > self.max_output_width_px:
            ratio = self.max_output_width_px / float(ow)
            out = cv2.resize(
                out,
                (self.max_output_width_px, max(24, int(round(oh * ratio)))),
                interpolation=cv2.INTER_AREA,
            )

        return sharpen_plate_clean(out, denoise=not used_onnx)

    def _run_onnx(self, bgr):
        import cv2
        import numpy as np

        h, w = bgr.shape[:2]
        orig_h, orig_w = h, w

        # Prepare RGB [0, 1] input tensor
        if self._fixed_hw is not None:
            fh, fw = self._fixed_hw
            inp_img = cv2.resize(bgr, (fw, fh), interpolation=cv2.INTER_CUBIC)
            pad_h, pad_w = 0, 0
        else:
            # Pad to multiple of 4 for clean conv/pixel-shuffle alignment
            pad_h = (4 - (h % 4)) % 4
            pad_w = (4 - (w % 4)) % 4
            inp_img = (
                cv2.copyMakeBorder(bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                if (pad_h or pad_w)
                else bgr
            )

        rgb = cv2.cvtColor(inp_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
        if self._input_dtype == "float16":
            tensor = tensor.astype(np.float16)

        pred = self._session.run(None, {self._input_name: tensor})[0]
        pred = np.squeeze(pred, axis=0).astype(np.float32)
        pred = np.transpose(pred, (1, 2, 0))
        pred = np.clip(pred * 255.0, 0, 255).astype(np.uint8)
        out_bgr = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)

        if self._fixed_hw is not None:
            # Restore original plate aspect ratio at ~4x resolution
            target_w = min(self.max_output_width_px, max(160, orig_w * 4))
            target_h = max(32, int(round(target_w * (orig_h / float(max(1, orig_w))))))
            return cv2.resize(out_bgr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

        if pad_h or pad_w:
            scale_y = out_bgr.shape[0] // max(1, inp_img.shape[0])
            scale_x = out_bgr.shape[1] // max(1, inp_img.shape[1])
            out_bgr = out_bgr[: orig_h * scale_y, : orig_w * scale_x]
        return out_bgr


def fuse_multiframe_plates(
    crops: Sequence,
    max_frames: int = 5,
    upscale_factor: float = 2.5,
):
    """True Multi-Frame Super-Resolution (MFSR) via sub-pixel ECC alignment + median fusion.

    Combines multiple slightly shifted CCTV frames of the same moving car to cancel
    H.264 compression blocks, sensor noise, and glare while recovering sub-pixel digit edges.
    """
    import cv2
    import numpy as np

    valid = [c for c in crops if c is not None and getattr(c, "size", 0) > 0]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0].copy()

    # Score frames by sharpness (Laplacian variance) * width and pick sharpest as reference
    scored = []
    for c in valid:
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if len(c.shape) == 3 else c
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
        scored.append((sharp * c.shape[1], c))
    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [c for _, c in scored[:max_frames]]

    ref_raw = selected[0]
    rh, rw = ref_raw.shape[:2]
    tw = max(120, int(round(rw * upscale_factor)))
    th = max(36, int(round(rh * upscale_factor)))

    ref_up = cv2.resize(ref_raw, (tw, th), interpolation=cv2.INTER_LANCZOS4)
    ref_gray = cv2.cvtColor(ref_up, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    aligned_stack: List = [ref_up.astype(np.float32)]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 1e-4)

    for cand in selected[1:]:
        cand_up = cv2.resize(cand, (tw, th), interpolation=cv2.INTER_LANCZOS4)
        cand_gray = cv2.cvtColor(cand_up, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(
                ref_gray,
                cand_gray,
                warp,
                cv2.MOTION_AFFINE,
                criteria,
                None,
                3,
            )
            if cc < 0.65:
                continue
            warped = cv2.warpAffine(
                cand_up,
                warp,
                (tw, th),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            aligned_stack.append(warped.astype(np.float32))
        except cv2.error:
            # Fallback to fast translation alignment if affine fails on tiny plates
            try:
                warp_t = np.eye(2, 3, dtype=np.float32)
                cc, warp_t = cv2.findTransformECC(
                    ref_gray,
                    cand_gray,
                    warp_t,
                    cv2.MOTION_TRANSLATION,
                    criteria,
                    None,
                    3,
                )
                if cc >= 0.65:
                    warped = cv2.warpAffine(
                        cand_up,
                        warp_t,
                        (tw, th),
                        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    aligned_stack.append(warped.astype(np.float32))
            except cv2.error:
                continue

    if len(aligned_stack) == 1:
        return ref_up

    # Median suppresses single-frame glare/compression noise; blend 35% sharpest ref to keep crisp strokes
    stack_arr = np.stack(aligned_stack, axis=0)
    fused_median = np.median(stack_arr, axis=0)
    fused = np.clip(0.65 * fused_median + 0.35 * aligned_stack[0], 0, 255).astype(np.uint8)
    return sharpen_plate_clean(fused)
