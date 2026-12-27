from __future__ import annotations

import ctypes
import json
import math
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import mss
import numpy as np

from chart_io import BUTTON_ORDER, ComboChart

APP_DIR = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
CONFIG_PATH = APP_DIR / "config.json"
TEMPLATES_PATH = APP_DIR / "digit_templates.json"
DEBUG_LOG_PATH = APP_DIR / "capture_debug.log"

NORM_W = 20
NORM_H = 28

DEFAULT_CONFIG: Dict[str, Any] = {
    "monitor_index": 1,
    "num_rows": 13,
    "sample_hz": 60,
    "p1_roi": [0.000, 0.295, 0.084, 0.762],
    "p2_roi": [0.916, 0.295, 0.999, 0.762],
    "pad_map": {},
    "dir_mode": "SPLIT",
    "bg_mode": "PAD",
    "always_on_top": False,
    "state_hold_ms": 500,
    "state_lead_in_frames": 0,
}


def load_config() -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        k: (list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v))
        for k, v in DEFAULT_CONFIG.items()
    }
    if CONFIG_PATH.exists():
        try:
            loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class ParsedRow:
    direction: int
    buttons: Tuple[str, ...]
    frames: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "direction": self.direction,
            "buttons": list(self.buttons),
            "frames": self.frames,
        }

    def short(self) -> str:
        btns = "".join(self.buttons) if self.buttons else "-"
        return f"{self.direction} {btns} {self.frames}f"


# --- Built-in Zero-Dependency Digit Reader ---
def _normalize_glyph(bin_crop: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    ys, xs = np.nonzero(bin_crop > 0)
    if xs.size < 4:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    tight = (bin_crop[y1:y2, x1:x2] > 0).astype(np.uint8)
    ch, cw = tight.shape
    if ch < 3 or cw < 1:
        return None

    ar = cw / float(ch)
    scale = min((NORM_W - 2) / float(cw), (NORM_H - 2) / float(ch))
    nw = max(1, min(NORM_W, int(round(cw * scale))))
    nh = max(1, min(NORM_H, int(round(ch * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST
    resized = cv2.resize(tight * 255, (nw, nh), interpolation=interp)

    canvas = np.zeros((NORM_H, NORM_W), dtype=np.float32)
    ox = (NORM_W - nw) // 2
    oy = (NORM_H - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = (resized > 105).astype(np.float32)
    if float(canvas.sum()) < 4.0:
        return None
    return canvas, ar


def _prep_blur(canvas: np.ndarray) -> Tuple[np.ndarray, float]:
    blurred = cv2.GaussianBlur(canvas, (3, 3), 0.7).ravel()
    norm_l2 = float(np.linalg.norm(blurred))
    return blurred, norm_l2


def _fast_cos_score(
    cb: np.ndarray,
    c_norm: float,
    cand_ar: float,
    tb: np.ndarray,
    t_norm: float,
    tmpl_ar: float,
) -> float:
    if c_norm <= 0.0 or t_norm <= 0.0:
        return 0.0
    cos_sim = float(np.dot(cb, tb)) / (c_norm * t_norm)
    # Slightly stronger AR penalty helps keep skinny '1' separated from narrow '5'/'6'/'8'
    ar_pen = 0.32 * min(1.0, abs(cand_ar - tmpl_ar))
    return cos_sim - ar_pen


def _score_glyph(cand: np.ndarray, cand_ar: float, tmpl: np.ndarray, tmpl_ar: float) -> float:
    cb, c_norm = _prep_blur(cand)
    tb, t_norm = _prep_blur(tmpl)
    return _fast_cos_score(cb, c_norm, cand_ar, tb, t_norm, tmpl_ar)


def _build_default_font_templates() -> Dict[str, List[Tuple[np.ndarray, float]]]:
    templates: Dict[str, List[Tuple[np.ndarray, float]]] = {str(d): [] for d in range(10)}
    try:
        import pygame

        pygame.font.init()
        for fname in ("segoeui", "arial", "tahoma", "verdana", "calibri"):
            font = pygame.font.SysFont(fname, 44, bold=True)
            for d in range(10):
                surf = font.render(str(d), True, (255, 255, 255), (0, 0, 0))
                arr = pygame.surfarray.array3d(surf).transpose(1, 0, 2)
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                _, bw = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
                norm = _normalize_glyph(bw)
                if norm is not None:
                    templates[str(d)].append(norm)
    except Exception:
        for d in range(10):
            canvas = np.zeros((60, 48), dtype=np.uint8)
            cv2.putText(canvas, str(d), (6, 48), cv2.FONT_HERSHEY_DUPLEX, 1.5, 255, 3, cv2.LINE_AA)
            norm = _normalize_glyph(canvas)
            if norm is not None:
                templates[str(d)].append(norm)
    return templates


def _split_wide_blob(
    bin_crop: np.ndarray, x: int, y: int, cw: int, ch: int, r: float, depth: int = 0
) -> List[Tuple[int, int, int, int, np.ndarray]]:
    if depth >= 3 or cw <= max(ch * 0.94, r * 0.92):
        return [(x, y, x + cw, y + ch, bin_crop)]

    col_sum = np.sum(bin_crop > 0, axis=0)
    lo = max(2, int(cw * 0.25))
    hi = min(cw - 2, int(cw * 0.75))
    if hi <= lo:
        return [(x, y, x + cw, y + ch, bin_crop)]

    split_col = lo + int(np.argmin(col_sum[lo:hi]))
    max_col = max(1, int(np.max(col_sum)))
    if col_sum[split_col] > max_col * 0.44:
        return [(x, y, x + cw, y + ch, bin_crop)]

    left = bin_crop[:, :split_col]
    right = bin_crop[:, split_col:]
    out: List[Tuple[int, int, int, int, np.ndarray]] = []
    if left.shape[1] >= 2 and np.count_nonzero(left) >= 6:
        out.extend(_split_wide_blob(left, x, y, split_col, ch, r, depth + 1))
    if right.shape[1] >= 2 and np.count_nonzero(right) >= 6:
        out.extend(_split_wide_blob(right, x + split_col, y, cw - split_col, ch, r, depth + 1))
    return out or [(x, y, x + cw, y + ch, bin_crop)]


def _extract_digit_boxes(
    num_bgr: np.ndarray,
    r: float,
    gate_cy_rel: Optional[float] = None,
    player: str = "P1",
) -> List[Tuple[int, int, int, int, np.ndarray]]:
    if num_bgr.size == 0:
        return []

    h, w = num_bgr.shape[:2]
    hsv = cv2.cvtColor(num_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(num_bgr, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]

    neutral = gray[sat < 85]
    if neutral.size < 10:
        return []
    bg_val = float(np.percentile(gray, 30))
    fg_peak = float(np.percentile(neutral, 99))
    if (fg_peak - bg_val) < 75.0:
        return []
    thr = max(105, min(168, int(bg_val + (fg_peak - bg_val) * 0.58)))
    mask = ((gray >= thr) & (sat < 85)).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    min_h = max(7, int(r * 0.52))
    max_h = max(16, int(r * 1.55))
    max_w = max(28, int(r * 3.10))
    cy_target = (h * 0.5) if gate_cy_rel is None else gate_cy_rel

    top_y1 = max(0, int(cy_target - r * 0.88))
    top_y2 = max(top_y1 + 1, int(cy_target - r * 0.60))
    bot_y1 = min(h - 1, int(cy_target + r * 0.60))
    bot_y2 = min(h, int(cy_target + r * 0.88))

    pieces: List[Tuple[int, int, int, int, np.ndarray]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch < min_h or ch > max_h or cw < 2 or cw > max_w:
            continue
        if abs((y + ch * 0.5) - cy_target) > max(6.0, r * 0.58):
            continue
        if cv2.contourArea(cnt) < max(7.0, r * 0.40):
            continue

        edge_flush = x <= 0 or (x + cw) >= w
        if edge_flush and cw >= ch * 0.35:
            continue

        blob = mask[y : y + ch, x : x + cw]
        fill_ratio = float(np.count_nonzero(blob)) / float(max(1, cw * ch))
        if cw >= ch * 0.58 and fill_ratio > 0.88:
            continue

        if top_y2 > top_y1 and bot_y2 > bot_y1:
            top_slice = gray[top_y1:top_y2, x : x + cw]
            bot_slice = gray[bot_y1:bot_y2, x : x + cw]
            if top_slice.size >= 3 and bot_slice.size >= 3:
                top_dark = float(np.count_nonzero(top_slice < 128)) / float(top_slice.size)
                bot_dark = float(np.count_nonzero(bot_slice < 128)) / float(bot_slice.size)
                if top_dark < 0.45 or bot_dark < 0.45:
                    continue

        rx1 = max(0, x - 3)
        ry1 = max(0, y - 3)
        rx2 = min(w, x + cw + 3)
        ry2 = min(h, y + ch + 3)
        ring_gray = gray[ry1:ry2, rx1:rx2]
        ring_mask = mask[ry1:ry2, rx1:rx2]
        outside = ring_gray[ring_mask == 0]
        if outside.size >= 6:
            if float(np.count_nonzero(outside < 115)) / float(outside.size) < 0.45:
                continue

        pieces.extend(_split_wide_blob(blob, x, y, cw, ch, r))

    pieces.sort(key=lambda item: item[0])

    if len(pieces) > 1:
        max_gap = max(12.0, r * 1.25)
        groups: List[List[Tuple[int, int, int, int, np.ndarray]]] = [[pieces[0]]]
        for item in pieces[1:]:
            if item[0] - groups[-1][-1][2] <= max_gap:
                groups[-1].append(item)
            else:
                groups.append([item])

        expected_cx = w * (0.46 if player.upper() == "P1" else 0.54)

        def _group_score(grp: List[Tuple[int, int, int, int, np.ndarray]]) -> float:
            g_max_h = max(it[3] - it[1] for it in grp)
            kept_area = sum(int(np.count_nonzero(it[4])) for it in grp)
            g_cx = 0.5 * (grp[0][0] + grp[-1][2])
            pos_weight = max(0.20, 1.0 - (abs(g_cx - expected_cx) / float(max(1, w))))
            return float(g_max_h) * float(kept_area) * pos_weight

        pieces = max(groups, key=_group_score)

    if len(pieces) > 1:
        g_max_h = max(it[3] - it[1] for it in pieces)
        trimmed = [it for it in pieces if (it[3] - it[1]) >= g_max_h * 0.68]
        if trimmed:
            pieces = trimmed

    return pieces[:4]


class TemplateDigitReader:
    def __init__(self) -> None:
        self.user_templates: Dict[str, List[Tuple[np.ndarray, float]]] = {}
        self._user_prepped: Dict[str, List[Tuple[np.ndarray, float, float]]] = {}
        self.font_templates: Dict[str, List[Tuple[np.ndarray, float]]] = _build_default_font_templates()
        self._font_prepped: Dict[str, List[Tuple[np.ndarray, float, float]]] = {
            digit: [(*_prep_blur(t), ar) for t, ar in items]
            for digit, items in self.font_templates.items()
        }
        self.load_user_templates()

    def _rebuild_user_prepped(self) -> None:
        self._user_prepped = {
            digit: [(*_prep_blur(t), ar) for t, ar in items]
            for digit, items in self.user_templates.items()
        }

    def load_user_templates(self) -> None:
        self.user_templates = {}
        if not TEMPLATES_PATH.exists():
            self._user_prepped = {}
            return
        try:
            raw = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                self._user_prepped = {}
                return
            for digit, items in raw.items():
                if digit not in "0123456789" or not isinstance(items, list):
                    continue
                parsed: List[Tuple[np.ndarray, float]] = []
                for entry in items:
                    bits = entry.get("bits", "")
                    ar = float(entry.get("ar", 0.6))
                    if len(bits) == NORM_W * NORM_H:
                        arr = np.fromiter((1.0 if ch == "1" else 0.0 for ch in bits), dtype=np.float32)
                        parsed.append((arr.reshape((NORM_H, NORM_W)), ar))
                if parsed:
                    self.user_templates[digit] = parsed
        except Exception:
            self.user_templates = {}
        self._rebuild_user_prepped()

    def save_user_templates(self) -> None:
        out: Dict[str, List[Dict[str, Any]]] = {}
        for digit, items in sorted(self.user_templates.items()):
            out[digit] = [
                {
                    "ar": round(ar, 4),
                    "bits": "".join("1" if v > 0.5 else "0" for v in tmpl.ravel()),
                }
                for tmpl, ar in items
            ]
        TEMPLATES_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    def clear_user_templates(self) -> None:
        self.user_templates = {}
        self._user_prepped = {}
        if TEMPLATES_PATH.exists():
            try:
                TEMPLATES_PATH.unlink()
            except Exception:
                pass

    def add_user_template(self, digit: str, norm: np.ndarray, ar: float) -> None:
        if digit not in "0123456789":
            return
        bucket = self.user_templates.setdefault(digit, [])
        cb, c_norm = _prep_blur(norm)
        for tb, t_norm, t_ar in self._user_prepped.get(digit, []):
            if _fast_cos_score(cb, c_norm, ar, tb, t_norm, t_ar) >= 0.95:
                return
        bucket.append((norm.copy(), float(ar)))
        if len(bucket) > 5:
            bucket.pop(0)
        self._rebuild_user_prepped()
        self.save_user_templates()

    @property
    def learned_digits(self) -> Set[str]:
        return set(self.user_templates.keys())

    def classify(self, norm: np.ndarray, ar: float, font_only: bool = False) -> Tuple[str, float]:
        cb, c_norm = _prep_blur(norm)
        best_digit = "1"
        best_score = -1.0

        if not font_only and self._user_prepped:
            for digit, items in self._user_prepped.items():
                for tb, t_norm, t_ar in items:
                    sc = _fast_cos_score(cb, c_norm, ar, tb, t_norm, t_ar)
                    if sc > best_score:
                        best_score = sc
                        best_digit = digit
            if best_score >= 0.72 or len(self._user_prepped) >= 10:
                return best_digit, best_score

        for digit, items in self._font_prepped.items():
            if not font_only and digit in self._user_prepped:
                continue
            for tb, t_norm, t_ar in items:
                sc = _fast_cos_score(cb, c_norm, ar, tb, t_norm, t_ar)
                if sc > best_score:
                    best_score = sc
                    best_digit = digit

        return best_digit, best_score

    def best_user_match_score(self, norm: np.ndarray, ar: float) -> float:
        cb, c_norm = _prep_blur(norm)
        best = 0.0
        for items in self._user_prepped.values():
            for tb, t_norm, t_ar in items:
                sc = _fast_cos_score(cb, c_norm, ar, tb, t_norm, t_ar)
                if sc > best:
                    best = sc
        return best

    def read_int(
        self,
        num_bgr: np.ndarray,
        r: float = 16.0,
        gate_cy_rel: Optional[float] = None,
        player: str = "P1",
    ) -> Optional[int]:
        boxes = _extract_digit_boxes(num_bgr, r, gate_cy_rel, player=player)
        if not boxes:
            return None
        chars: List[str] = []
        for _, _, _, _, bin_crop in boxes:
            norm = _normalize_glyph(bin_crop)
            if norm is None:
                continue
            digit, score = self.classify(norm[0], norm[1])
            if score >= 0.38:
                chars.append(digit)
        if not chars:
            return None
        val = int("".join(chars))
        return max(1, min(999, val))


class DigitReader:
    def __init__(self) -> None:
        self._backend = "template"
        self._rapid = None
        self._pytesseract = None
        self.template_reader = TemplateDigitReader()

        try:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid = RapidOCR()
            self._backend = "rapidocr"
        except Exception:
            try:
                import pytesseract

                self._pytesseract = pytesseract
                self._backend = "pytesseract"
            except Exception:
                self._backend = "template"

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def status_label(self) -> str:
        if self._backend == "template":
            return f"OCR: tmpl ({len(self.template_reader.learned_digits)}/10)"
        return f"OCR: {self._backend}"

    def read_int(
        self,
        num_bgr: np.ndarray,
        r: float = 16.0,
        gate_cy_rel: Optional[float] = None,
        player: str = "P1",
    ) -> Optional[int]:
        if num_bgr.size == 0:
            return None

        if self._backend == "template":
            return self.template_reader.read_int(num_bgr, r, gate_cy_rel, player=player)

        gray = cv2.cvtColor(num_bgr, cv2.COLOR_BGR2GRAY)
        scaled = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        _, thresh = cv2.threshold(scaled, 175, 255, cv2.THRESH_BINARY)
        inv = cv2.bitwise_not(thresh)
        padded = cv2.copyMakeBorder(inv, 14, 14, 18, 18, cv2.BORDER_CONSTANT, value=255)

        text = ""
        if self._backend == "rapidocr" and self._rapid is not None:
            result, _ = self._rapid(padded)
            if result:
                text = "".join(str(item[1]) for item in result)
        elif self._backend == "pytesseract" and self._pytesseract is not None:
            text = self._pytesseract.image_to_string(
                padded,
                config="--psm 7 -c tessedit_char_whitelist=0123456789",
            )

        digits = re.sub(r"[^0-9]", "", text)
        if not digits:
            return self.template_reader.read_int(num_bgr, r, gate_cy_rel, player=player)
        return max(1, min(999, int(digits)))


# --- Hybrid Grid-Locked Gate Detector ---
def _redness_mask(bgr_patch: np.ndarray, min_delta: float = 22.0, min_r: float = 70.0) -> np.ndarray:
    b_ch = bgr_patch[:, :, 0].astype(np.float32)
    g_ch = bgr_patch[:, :, 1].astype(np.float32)
    r_ch = bgr_patch[:, :, 2].astype(np.float32)
    redness = r_ch - np.maximum(g_ch, b_ch)
    return ((redness >= min_delta) & (r_ch >= min_r)).astype(np.uint8) * 255


def _slot_has_gate(col_bgr: np.ndarray, hsv_col: np.ndarray, cx_w: float, cy_w: float, r: float) -> bool:
    h, w = hsv_col.shape[:2]
    x1 = max(0, int(cx_w - r * 1.55))
    y1 = max(0, int(cy_w - r * 1.55))
    x2 = min(w, int(cx_w + r * 1.55))
    y2 = min(h, int(cy_w + r * 1.55))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return False

    patch_hsv = hsv_col[y1:y2, x1:x2]
    ph, pw = patch_hsv.shape[:2]
    yy, xx = np.ogrid[:ph, :pw]
    lx = cx_w - x1
    ly = cy_w - y1
    circle = ((xx - lx) ** 2 + (yy - ly) ** 2) <= (r * 1.12) ** 2

    white_mask = cv2.inRange(patch_hsv, np.array([0, 0, 165]), np.array([179, 80, 255]))
    white_px = int(np.count_nonzero((white_mask > 0) & circle))
    min_white = max(10, int(math.pi * r * r * 0.20))
    if white_px < min_white:
        return False

    red_mask = _redness_mask(col_bgr[y1:y2, x1:x2], min_delta=18.0, min_r=65.0)
    min_red = max(4, int(r * r * 0.030))
    return int(np.count_nonzero(red_mask)) >= min_red


def _find_all_stick_gates(
    col_bgr: np.ndarray, player: str, max_gates: int = 13
) -> List[Tuple[float, float, float]]:
    h, w = col_bgr.shape[:2]
    if h < 12 or w < 20:
        return []

    hsv_col = cv2.cvtColor(col_bgr, cv2.COLOR_BGR2HSV)
    x0, x1 = (0, int(w * 0.50)) if player.upper() == "P1" else (int(w * 0.50), w)
    hsv_half = hsv_col[:, x0:x1]
    bgr_half = col_bgr[:, x0:x1]
    if hsv_half.size == 0:
        return []

    white_mask = cv2.inRange(hsv_half, np.array([0, 0, 190]), np.array([179, 58, 255]))
    red_half = _redness_mask(bgr_half, min_delta=22.0, min_r=70.0)

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    expected_pitch = h / float(max(1, max_gates))
    max_r = max(8.0, expected_pitch * 0.62)
    half_h, half_w = hsv_half.shape[:2]
    candidates: List[Tuple[float, float, float, float, int, int, int, int, float, float]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 35:
            continue
        bx, by, cw, ch = cv2.boundingRect(cnt)
        aspect = cw / float(max(1, ch))
        if not (0.45 <= aspect <= 2.20):
            continue
        (cx_local, cy_w), radius = cv2.minEnclosingCircle(cnt)
        if not (5.0 <= radius <= max_r):
            continue

        rx1 = max(0, int(cx_local - radius * 1.60))
        ry1 = max(0, int(cy_w - radius * 1.60))
        rx2 = min(half_w, int(cx_local + radius * 1.60))
        ry2 = min(half_h, int(cy_w + radius * 1.60))
        red_roi = red_half[ry1:ry2, rx1:rx2]
        if int(np.count_nonzero(red_roi)) < max(5, int(radius * radius * 0.045)):
            continue

        rys, rxs = np.nonzero(red_roi)
        ball_cx = rx1 + float(np.mean(rxs))
        ball_cy = ry1 + float(np.mean(rys))
        candidates.append((area, x0 + cx_local, cy_w, radius, x0 + bx, by, cw, ch, x0 + ball_cx, ball_cy))

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0], reverse=True)
    deduped = []
    for item in candidates:
        _, cx, cy, r, *_ = item
        if any(math.hypot(cx - d[1], cy - d[2]) < max(r, d[3]) * 1.15 for d in deduped):
            continue
        deduped.append(item)

    med_r = float(np.median([d[3] for d in deduped]))
    if len(deduped) >= 3:
        med_cx = float(np.median([d[1] for d in deduped]))
        aligned = [d for d in deduped if abs(d[1] - med_cx) <= max(10.0, med_r * 0.85)]
        if aligned:
            deduped = aligned
            med_r = float(np.median([d[3] for d in deduped]))

    seeds: List[Tuple[float, float, float]] = []
    for _, cx, cy, _, bx, by, cw, ch, ball_cx, ball_cy in deduped:
        if ch < cw * 0.80:
            cy = (by + med_r) if ball_cy > (by + ch * 0.5) else ((by + ch) - med_r)
        if cw < ch * 0.80:
            cx = (bx + med_r) if ball_cx > (bx + cw * 0.5) else ((bx + cw) - med_r)
        seeds.append((cx, cy, med_r))

    seeds.sort(key=lambda g: g[1])
    if len(seeds) < 2:
        return seeds

    col_cx = float(np.median([s[0] for s in seeds]))
    col_r = med_r

    diffs = [
        seeds[i + 1][1] - seeds[i][1]
        for i in range(len(seeds) - 1)
        if 0.72 * expected_pitch <= (seeds[i + 1][1] - seeds[i][1]) <= 1.32 * expected_pitch
    ]
    pitch = float(np.median(diffs)) if diffs else expected_pitch

    angles = [2.0 * math.pi * ((s[1] % pitch) / pitch) for s in seeds]
    sin_sum = sum(math.sin(a) for a in angles)
    cos_sum = sum(math.cos(a) for a in angles)
    phase_angle = math.atan2(sin_sum, cos_sum)
    if phase_angle < 0.0:
        phase_angle += 2.0 * math.pi
    y_phase = (phase_angle / (2.0 * math.pi)) * pitch

    final_gates: List[Tuple[float, float, float]] = []
    y_k = y_phase
    while y_k > col_r * 0.25:
        y_k -= pitch
    y_k += pitch

    while y_k <= h - col_r * 0.25:
        matched = [s for s in seeds if abs(s[1] - y_k) <= pitch * 0.30]
        if matched:
            best_s = min(matched, key=lambda s: abs(s[1] - y_k))
            cx_clamped = max(col_cx - col_r * 0.35, min(col_cx + col_r * 0.35, best_s[0]))
            final_gates.append((cx_clamped, best_s[1], col_r))
        elif _slot_has_gate(col_bgr, hsv_col, col_cx, y_k, col_r):
            final_gates.append((col_cx, y_k, col_r))
        y_k += pitch

    final_gates.sort(key=lambda g: g[1])
    return final_gates[-max_gates:]


def _row_regions(
    w: int, h: int, cx_w: float, cy_w: float, r: float, player: str
) -> Tuple[
    Tuple[int, int, int, int],
    Tuple[int, int, int, int],
    Tuple[int, int, int, int],
    Tuple[int, int, int, int],
]:
    sy1 = max(0, int(cy_w - r * 1.55))
    sy2 = min(h, int(cy_w + r * 1.55))
    sx1 = max(0, int(cx_w - r * 1.65))
    sx2 = min(w, int(cx_w + r * 1.65))

    py1 = max(0, int(cy_w - r * 1.12))
    py2 = min(h, int(cy_w + r * 1.12))
    ny1 = max(0, int(cy_w - r * 1.15))
    ny2 = min(h, int(cy_w + r * 1.15))

    if player.upper() == "P1":
        bx1 = min(w, int(cx_w + r * 1.15))
        bx2 = min(w, int(cx_w + r * 5.75))
        cx1 = min(w, int(cx_w + r * 2.75))
        cx2 = bx2
        nx1 = min(w, int(cx_w + r * 5.85))
        nx2 = min(w, int(cx_w + r * 12.10))
    else:
        bx1 = max(0, int(cx_w - r * 5.75))
        bx2 = max(0, int(cx_w - r * 1.15))
        cx1 = bx1
        cx2 = max(0, int(cx_w - r * 2.75))
        nx1 = max(0, int(cx_w - r * 12.10))
        nx2 = max(0, int(cx_w - r * 5.85))

    return (sx1, sy1, sx2, sy2), (bx1, py1, bx2, py2), (cx1, py1, cx2, py2), (nx1, ny1, nx2, ny2)


def _detect_stick_direction_at_gate(
    col_bgr: np.ndarray, cx_w: float, cy_w: float, radius: float, stick_box: Tuple[int, int, int, int]
) -> int:
    sx1, sy1, sx2, sy2 = stick_box
    crop = col_bgr[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return 5

    ph, pw = crop.shape[:2]
    yy, xx = np.ogrid[:ph, :pw]
    lx = cx_w - sx1
    ly = cy_w - sy1
    in_gate = ((xx - lx) ** 2 + (yy - ly) ** 2) <= (radius * 1.48) ** 2

    b_ch = crop[:, :, 0].astype(np.float32)
    g_ch = crop[:, :, 1].astype(np.float32)
    r_ch = crop[:, :, 2].astype(np.float32)
    redness = r_ch - np.maximum(g_ch, b_ch)
    masked_red = np.where(in_gate & (r_ch >= 70.0), redness, 0.0)
    peak = float(np.max(masked_red))
    if peak < 22.0:
        return 5

    thr = max(22.0, peak * 0.45)
    ball_mask = (masked_red >= thr).astype(np.uint8) * 255

    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 5
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 3:
        return 5
    m = cv2.moments(largest)
    if m["m00"] <= 0:
        return 5

    cx_r = sx1 + m["m10"] / m["m00"]
    cy_r = sy1 + m["m01"] / m["m00"]
    dx = cx_r - cx_w
    dy = cy_r - cy_w
    if math.hypot(dx, dy) < radius * 0.22:
        return 5

    angle_deg = math.degrees(math.atan2(-dy, dx))
    if angle_deg < 0:
        angle_deg += 360.0
    sector = int(((angle_deg + 22.5) % 360.0) // 45.0)
    return {0: 6, 1: 9, 2: 8, 3: 7, 4: 4, 5: 1, 6: 2, 7: 3}[sector]


def _find_compact_button_dot(
    mask: np.ndarray,
    gray_crop: np.ndarray,
    r: float,
    gate_cx_local: float,
    gate_cy_local: float,
    min_gate_dist_ratio: float = 0.0,
) -> Optional[Tuple[int, int, int, int]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    h, w = gray_crop.shape[:2]
    min_area = max(4.0, r * r * 0.025)
    max_dim = max(14.0, r * 1.35)
    pad = max(3, int(round(r * 0.35)))

    yy, xx = np.ogrid[:h, :w]
    gate_mask = ((xx - gate_cx_local) ** 2 + (yy - gate_cy_local) ** 2) <= (r * 1.12) ** 2

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw > max_dim or ch > max_dim:
            continue
        aspect = cw / float(max(1, ch))
        if not (0.40 <= aspect <= 2.40):
            continue

        if min_gate_dist_ratio > 0.0:
            m = cv2.moments(cnt)
            if m["m00"] > 0:
                bx = m["m10"] / m["m00"]
                if abs(bx - gate_cx_local) < r * min_gate_dist_ratio:
                    continue

        rx1 = max(0, x - pad)
        ry1 = max(0, y - pad)
        rx2 = min(w, x + cw + pad)
        ry2 = min(h, y + ch + pad)
        ring_gray = gray_crop[ry1:ry2, rx1:rx2]
        ring_mask = mask[ry1:ry2, rx1:rx2]
        ring_gate = gate_mask[ry1:ry2, rx1:rx2]
        outside = ring_gray[(ring_mask == 0) & (~ring_gate)]
        if outside.size < 6:
            return (x, y, x + cw, y + ch)
        if float(np.count_nonzero(outside < 115)) / float(outside.size) >= 0.45:
            return (x, y, x + cw, y + ch)

    return None


def _detect_buttons_with_boxes(
    col_bgr: np.ndarray,
    btn_box: Tuple[int, int, int, int],
    c_box: Tuple[int, int, int, int],
    cx_w: float,
    cy_w: float,
    r: float,
) -> Tuple[Tuple[str, ...], List[Tuple[str, Tuple[int, int, int, int]]]]:
    found: List[str] = []
    dot_boxes: List[Tuple[str, Tuple[int, int, int, int]]] = []
    dot_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    bx1, by1, bx2, by2 = btn_box
    if bx2 - bx1 >= 6 and by2 - by1 >= 6:
        btn_bgr = col_bgr[by1:by2, bx1:bx2]
        hsv = cv2.cvtColor(btn_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(btn_bgr, cv2.COLOR_BGR2GRAY)
        b_ch = btn_bgr[:, :, 0].astype(np.float32)
        g_ch = btn_bgr[:, :, 1].astype(np.float32)
        r_ch = btn_bgr[:, :, 2].astype(np.float32)
        gx_l = cx_w - bx1
        gy_l = cy_w - by1

        mask_a = cv2.inRange(hsv, np.array([103, 65, 85]), np.array([140, 255, 255]))
        mask_a = cv2.bitwise_and(mask_a, ((b_ch - r_ch) >= 20.0).astype(np.uint8) * 255)
        mask_a = cv2.morphologyEx(mask_a, cv2.MORPH_CLOSE, dot_kernel)
        hit_a = _find_compact_button_dot(mask_a, gray, r, gx_l, gy_l)
        if hit_a is not None:
            found.append("A")
            dot_boxes.append(("A", (bx1 + hit_a[0], by1 + hit_a[1], bx1 + hit_a[2], by1 + hit_a[3])))

        mask_b = cv2.inRange(hsv, np.array([15, 50, 130]), np.array([42, 255, 255]))
        mask_b = cv2.bitwise_and(mask_b, ((np.minimum(r_ch, g_ch) - b_ch) >= 18.0).astype(np.uint8) * 255)
        mask_b = cv2.morphologyEx(mask_b, cv2.MORPH_CLOSE, dot_kernel)
        hit_b = _find_compact_button_dot(mask_b, gray, r, gx_l, gy_l)
        if hit_b is not None:
            found.append("B")
            dot_boxes.append(("B", (bx1 + hit_b[0], by1 + hit_b[1], bx1 + hit_b[2], by1 + hit_b[3])))

        mask_s = cv2.inRange(hsv, np.array([72, 50, 100]), np.array([103, 255, 255]))
        mask_s = cv2.bitwise_and(mask_s, ((np.minimum(g_ch, b_ch) - r_ch) >= 18.0).astype(np.uint8) * 255)
        mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_CLOSE, dot_kernel)
        hit_s = _find_compact_button_dot(mask_s, gray, r, gx_l, gy_l)
        if hit_s is not None:
            found.append("S")
            dot_boxes.append(("S", (bx1 + hit_s[0], by1 + hit_s[1], bx1 + hit_s[2], by1 + hit_s[3])))

    cx1, cy1, cx2, cy2 = c_box
    if cx2 - cx1 >= 6 and cy2 - cy1 >= 6:
        c_bgr = col_bgr[cy1:cy2, cx1:cx2]
        hsv_c = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2HSV)
        gray_c = cv2.cvtColor(c_bgr, cv2.COLOR_BGR2GRAY)
        cb_ch = c_bgr[:, :, 0].astype(np.float32)
        cg_ch = c_bgr[:, :, 1].astype(np.float32)
        cr_ch = c_bgr[:, :, 2].astype(np.float32)
        gx_c = cx_w - cx1
        gy_c = cy_w - cy1
        r1 = cv2.inRange(hsv_c, np.array([0, 70, 80]), np.array([14, 255, 255]))
        r2 = cv2.inRange(hsv_c, np.array([166, 70, 80]), np.array([179, 255, 255]))
        mask_c = cv2.bitwise_and(
            cv2.bitwise_or(r1, r2),
            ((cr_ch - np.maximum(cg_ch, cb_ch)) >= 22.0).astype(np.uint8) * 255,
        )
        mask_c = cv2.morphologyEx(mask_c, cv2.MORPH_CLOSE, dot_kernel)
        hit_c = _find_compact_button_dot(mask_c, gray_c, r, gx_c, gy_c, min_gate_dist_ratio=2.40)
        if hit_c is not None:
            found.append("C")
            dot_boxes.append(("C", (cx1 + hit_c[0], cy1 + hit_c[1], cx1 + hit_c[2], cy1 + hit_c[3])))

    return tuple(b for b in BUTTON_ORDER if b in found), dot_boxes


class InputBarParser:
    def __init__(self, num_rows: int = 13) -> None:
        self.num_rows = num_rows
        self.digit_reader = DigitReader()
        # Tuple: (row_strip, cy_w, parsed_row, rx_left)
        self._row_cache: Dict[int, Tuple[np.ndarray, float, ParsedRow, int]] = {}

    def clear_cache(self) -> None:
        self._row_cache.clear()

    def parse_column(self, col_bgr: np.ndarray, player: str = "P1") -> List[ParsedRow]:
        if col_bgr.size == 0:
            return []

        h, w = col_bgr.shape[:2]
        gates = _find_all_stick_gates(col_bgr, player, max_gates=self.num_rows)
        rows: List[ParsedRow] = []
        new_cache: Dict[int, Tuple[np.ndarray, float, ParsedRow, int]] = {}

        for idx, (cx_w, cy_w, r) in enumerate(gates):
            stick_box, btn_box, c_box, num_box = _row_regions(w, h, cx_w, cy_w, r, player)
            # Scope row cache strictly to the pill interior so moving stage edges don't bust cache
            rx_left = min(stick_box[0], btn_box[0], c_box[0], num_box[0])
            rx_right = max(stick_box[2], btn_box[2], c_box[2], num_box[2])
            ry1 = max(0, int(cy_w - r * 1.15))
            ry2 = min(h, int(cy_w + r * 1.15))
            row_strip = col_bgr[ry1:ry2, rx_left:rx_right]

            cached = self._row_cache.get(idx)
            row_unchanged = False
            if (
                cached is not None
                and cached[3] == rx_left
                and abs(cached[1] - cy_w) <= 1.2
                and cached[0].shape == row_strip.shape
            ):
                b_d, g_d, r_d = cv2.split(cv2.absdiff(cached[0], row_strip))
                max_diff = cv2.max(cv2.max(b_d, g_d), r_d)
                _, hot = cv2.threshold(max_diff, 24, 255, cv2.THRESH_BINARY)
                row_unchanged = cv2.countNonZero(hot) <= 3

            if row_unchanged and cached is not None:
                parsed = cached[2]
            else:
                direction = _detect_stick_direction_at_gate(col_bgr, cx_w, cy_w, r, stick_box)
                buttons, _ = _detect_buttons_with_boxes(col_bgr, btn_box, c_box, cx_w, cy_w, r)
                nx1, ny1, nx2, ny2 = num_box
                frames = (
                    self.digit_reader.read_int(
                        col_bgr[ny1:ny2, nx1:nx2], r=r, gate_cy_rel=cy_w - ny1, player=player
                    )
                    if (nx2 - nx1 >= 6 and ny2 - ny1 >= 6)
                    else None
                )
                parsed = ParsedRow(direction=direction, buttons=buttons, frames=frames or 1)

            new_cache[idx] = (row_strip.copy(), cy_w, parsed, rx_left)
            rows.append(parsed)

        self._row_cache = new_cache
        return rows


def _dirs_adjacent(d1: int, d2: int) -> bool:
    if d1 == d2:
        return True
    x1, y1 = (d1 - 1) % 3, (d1 - 1) // 3
    x2, y2 = (d2 - 1) % 3, (d2 - 1) // 3
    if d1 == 5 or d2 == 5:
        return max(abs(x1 - x2), abs(y1 - y2)) <= 1
    return abs(x1 - x2) + abs(y1 - y2) <= 1


class HistoryStitcher:
    """Fuzzy largest-overlap stitcher resilient to H.264 shimmer without false short wraps."""

    def __init__(self) -> None:
        self._stream: List[ParsedRow] = []
        self._recorded: List[ParsedRow] = []
        self._initialized = False
        self._last_active: Optional[ParsedRow] = None
        self._miss_streak = 0
        self.resync_count = 0
        self.resync_appended = 0
        self.rejected_frames = 0
        self.fed_calls = 0

    def reset(self) -> None:
        self._stream.clear()
        self._recorded.clear()
        self._initialized = False
        self._last_active = None
        self._miss_streak = 0
        self.resync_count = 0
        self.resync_appended = 0
        self.rejected_frames = 0
        self.fed_calls = 0

    def update_active(self, active: ParsedRow) -> None:
        self._last_active = active

    @staticmethod
    def _rows_exact(a: ParsedRow, b: ParsedRow) -> bool:
        return a.direction == b.direction and a.buttons == b.buttons and a.frames == b.frames

    @staticmethod
    def _row_similarity(a: ParsedRow, b: ParsedRow) -> float:
        if a.direction == b.direction and a.buttons == b.buttons:
            if a.frames == b.frames:
                return 1.0
            if abs(a.frames - b.frames) <= 3:
                return 0.85
            return 0.68
        if a.direction == b.direction and len(set(a.buttons) ^ set(b.buttons)) == 1:
            if a.frames == b.frames:
                return 0.68
            return 0.55 if abs(a.frames - b.frames) <= 3 else 0.42
        if a.buttons == b.buttons and _dirs_adjacent(a.direction, b.direction):
            if a.buttons:
                return 0.65 if a.frames == b.frames else (0.50 if abs(a.frames - b.frames) <= 3 else 0.35)
            if a.frames == b.frames:
                return 0.55
        return 0.0

    def feed_snapshot(self, visible_rows: List[ParsedRow]) -> None:
        if not visible_rows:
            return

        self.fed_calls += 1
        finalized = visible_rows[:-1]
        self._last_active = visible_rows[-1]

        if not self._initialized:
            self._stream = list(finalized)
            self._initialized = True
            self._miss_streak = 0
            return

        if not finalized:
            return

        if not self._stream:
            self._stream.extend(finalized)
            self._recorded.extend(finalized)
            self._miss_streak = 0
            return

        max_overlap = min(len(self._stream), len(finalized))
        matched_overlap: Optional[int] = None
        both_long = len(self._stream) >= 6 and len(finalized) >= 6

        # Pass 1a: strong exact overlap (>= 4 rows when both windows are long)
        min_strong = min(max_overlap, 4) if both_long else 1
        for overlap in range(max_overlap, min_strong - 1, -1):
            tail = self._stream[-overlap:]
            head = finalized[:overlap]
            if all(self._rows_exact(a, b) for a, b in zip(tail, head)):
                matched_overlap = overlap
                break

        # Pass 2: fuzzy largest-overlap runs BEFORE short exact (2-3 row) fallback
        # so one wobbly digit mid-column never causes a false short wrap & duplicate
        if matched_overlap is None and max_overlap >= 3:
            for overlap in range(max_overlap, 2, -1):
                tail = self._stream[-overlap:]
                head = finalized[:overlap]
                scores = [self._row_similarity(a, b) for a, b in zip(tail, head)]
                avg_score = sum(scores) / float(overlap)
                dir_hits = sum(1 for a, b in zip(tail, head) if _dirs_adjacent(a.direction, b.direction))
                exact_hits = sum(1 for a, b in zip(tail, head) if self._rows_exact(a, b))
                if (
                    (avg_score >= 0.70 and (dir_hits / float(overlap)) >= 0.65 and exact_hits >= 1)
                    or (overlap >= 5 and avg_score >= 0.78 and (dir_hits / float(overlap)) >= 0.70)
                ):
                    matched_overlap = overlap
                    break

        # Pass 1b: short exact fallback (2-3 rows) only if fuzzy long-overlap failed
        if matched_overlap is None and both_long:
            for overlap in range(min(3, max_overlap), 1, -1):
                tail = self._stream[-overlap:]
                head = finalized[:overlap]
                if all(self._rows_exact(a, b) for a, b in zip(tail, head)):
                    matched_overlap = overlap
                    break

        if matched_overlap is None:
            if len(self._stream) >= 4 and len(finalized) >= 4:
                self._miss_streak += 1
                self.rejected_frames += 1
                if self._miss_streak < 4:
                    return

                best_ov = 0
                for overlap in range(max_overlap, 0, -1):
                    tail = self._stream[-overlap:]
                    head = finalized[:overlap]
                    scores = [self._row_similarity(a, b) for a, b in zip(tail, head)]
                    avg_score = sum(scores) / float(overlap)
                    if overlap >= 2 and avg_score >= 0.55:
                        best_ov = overlap
                        break
                    if overlap == 1 and self._rows_exact(tail[0], head[0]):
                        best_ov = 1
                        break

                new_rows = finalized[best_ov:]
                if new_rows:
                    self._recorded.extend(new_rows)
                    self.resync_appended += len(new_rows)
                self._stream = list(finalized)[-30:]
                self._miss_streak = 0
                self.resync_count += 1
                return
            matched_overlap = 0

        self._miss_streak = 0
        new_rows = finalized[matched_overlap:]
        if new_rows:
            self._stream.extend(new_rows)
            self._stream = self._stream[-30:]
            self._recorded.extend(new_rows)

    def finish(self) -> List[ParsedRow]:
        result = list(self._recorded)
        if self._last_active is not None:
            if self._last_active.direction != 5 or self._last_active.buttons:
                result.append(self._last_active)
        return result

    @property
    def captured_count(self) -> int:
        return len(self._recorded)


class ScreenRecorder:
    """Background screen-capture thread with global F7/F8 (play/clear-rec) and F9/F10 (record) hotkeys."""

    def __init__(
        self,
        on_chart_ready: Optional[Callable[[ComboChart], None]] = None,
        on_play_hotkey: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = load_config()
        self.player = "P1"
        self.on_chart_ready = on_chart_ready
        self.on_play_hotkey = on_play_hotkey
        self.parser = InputBarParser(num_rows=int(self.config.get("num_rows", 13)))
        self.stitcher = HistoryStitcher()

        self._recording = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._reset_event = threading.Event()
        self._hotkey_listener = None
        self._diag: Dict[str, Any] = {}
        self.last_status = self.parser.digit_reader.status_label

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def captured_rows(self) -> int:
        return self.stitcher.captured_count

    def start_global_hotkeys(self) -> None:
        try:
            from pynput import keyboard

            def on_press(key: Any) -> None:
                if key == keyboard.Key.f9:
                    self.start_recording()
                elif key == keyboard.Key.f10:
                    self.stop_recording()
                elif key == keyboard.Key.f7 and self.on_play_hotkey is not None:
                    self.on_play_hotkey("play_toggle")
                elif key == keyboard.Key.f8 and self.on_play_hotkey is not None:
                    self.on_play_hotkey("play_restart")

            self._hotkey_listener = keyboard.Listener(on_press=on_press)
            self._hotkey_listener.daemon = True
            self._hotkey_listener.start()
        except Exception as exc:
            self.last_status = f"Hotkeys unavailable ({exc}); use UI buttons."

    def stop_global_hotkeys(self) -> None:
        if self._hotkey_listener is not None:
            self._hotkey_listener.stop()
            self._hotkey_listener = None

    def set_player(self, player: str) -> None:
        self.player = "P2" if player.upper() == "P2" else "P1"
        self.parser.clear_cache()

    def _get_full_box(self, monitor: Dict[str, int]) -> Dict[str, int]:
        key = "p1_roi" if self.player == "P1" else "p2_roi"
        x1, y1, x2, y2 = self.config[key]
        left = monitor["left"] + int(monitor["width"] * x1)
        top = monitor["top"] + int(monitor["height"] * y1)
        width = max(20, int(monitor["width"] * (x2 - x1)))
        full_h = max(52, int(monitor["height"] * (y2 - y1)))
        return {"left": left, "top": top, "width": width, "height": full_h}

    def start_recording(self) -> None:
        with self._lock:
            if self._recording:
                return
            self._recording = True
            self._reset_event.clear()
            self.parser.clear_cache()
            self.stitcher.reset()
            self._diag = {
                "polls": 0,
                "nonempty_polls": 0,
                "min_gates": 99,
                "max_gates": 0,
                "partial_skipped": 0,
                "poll_ms_sum": 0.0,
                "max_poll_ms": 0.0,
            }
            self.last_status = f"Recording {self.player}... (Press F10 or Stop)"
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def reset_recording(self) -> bool:
        with self._lock:
            if not self._recording:
                return False
            self._reset_event.set()
            self.last_status = f"REC {self.player} cleared — recording..."
            return True

    def _write_debug_log(self, rows: List[ParsedRow], note_count: int) -> None:
        try:
            polls = max(0, int(self._diag.get("polls", 0)))
            avg_ms = (float(self._diag.get("poll_ms_sum", 0.0)) / float(polls)) if polls else 0.0
            max_ms = float(self._diag.get("max_poll_ms", 0.0))
            min_g = self._diag.get("min_gates", 0)
            if min_g == 99:
                min_g = 0
            lines = [
                f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
                f"player: {self.player}",
                f"polls: {polls}  nonempty_polls: {self._diag.get('nonempty_polls', 0)}  avg_poll_ms: {avg_ms:.1f}  max_poll_ms: {max_ms:.1f}",
                f"gates_seen: min={min_g}  max={self._diag.get('max_gates', 0)}  partial_skipped: {self._diag.get('partial_skipped', 0)}",
                f"fed_calls: {self.stitcher.fed_calls}  rejected_frames: {self.stitcher.rejected_frames}  resyncs: {self.stitcher.resync_count}  resync_appended: {self.stitcher.resync_appended}",
                f"captured_rows: {len(rows)}  merged_notes: {note_count}",
                "first_rows: " + " | ".join(r.short() for r in rows[:6]),
                "last_rows:  " + " | ".join(r.short() for r in rows[-6:]),
            ]
            DEBUG_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass

    def stop_recording(self) -> Optional[ComboChart]:
        with self._lock:
            if not self._recording:
                return None
            self._recording = False
            thread = self._thread
            self._thread = None

        if thread is not None:
            thread.join(timeout=1.5)

        if self._reset_event.is_set():
            self._reset_event.clear()
            self.stitcher.reset()

        rows = self.stitcher.finish()
        chart = ComboChart.from_raw_rows(
            [r.to_dict() for r in rows],
            name=f"{self.player} Captured Combo",
            player=self.player,
        )
        self._write_debug_log(rows, len(chart.notes))
        if not rows:
            self.last_status = "0 rows (see capture_debug.log)"
        else:
            resync_tag = f", {self.stitcher.resync_count} resync" if self.stitcher.resync_count else ""
            self.last_status = f"Captured {len(chart.notes)} notes ({len(rows)} rows{resync_tag})."
        if self.on_chart_ready is not None:
            self.on_chart_ready(chart)
        return chart

    def _loop(self) -> None:
        interval = 1.0 / max(5.0, float(self.config.get("sample_hz", 60)))
        mon_idx = int(self.config.get("monitor_index", 1))
        last_committed: Optional[List[ParsedRow]] = None
        expected_gates = 0
        partial_streak = 0
        startup_partial = 0
        win_timer = False
        if sys.platform == "win32":
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                win_timer = True
            except Exception:
                pass
        try:
            with mss.mss() as sct:
                monitor = sct.monitors[min(mon_idx, len(sct.monitors) - 1)]
                box = self._get_full_box(monitor)
                while self._recording:
                    t0 = time.perf_counter()
                    if self._reset_event.is_set():
                        self._reset_event.clear()
                        self.parser.clear_cache()
                        self.stitcher.reset()
                        last_committed = None
                        expected_gates = 0
                        partial_streak = 0
                        startup_partial = 0

                    shot = sct.grab(box)
                    bgr = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
                    rows = self.parser.parse_column(bgr, self.player)
                    work_ms = (time.perf_counter() - t0) * 1000.0
                    self._diag["polls"] = self._diag.get("polls", 0) + 1
                    self._diag["poll_ms_sum"] = self._diag.get("poll_ms_sum", 0.0) + work_ms
                    self._diag["max_poll_ms"] = max(self._diag.get("max_poll_ms", 0.0), work_ms)

                    if rows:
                        n_g = len(rows)
                        self._diag["nonempty_polls"] = self._diag.get("nonempty_polls", 0) + 1
                        self._diag["min_gates"] = min(self._diag.get("min_gates", 99), n_g)
                        self._diag["max_gates"] = max(self._diag.get("max_gates", 0), n_g)

                        skip_partial = False
                        if n_g >= 10:
                            expected_gates = max(expected_gates, n_g)
                            partial_streak = 0
                            startup_partial = 0
                        elif expected_gates == 0 and startup_partial < 12:
                            # Wait briefly past startup fades/transitions before seeding a short bar
                            startup_partial += 1
                            self._diag["partial_skipped"] = self._diag.get("partial_skipped", 0) + 1
                            skip_partial = True
                        elif expected_gates >= 10 and n_g < expected_gates - 3:
                            partial_streak += 1
                            if partial_streak < 8:
                                self._diag["partial_skipped"] = self._diag.get("partial_skipped", 0) + 1
                                skip_partial = True
                            else:
                                expected_gates = n_g
                                partial_streak = 0
                        else:
                            partial_streak = 0

                        if not skip_partial:
                            self.stitcher.update_active(rows[-1])
                            finalized = rows[:-1]
                            if finalized != last_committed:
                                self.stitcher.feed_snapshot(rows)
                                last_committed = finalized

                    elapsed = time.perf_counter() - t0
                    if elapsed < interval:
                        time.sleep(interval - elapsed)
        finally:
            if win_timer:
                try:
                    ctypes.windll.winmm.timeEndPeriod(1)
                except Exception:
                    pass

    def collect_digit_crops(self, force_all: bool = False) -> List[Dict[str, Any]]:
        mon_idx = int(self.config.get("monitor_index", 1))
        with mss.mss() as sct:
            monitor = sct.monitors[min(mon_idx, len(sct.monitors) - 1)]
            full_box = self._get_full_box(monitor)
            shot = sct.grab(full_box)
        col_bgr = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
        h, w = col_bgr.shape[:2]
        num_rows = int(self.config.get("num_rows", 13))
        gates = _find_all_stick_gates(col_bgr, self.player, max_gates=num_rows)
        tmpl_reader = self.parser.digit_reader.template_reader

        queued: List[Dict[str, Any]] = []
        for cx_w, cy_w, r in gates:
            _, _, _, num_box = _row_regions(w, h, cx_w, cy_w, r, self.player)
            nx1, ny1, nx2, ny2 = num_box
            if nx2 - nx1 < 6 or ny2 - ny1 < 6:
                continue
            num_bgr = col_bgr[ny1:ny2, nx1:nx2]
            boxes = _extract_digit_boxes(num_bgr, r=r, gate_cy_rel=cy_w - ny1, player=self.player)
            for bx1, by1, bx2, by2, bin_crop in boxes:
                norm_res = _normalize_glyph(bin_crop)
                if norm_res is None:
                    continue
                norm, ar = norm_res

                if not force_all and tmpl_reader.best_user_match_score(norm, ar) >= 0.93:
                    continue
                if any(_score_glyph(norm, ar, q["norm"], q["ar"]) >= 0.93 for q in queued):
                    continue

                guess, _ = tmpl_reader.classify(norm, ar, font_only=True)
                queued.append(
                    {
                        "norm": norm,
                        "ar": ar,
                        "crop_rgb": cv2.cvtColor(num_bgr[by1:by2, bx1:bx2], cv2.COLOR_BGR2RGB),
                        "context_rgb": cv2.cvtColor(num_bgr, cv2.COLOR_BGR2RGB),
                        "box": (bx1, by1, bx2, by2),
                        "guess": guess,
                    }
                )
        return queued

    def calibrate_roi(self) -> bool:
        mon_idx = int(self.config.get("monitor_index", 1))
        with mss.mss() as sct:
            monitor = sct.monitors[min(mon_idx, len(sct.monitors) - 1)]
            shot = sct.grab(monitor)
        bgr = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
        full_h, full_w = bgr.shape[:2]

        scale = min(1.0, 1280.0 / float(full_w))
        preview = cv2.resize(bgr, (int(full_w * scale), int(full_h * scale)))

        win_title = f"Drag around {self.player} 13-row input column, then press ENTER (ESC to cancel)"
        rect = cv2.selectROI(win_title, preview, fromCenter=False, showCrosshair=True)
        try:
            cv2.destroyWindow(win_title)
        except cv2.error:
            pass

        x, y, w, h = rect
        if w < 10 or h < 30:
            self.last_status = "Calibration cancelled."
            return False

        x1 = (x / scale) / full_w
        y1 = (y / scale) / full_h
        x2 = ((x + w) / scale) / full_w
        y2 = ((y + h) / scale) / full_h

        key = "p1_roi" if self.player == "P1" else "p2_roi"
        self.config[key] = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
        save_config(self.config)
        self.parser.clear_cache()

        full_box = self._get_full_box(monitor)
        dy0 = max(0, full_box["top"] - monitor["top"])
        dy1 = min(full_h, dy0 + full_box["height"])
        dx0 = max(0, full_box["left"] - monitor["left"])
        dx1 = min(full_w, dx0 + full_box["width"])
        dbg = bgr[dy0:dy1, dx0:dx1].copy()

        dot_colors = {
            "A": (255, 130, 60),
            "B": (40, 220, 255),
            "C": (80, 80, 255),
            "S": (220, 255, 60),
        }

        if dbg.size > 0:
            dh, dw = dbg.shape[:2]
            num_rows = int(self.config.get("num_rows", 13))
            gates = _find_all_stick_gates(dbg, self.player, max_gates=num_rows)
            for cx_w, cy_w, r in gates:
                sx, bx, cx, nx = _row_regions(dw, dh, cx_w, cy_w, r, self.player)
                direction = _detect_stick_direction_at_gate(dbg, cx_w, cy_w, r, sx)
                buttons, dot_boxes = _detect_buttons_with_boxes(dbg, bx, cx, cx_w, cy_w, r)

                cv2.circle(dbg, (int(cx_w), int(cy_w)), int(r), (255, 0, 255), 1)
                cv2.rectangle(dbg, (sx[0], sx[1]), (sx[2], sx[3]), (0, 165, 255), 1)
                cv2.rectangle(dbg, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 0), 1)
                cv2.rectangle(dbg, (cx[0], cx[1]), (cx[2], cx[3]), (0, 0, 255), 1)
                cv2.rectangle(dbg, (nx[0], nx[1]), (nx[2], nx[3]), (255, 255, 0), 1)

                for b_name, (dx_1, dy_1, dx_2, dy_2) in dot_boxes:
                    cv2.rectangle(dbg, (dx_1 - 1, dy_1 - 1), (dx_2 + 1, dy_2 + 1), dot_colors[b_name], 1)

                frames_val = None
                if nx[2] - nx[0] >= 6 and nx[3] - nx[1] >= 6:
                    num_bgr = dbg[nx[1] : nx[3], nx[0] : nx[2]]
                    for dbx1, dby1, dbx2, dby2, _ in _extract_digit_boxes(
                        num_bgr, r=r, gate_cy_rel=cy_w - nx[1], player=self.player
                    ):
                        cv2.rectangle(
                            dbg,
                            (nx[0] + dbx1, nx[1] + dby1),
                            (nx[0] + dbx2, nx[1] + dby2),
                            (0, 255, 255),
                            1,
                        )
                    frames_val = self.parser.digit_reader.read_int(
                        num_bgr, r=r, gate_cy_rel=cy_w - nx[1], player=self.player
                    )

                btn_str = "".join(buttons) if buttons else "-"
                label = f"{direction} {btn_str} {frames_val or '?'}f"
                cv2.putText(
                    dbg,
                    label,
                    (nx[0] + 2, max(11, nx[1] - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imwrite(str(APP_DIR / "debug_calibration.png"), dbg)

        self.last_status = f"Saved {self.player} ROI + debug image."
        return True