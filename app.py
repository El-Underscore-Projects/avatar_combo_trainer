from __future__ import annotations

import os

# Must be set before importing/initializing pygame so SDL2 reads controllers while unfocused
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"

import ctypes
import math
import queue
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pygame

from chart_io import (
    BUTTON_ORDER,
    DIR_LANE_TO_NUMPAD,
    DIR_LANES,
    LANE_INDEX,
    LANE_ORDER,
    NUMPAD_TO_DIR_LANES,
    ComboChart,
    ComboNote,
    MotionPattern,
    make_sample_chart,
)
from screen_reader import ScreenRecorder, save_config

# --- Windows Native Helpers (Background Keyboard + Always-on-Top) ---
_WIN32 = sys.platform == "win32"
_USER32 = None
if _WIN32:
    try:
        from ctypes import wintypes

        _USER32 = ctypes.windll.user32
        _USER32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        _USER32.GetAsyncKeyState.restype = wintypes.SHORT
        _USER32.SetWindowPos.argtypes = [
            wintypes.HWND,
            wintypes.HWND,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            wintypes.UINT,
        ]
        _USER32.SetWindowPos.restype = wintypes.BOOL
    except Exception:
        _USER32 = None

_VK_MAP = {
    "LEFT": 0x25, "UP": 0x26, "RIGHT": 0x27, "DOWN": 0x28,
    "A_KEY": 0x41, "D_KEY": 0x44, "S_KEY": 0x53, "W_KEY": 0x57,
    "A": 0x4A, "B": 0x4B, "C": 0x4C, "S": 0x49,  # J, K, L, I
    "STATE": 0x55,  # U
}

BIND_ORDER: Tuple[str, ...] = BUTTON_ORDER + ("STATE", "RESET", "STOP")
DEFAULT_STATE_BIND: Dict[str, Any] = {"type": "btn", "index": 6}  # Xbox Select / View
DEFAULT_STOP_BIND: Dict[str, Any] = {"type": "btn", "index": 7}   # Xbox Start / Menu


def _set_window_topmost(enabled: bool) -> bool:
    if not _WIN32 or _USER32 is None:
        return False
    try:
        from ctypes import wintypes

        hwnd = pygame.display.get_wm_info().get("window")
        if not hwnd:
            return False
        insert_after = wintypes.HWND(-1 if enabled else -2)
        flags = 0x0001 | 0x0002 | 0x0010  # SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE
        return bool(_USER32.SetWindowPos(wintypes.HWND(hwnd), insert_after, 0, 0, 0, 0, flags))
    except Exception:
        return False


def _vk_down(vk: int) -> bool:
    if _USER32 is None:
        return False
    return (_USER32.GetAsyncKeyState(vk) & 0x8000) != 0


# --- Palette & Layout ---
WIN_W, WIN_H = 1280, 800
TOP_BAR_H = 62
BG_COLOR = (18, 20, 26)
PANEL_COLOR = (28, 31, 40)
BORDER_COLOR = (58, 64, 80)
TEXT_COLOR = (238, 240, 246)
MUTED_TEXT = (150, 158, 178)
STATE_COLOR = (255, 210, 75)
ANCHOR_COLOR = (70, 235, 225)
GAP_COLOR = (128, 198, 255)
RIPPLE_COLOR = (245, 165, 65)

SPLIT_LANES: Tuple[str, ...] = LANE_ORDER  # L, D, R, U, A, B, C, S
DIR_MODE_LANES: Tuple[str, ...] = ("DIR",) + BUTTON_ORDER  # DIR, A, B, C, S

LANE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "DIR": (235, 145, 55),
    "L": (242, 118, 66),   # Coral orange
    "D": (238, 154, 52),   # Tangerine
    "R": (245, 186, 62),   # Amber
    "U": (226, 132, 96),   # Peach orange
    "A": (66, 135, 245),   # Blue
    "B": (240, 200, 48),   # Yellow
    "C": (235, 72, 72),    # Red
    "S": (54, 198, 175),   # Teal
}

MOTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "QCF": (82, 224, 255),   # Bright cyan (236 -> right)
    "QCB": (255, 124, 229),  # Bright magenta (214 -> left)
}

DIR_LABELS = {
    1: "DL", 2: "D", 3: "DR",
    4: "L",  5: "N", 6: "R",
    7: "UL", 8: "U", 9: "UR",
}

DIR_VECTORS = {
    1: (-0.7071, 0.7071),
    2: (0.0, 1.0),
    3: (0.7071, 0.7071),
    4: (-1.0, 0.0),
    5: (0.0, 0.0),
    6: (1.0, 0.0),
    7: (-0.7071, -0.7071),
    8: (0.0, -1.0),
    9: (0.7071, -0.7071),
}

BG_MODES: Tuple[str, ...] = ("PAD", "BOTH", "OFF")
BG_LABELS: Dict[str, str] = {
    "PAD": "BG: Pad",
    "BOTH": "BG: Pad+KB",
    "OFF": "BG: OFF",
}


@dataclass
class ButtonStep:
    frame: int
    buttons: Set[str]
    is_anchor: bool


@dataclass
class AnchorSnap:
    anchor_frame: int
    section_drift: float
    cum_shift: float


@dataclass
class GhostRun:
    run_num: int
    chart: ComboChart
    start_frame: float
    accuracy: float
    snaps: List[AnchorSnap] = field(default_factory=list)


def _lanes_for_mode(dir_mode: str) -> Tuple[str, ...]:
    return DIR_MODE_LANES if dir_mode == "DIR" else SPLIT_LANES


# --- Chart Snapshot & Undo/Redo Stack ---
ChartSnapshot = Tuple[str, int, str, Tuple[Tuple[int, int, str, bool], ...]]


def _clone_notes(notes: List[ComboNote]) -> List[ComboNote]:
    return [
        ComboNote(int(n.start_frame), max(1, int(n.duration)), n.lane, bool(getattr(n, "anchor", False)))
        for n in notes
    ]


def _snapshot_chart(chart: ComboChart) -> ChartSnapshot:
    return (
        chart.name,
        int(chart.fps),
        chart.player,
        tuple(
            (int(n.start_frame), max(1, int(n.duration)), n.lane, bool(getattr(n, "anchor", False)))
            for n in chart.notes
        ),
    )


def _restore_chart(chart: ComboChart, snap: ChartSnapshot) -> None:
    chart.name, chart.fps, chart.player, note_tuples = snap
    chart.notes = [ComboNote(s, d, ln, anc) for s, d, ln, anc in note_tuples]


def _subtract_interval_from_list(
    notes: List[ComboNote], rem_start: int, rem_end: int
) -> List[ComboNote]:
    if rem_end <= rem_start:
        return list(notes)
    out: List[ComboNote] = []
    for n in notes:
        s, e = n.start_frame, n.end_frame
        if e <= rem_start or s >= rem_end:
            out.append(n)
        else:
            if s < rem_start:
                out.append(ComboNote(s, rem_start - s, n.lane))
            if e > rem_end:
                out.append(ComboNote(rem_end, e - rem_end, n.lane))
    return out


def _subtract_dir_spans(
    notes: List[ComboNote], spans: List[Tuple[int, int]]
) -> List[ComboNote]:
    if not spans:
        return _clone_notes(notes)
    btn_notes = [
        ComboNote(n.start_frame, n.duration, n.lane, bool(getattr(n, "anchor", False)))
        for n in notes
        if n.lane in BUTTON_ORDER
    ]
    dir_by_lane: Dict[str, List[ComboNote]] = {ln: [] for ln in DIR_LANES}
    for n in notes:
        if n.lane in dir_by_lane:
            dir_by_lane[n.lane].append(ComboNote(n.start_frame, n.duration, n.lane))
    for s, e in spans:
        for ln in DIR_LANES:
            dir_by_lane[ln] = _subtract_interval_from_list(dir_by_lane[ln], s, e)
    return btn_notes + [n for ln in DIR_LANES for n in dir_by_lane[ln]]


def _apply_ripple_at(notes: List[ComboNote], anchor_f: int, delta_f: int) -> None:
    """Shift notes starting >= anchor_f and stretch/shrink notes spanning across anchor_f."""
    if delta_f == 0:
        return
    for n in notes:
        if n.start_frame >= anchor_f:
            n.start_frame = max(0, n.start_frame + delta_f)
        elif n.end_frame > anchor_f:
            n.duration = max(1, n.duration + delta_f)


def _apply_button_gap_delta(
    notes: List[ComboNote], gs: int, ge: int, delta_f: int
) -> None:
    """Resize button gap [gs, ge) by delta_f: shift notes >= ge, stretch holds spanning ge."""
    if delta_f == 0:
        return
    new_ge = max(gs, ge + delta_f)
    for n in notes:
        if n.start_frame >= ge:
            n.start_frame = max(gs, n.start_frame + delta_f)
        elif n.end_frame > ge:
            n.duration = max(1, n.duration + delta_f)
        elif delta_f < 0 and n.start_frame >= gs and n.end_frame > new_ge:
            # Pull directional motions trapped inside the shrunken region back with the next button
            shift = max(gs - n.start_frame, delta_f)
            n.start_frame += shift


class UndoManager:
    def __init__(self, max_depth: int = 100) -> None:
        self.max_depth = max_depth
        self.undo_stack: List[ChartSnapshot] = []
        self.redo_stack: List[ChartSnapshot] = []

    def push_snapshot(self, snap: ChartSnapshot) -> None:
        if self.undo_stack and self.undo_stack[-1] == snap:
            return
        self.undo_stack.append(snap)
        if len(self.undo_stack) > self.max_depth:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def push(self, chart: ComboChart) -> None:
        self.push_snapshot(_snapshot_chart(chart))

    def undo(self, chart: ComboChart) -> Optional[str]:
        if not self.undo_stack:
            return "Nothing to undo."
        curr = _snapshot_chart(chart)
        prev = self.undo_stack.pop()
        self.redo_stack.append(curr)
        _restore_chart(chart, prev)
        return f"Undo ({len(self.undo_stack)} left)"

    def redo(self, chart: ComboChart) -> Optional[str]:
        if not self.redo_stack:
            return "Nothing to redo."
        curr = _snapshot_chart(chart)
        nxt = self.redo_stack.pop()
        self.undo_stack.append(curr)
        _restore_chart(chart, nxt)
        return f"Redo ({len(self.redo_stack)} left)"


# --- Vector Drawing Helpers ---
def draw_dir_arrow(
    surf: pygame.Surface,
    cx: float,
    cy: float,
    direction: int,
    radius: float,
    color: Tuple[int, int, int],
) -> None:
    vx, vy = DIR_VECTORS.get(direction, (0.0, 0.0))
    if vx == 0.0 and vy == 0.0:
        pygame.draw.circle(surf, color, (int(cx), int(cy)), max(2, int(radius * 0.35)))
        return

    px, py = -vy, vx
    tail = (cx - vx * radius * 0.78, cy - vy * radius * 0.78)
    head_base = (cx + vx * radius * 0.12, cy + vy * radius * 0.12)
    tip = (cx + vx * radius * 0.90, cy + vy * radius * 0.90)
    wing_l = (cx + vx * radius * 0.05 + px * radius * 0.56, cy + vy * radius * 0.05 + py * radius * 0.56)
    wing_r = (cx + vx * radius * 0.05 - px * radius * 0.56, cy + vy * radius * 0.05 - py * radius * 0.56)

    width = max(2, int(round(radius * 0.28)))
    pygame.draw.line(surf, color, tail, head_base, width)
    pygame.draw.polygon(surf, color, [tip, wing_l, wing_r])


def _quad_bezier_points(
    p0: Tuple[float, float],
    pc: Tuple[float, float],
    p1: Tuple[float, float],
    steps: int = 18,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / float(steps)
        u = 1.0 - t
        x = u * u * p0[0] + 2.0 * u * t * pc[0] + t * t * p1[0]
        y = u * u * p0[1] + 2.0 * u * t * pc[1] + t * t * p1[1]
        pts.append((x, y))
    return pts


def _draw_curved_link(
    surf: pygame.Surface,
    p0: Tuple[float, float],
    pc: Tuple[float, float],
    p1: Tuple[float, float],
    color: Tuple[int, int, int],
    width: int = 3,
    arrow_size: float = 8.0,
) -> List[Tuple[float, float]]:
    pts = _quad_bezier_points(p0, pc, p1, steps=18)
    outline = tuple(int(c * 0.28) for c in color)
    pygame.draw.lines(surf, outline, False, pts, width + 4)
    pygame.draw.lines(surf, color, False, pts, width)

    dx = pts[-1][0] - pts[-2][0]
    dy = pts[-1][1] - pts[-2][1]
    length = math.hypot(dx, dy)
    if length > 0.01:
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        tip = pts[-1]
        wing_l = (tip[0] - ux * arrow_size + px * arrow_size * 0.58, tip[1] - uy * arrow_size + py * arrow_size * 0.58)
        wing_r = (tip[0] - ux * arrow_size - px * arrow_size * 0.58, tip[1] - uy * arrow_size - py * arrow_size * 0.58)
        pygame.draw.polygon(surf, color, [tip, wing_l, wing_r])
    return pts


def _draw_motion_badge(
    surf: pygame.Surface,
    cx: float,
    cy: float,
    text: str,
    color: Tuple[int, int, int],
    font: pygame.font.Font,
) -> None:
    lbl = font.render(text, True, color)
    pad_x, pad_y = 6, 2
    rect = pygame.Rect(0, 0, lbl.get_width() + pad_x * 2, lbl.get_height() + pad_y * 2)
    rect.center = (int(cx), int(cy))
    pygame.draw.rect(surf, (14, 17, 24), rect, border_radius=5)
    pygame.draw.rect(surf, color, rect, 1, border_radius=5)
    surf.blit(lbl, lbl.get_rect(center=rect.center))


def _draw_dashed_hline(
    surf: pygame.Surface,
    x0: float,
    x1: float,
    y: float,
    color: Tuple[int, int, int],
    dash: int = 5,
    gap: int = 4,
    width: int = 2,
) -> None:
    left, right = (x0, x1) if x0 <= x1 else (x1, x0)
    curr = left
    while curr < right:
        nxt = min(right, curr + dash)
        pygame.draw.line(surf, color, (curr, y), (nxt, y), width)
        curr += dash + gap


def _draw_quarter_circle_links(
    surf: pygame.Surface,
    patterns: List[MotionPattern],
    dir_mode: str,
    lanes: Tuple[str, ...],
    lane_x_start: int,
    lane_w: int,
    frame_to_y,
    top_clip: int,
    bottom_clip: int,
    tiny_font: pygame.font.Font,
    subtle: bool = False,
) -> None:
    for m in patterns:
        col = MOTION_COLORS[m.kind]
        if subtle:
            col = tuple(int(c * 0.80) for c in col)

        y_b0 = frame_to_y(m.b0_start)
        y_b2 = frame_to_y(m.b2_start)
        y_d_start = frame_to_y(m.d_note_start)
        y_h_start = frame_to_y(m.h_note_start)
        y_d_end = frame_to_y(m.d_note_end)

        if max(y_d_start, y_b0) < top_clip - 50 or min(y_h_start, y_b2, y_d_end) > bottom_clip + 50:
            continue

        if dir_mode == "SPLIT":
            idx_d = lanes.index("D")
            idx_h = lanes.index(m.horiz_lane)
            cx_d = lane_x_start + idx_d * lane_w + lane_w * 0.5
            cx_h = lane_x_start + idx_h * lane_w + lane_w * 0.5

            d_anchor_f = max(m.d_note_start, m.b1_start - 10)
            y_anchor = frame_to_y(d_anchor_f)

            span_x = min(cx_d, cx_h) - lane_w * 0.44
            span_w = abs(cx_h - cx_d) + lane_w * 0.88
            top_y = min(y_h_start, y_b2) - 18
            bot_y = max(y_anchor, y_h_start) + 18
            if bot_y > top_y:
                band = pygame.Surface((max(4, int(span_w)), max(4, int(bot_y - top_y))), pygame.SRCALPHA)
                band.fill((*col, 18 if subtle else 28))
                surf.blit(band, (int(span_x), int(top_y)))

            p0 = (cx_d, y_anchor)
            p1 = (cx_h, y_h_start)
            pc = (cx_h, y_anchor)
            _draw_curved_link(surf, p0, pc, p1, col, width=2 if subtle else 3, arrow_size=7.0 if subtle else 9.0)

            if m.d_note_end > m.h_note_start:
                _draw_dashed_hline(surf, cx_d, cx_h, y_b2, col, dash=5, gap=4, width=2)
                pygame.draw.circle(surf, (14, 17, 24), (int(cx_d), int(y_b2)), 6)
                pygame.draw.circle(surf, col, (int(cx_d), int(y_b2)), 6, 2)

            badge_x = (cx_d + cx_h) * 0.5
            badge_y = y_anchor + (16 if not subtle else 14)
            _draw_motion_badge(surf, badge_x, badge_y, f"{m.notation} {m.kind}", col, tiny_font)
        else:
            cx_0 = lane_x_start + lane_w * 0.5
            side = 1.0 if m.kind == "QCF" else -1.0
            bow_x = cx_0 + side * min(38.0, lane_w * 0.37)

            top_y = y_b2 - 18
            bot_y = y_b0 + 18
            if bot_y > top_y:
                band = pygame.Surface((max(4, lane_w - 6), max(4, int(bot_y - top_y))), pygame.SRCALPHA)
                band.fill((*col, 16 if subtle else 26))
                surf.blit(band, (lane_x_start + 3, int(top_y)))

            p0 = (cx_0 + side * 14.0, y_b0)
            p1 = (cx_0 + side * 14.0, y_b2)
            pc = (bow_x + side * 8.0, (y_b0 + y_b2) * 0.5)
            _draw_curved_link(surf, p0, pc, p1, col, width=2 if subtle else 3, arrow_size=7.0 if subtle else 8.0)

            badge_x = cx_0 + side * min(32.0, lane_w * 0.32)
            badge_y = (y_b0 + y_b2) * 0.5
            _draw_motion_badge(surf, badge_x, badge_y, m.kind, col, tiny_font)


def _rgb_to_surface(rgb: np.ndarray, scale: int = 1) -> pygame.Surface:
    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    if scale > 1:
        surf = pygame.transform.scale(surf, (surf.get_width() * scale, surf.get_height() * scale))
    return surf


# --- Synthesized Audio ---
def _make_tone(freq: float, ms: int, vol: float = 0.25) -> Optional[pygame.mixer.Sound]:
    init = pygame.mixer.get_init()
    if not init:
        return None
    sample_rate, _, channels = init
    n = int(sample_rate * ms / 1000.0)
    t = np.linspace(0, ms / 1000.0, n, endpoint=False)
    env = np.exp(-t * 28.0)
    wave = (np.sin(2.0 * math.pi * freq * t) * env * vol * 32767).astype(np.int16)
    if channels == 2:
        wave = np.column_stack((wave, wave))
    return pygame.sndarray.make_sound(wave)


# --- Simple UI Button ---
@dataclass
class UIButton:
    rect: pygame.Rect
    label: str
    action: str
    color: Tuple[int, int, int] = (46, 52, 68)
    active_color: Tuple[int, int, int] = (70, 125, 220)
    active: bool = False
    enabled: bool = True

    def draw(self, surf: pygame.Surface, font: pygame.font.Font, hover: bool) -> None:
        if not self.enabled:
            base = (34, 37, 46)
            tcol = (95, 102, 118)
        else:
            base = self.active_color if self.active else self.color
            if hover:
                base = tuple(min(255, c + 22) for c in base)
            tcol = TEXT_COLOR
        pygame.draw.rect(surf, base, self.rect, border_radius=6)
        pygame.draw.rect(surf, BORDER_COLOR, self.rect, 1, border_radius=6)
        txt = font.render(self.label, True, tcol)
        surf.blit(txt, txt.get_rect(center=self.rect.center))


# --- File & Clipboard Helpers ---
def _file_dialog(save: bool = False) -> Optional[str]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        if save:
            path = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("Combo Chart JSON", "*.json")],
                initialfile="combo_chart.json",
            )
        else:
            path = filedialog.askopenfilename(
                filetypes=[("Combo Chart JSON", "*.json")],
            )
        root.destroy()
        return path or None
    except Exception:
        return "combo_chart.json"


def _copy_to_clipboard(text: str) -> None:
    try:
        pygame.scrap.put_text(text)
        return
    except Exception:
        pass
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    root.clipboard_clear()
    root.clipboard_append(text)
    root.update()
    root.destroy()


def _paste_from_clipboard() -> str:
    try:
        return pygame.scrap.get_text() or ""
    except Exception:
        pass
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        text = root.clipboard_get()
        root.destroy()
        return str(text)
    except Exception:
        return ""


def _format_binding(bind: object) -> str:
    if bind is None:
        return "--"
    if isinstance(bind, int):
        return f"B{bind}"
    if isinstance(bind, dict):
        if bind.get("type") == "btn":
            return f"B{bind['index']}"
        if bind.get("type") == "axis":
            arrow = "+" if float(bind.get("sign", 1)) > 0 else "-"
            return f"Ax{bind['index']}{arrow}"
    return "?"


# --- Inline Digit-Template Teaching Modal ---
class DigitTrainerOverlay:
    def __init__(self) -> None:
        self.active = False
        self.items: List[Dict[str, Any]] = []
        self.index = 0
        self.saved_count = 0

    def open(self, recorder: ScreenRecorder, force_all: bool = False) -> str:
        items = recorder.collect_digit_crops(force_all=force_all)
        if not items:
            self.active = False
            learned = len(recorder.parser.digit_reader.template_reader.learned_digits)
            if learned >= 10:
                return "All 10 digits already learned! (Press R in Digits to reset)"
            return "No new digits found in ROI. Make sure game numbers show."
        self.items = items
        self.index = 0
        self.saved_count = 0
        self.active = True
        return f"Label {len(items)} digit glyph(s) (press 0-9)."

    def handle_event(self, event: pygame.event.Event, recorder: ScreenRecorder) -> Optional[str]:
        if not self.active or event.type != pygame.KEYDOWN:
            return None

        reader = recorder.parser.digit_reader.template_reader
        if event.key == pygame.K_ESCAPE:
            self.active = False
            recorder.parser.clear_cache()
            return recorder.parser.digit_reader.status_label

        if event.key == pygame.K_r:
            reader.clear_user_templates()
            return self.open(recorder, force_all=True)

        if event.key == pygame.K_SPACE:
            self.index += 1
            if self.index >= len(self.items):
                self.active = False
                recorder.parser.clear_cache()
                return f"Saved {self.saved_count} glyph(s). {recorder.parser.digit_reader.status_label}"
            return None

        digit_key_map = {
            pygame.K_0: "0", pygame.K_KP0: "0",
            pygame.K_1: "1", pygame.K_KP1: "1",
            pygame.K_2: "2", pygame.K_KP2: "2",
            pygame.K_3: "3", pygame.K_KP3: "3",
            pygame.K_4: "4", pygame.K_KP4: "4",
            pygame.K_5: "5", pygame.K_KP5: "5",
            pygame.K_6: "6", pygame.K_KP6: "6",
            pygame.K_7: "7", pygame.K_KP7: "7",
            pygame.K_8: "8", pygame.K_KP8: "8",
            pygame.K_9: "9", pygame.K_KP9: "9",
        }
        if event.key in digit_key_map:
            digit = digit_key_map[event.key]
            item = self.items[self.index]
            reader.add_user_template(digit, item["norm"], item["ar"])
            self.saved_count += 1
            self.index += 1
            if self.index >= len(self.items):
                self.active = False
                recorder.parser.clear_cache()
                return f"Saved {self.saved_count} glyph(s). {recorder.parser.digit_reader.status_label}"
        return None

    def draw(
        self,
        surf: pygame.Surface,
        recorder: ScreenRecorder,
        font: pygame.font.Font,
        big_font: pygame.font.Font,
        small_font: pygame.font.Font,
    ) -> None:
        if not self.active or self.index >= len(self.items):
            return

        dim = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 170))
        surf.blit(dim, (0, 0))

        box = pygame.Rect(WIN_W // 2 - 280, WIN_H // 2 - 220, 560, 440)
        pygame.draw.rect(surf, PANEL_COLOR, box, border_radius=12)
        pygame.draw.rect(surf, (95, 195, 255), box, 2, border_radius=12)

        item = self.items[self.index]
        title = big_font.render(f"TEACH DIGIT ({self.index + 1}/{len(self.items)})", True, TEXT_COLOR)
        surf.blit(title, title.get_rect(center=(box.centerx, box.y + 38)))

        ctx = item["context_rgb"]
        scale_ctx = max(2, min(5, 420 // max(1, ctx.shape[1])))
        ctx_surf = _rgb_to_surface(ctx, scale_ctx)
        ctx_rect = ctx_surf.get_rect(center=(box.centerx, box.y + 108))
        surf.blit(ctx_surf, ctx_rect)
        bx1, by1, bx2, by2 = item["box"]
        hl = pygame.Rect(
            ctx_rect.x + bx1 * scale_ctx,
            ctx_rect.y + by1 * scale_ctx,
            max(4, (bx2 - bx1) * scale_ctx),
            max(4, (by2 - by1) * scale_ctx),
        )
        pygame.draw.rect(surf, (255, 235, 65), hl, 2)

        norm_rgb = np.stack([(item["norm"] * 255).astype(np.uint8)] * 3, axis=-1)
        norm_surf = _rgb_to_surface(norm_rgb, 5)
        norm_rect = norm_surf.get_rect(center=(box.centerx, box.y + 230))
        pygame.draw.rect(surf, (0, 0, 0), norm_rect.inflate(14, 14), border_radius=6)
        pygame.draw.rect(surf, BORDER_COLOR, norm_rect.inflate(14, 14), 1, border_radius=6)
        surf.blit(norm_surf, norm_rect)

        guess_txt = font.render(f"Auto guess: '{item['guess']}'  —  Press key 0-9 to confirm/label", True, (255, 220, 90))
        surf.blit(guess_txt, guess_txt.get_rect(center=(box.centerx, box.y + 325)))

        learned = recorder.parser.digit_reader.template_reader.learned_digits
        start_x = box.centerx - 195
        for d in range(10):
            s = str(d)
            chip = pygame.Rect(start_x + d * 40, box.y + 350, 32, 30)
            col = (52, 168, 92) if s in learned else (46, 52, 66)
            pygame.draw.rect(surf, col, chip, border_radius=5)
            dtxt = font.render(s, True, TEXT_COLOR if s in learned else MUTED_TEXT)
            surf.blit(dtxt, dtxt.get_rect(center=chip.center))

        hint = small_font.render("0-9: Save digit   Space: Skip   R: Reset all   Esc: Done", True, MUTED_TEXT)
        surf.blit(hint, hint.get_rect(center=(box.centerx, box.bottom - 24)))


# --- Input Handler (Foreground + Background Gamepad & Optional Win32 Keyboard) ---
class LiveInputTracker:
    def __init__(self, config: Dict[str, object]) -> None:
        self.config = config
        pygame.joystick.init()
        self.joystick: Optional[pygame.joystick.Joystick] = None
        if pygame.joystick.get_count() > 0:
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()

        saved = config.get("pad_map") if isinstance(config.get("pad_map"), dict) else {}
        self.pad_map: Dict[str, object] = {
            "A": saved.get("A", {"type": "btn", "index": 0}),
            "B": saved.get("B", {"type": "btn", "index": 1}),
            "C": saved.get("C", {"type": "btn", "index": 2}),
            "S": saved.get("S", {"type": "btn", "index": 3}),
            "STATE": saved.get("STATE", dict(DEFAULT_STATE_BIND)),
            "RESET": saved.get("RESET", None),
            "STOP": saved.get("STOP", dict(DEFAULT_STOP_BIND)),
        }
        self.kb_map: Dict[str, int] = {
            "A": pygame.K_j,
            "B": pygame.K_k,
            "C": pygame.K_l,
            "S": pygame.K_i,
            "STATE": pygame.K_u,
        }
        self.prev_dir = 5
        self.prev_buttons: Set[str] = set()
        self.prev_lanes: Set[str] = set()
        self.curr_dir = 5
        self.curr_buttons: Set[str] = set()
        self.curr_lanes: Set[str] = set()
        self.prev_state_held = False
        self.curr_state_held = False
        self.prev_reset_held = False
        self.curr_reset_held = False
        self.prev_stop_held = False
        self.curr_stop_held = False

    @property
    def reset_just_pressed(self) -> bool:
        return self.curr_reset_held and not self.prev_reset_held

    @property
    def stop_just_pressed(self) -> bool:
        return self.curr_stop_held and not self.prev_stop_held

    def save_pad_map(self) -> None:
        self.config["pad_map"] = self.pad_map
        save_config(self.config)

    def refresh_joystick(self) -> None:
        if self.joystick is None and pygame.joystick.get_count() > 0:
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()

    def raw_axes_text(self) -> str:
        if self.joystick is None:
            return "No gamepad connected"
        try:
            vals = [f"{i}:{self.joystick.get_axis(i):+.1f}" for i in range(self.joystick.get_numaxes())]
            return " ".join(vals)[:42]
        except pygame.error:
            return "Gamepad disconnected"

    def _is_pad_bind_active(self, bind: object, nb: int, na: int) -> bool:
        if self.joystick is None or bind is None:
            return False
        if isinstance(bind, int):
            return bind < nb and bool(self.joystick.get_button(bind))
        if isinstance(bind, dict) and bind.get("type") == "btn":
            idx = int(bind["index"])
            return idx < nb and bool(self.joystick.get_button(idx))
        if isinstance(bind, dict) and bind.get("type") == "axis":
            idx = int(bind["index"])
            if idx < na:
                val = self.joystick.get_axis(idx)
                sign = float(bind.get("sign", 1.0))
                return (sign > 0 and val >= 0.50) or (sign < 0 and val <= -0.50)
        return False

    def poll(self, bg_mode: str = "PAD") -> Tuple[int, Set[str], bool, Set[str], Set[str], Set[str]]:
        self.prev_dir = self.curr_dir
        self.prev_buttons = set(self.curr_buttons)
        self.prev_lanes = set(self.curr_lanes)
        self.prev_state_held = self.curr_state_held
        self.prev_reset_held = self.curr_reset_held
        self.prev_stop_held = self.curr_stop_held
        stop_held = False

        focused = bool(pygame.key.get_focused())
        read_kb = focused or (bg_mode == "BOTH" and _WIN32 and _USER32 is not None)
        read_pad = focused or (bg_mode in ("PAD", "BOTH"))

        dx = 0
        dy = 0
        buttons: Set[str] = set()
        state_held = False
        reset_held = False

        if focused:
            keys = pygame.key.get_pressed()
            dx = (1 if (keys[pygame.K_RIGHT] or keys[pygame.K_d]) else 0) - (
                1 if (keys[pygame.K_LEFT] or keys[pygame.K_a]) else 0
            )
            dy = (1 if (keys[pygame.K_UP] or keys[pygame.K_w]) else 0) - (
                1 if (keys[pygame.K_DOWN] or keys[pygame.K_s]) else 0
            )
            buttons = {b for b in BUTTON_ORDER if keys[self.kb_map[b]]}
            state_held = bool(keys[self.kb_map["STATE"]])
        elif read_kb:
            dx = (1 if (_vk_down(_VK_MAP["RIGHT"]) or _vk_down(_VK_MAP["D_KEY"])) else 0) - (
                1 if (_vk_down(_VK_MAP["LEFT"]) or _vk_down(_VK_MAP["A_KEY"])) else 0
            )
            dy = (1 if (_vk_down(_VK_MAP["UP"]) or _vk_down(_VK_MAP["W_KEY"])) else 0) - (
                1 if (_vk_down(_VK_MAP["DOWN"]) or _vk_down(_VK_MAP["S_KEY"])) else 0
            )
            for b in BUTTON_ORDER:
                if _vk_down(_VK_MAP[b]):
                    buttons.add(b)
            state_held = _vk_down(_VK_MAP["STATE"])

        if read_pad and self.joystick is not None:
            try:
                if self.joystick.get_numhats() > 0:
                    hx, hy = self.joystick.get_hat(0)
                    if hx != 0:
                        dx = hx
                    if hy != 0:
                        dy = hy
                if dx == 0 and dy == 0 and self.joystick.get_numaxes() >= 2:
                    ax = self.joystick.get_axis(0)
                    ay = -self.joystick.get_axis(1)
                    if ax < -0.45:
                        dx = -1
                    elif ax > 0.45:
                        dx = 1
                    if ay < -0.45:
                        dy = -1
                    elif ay > 0.45:
                        dy = 1

                nb = self.joystick.get_numbuttons()
                na = self.joystick.get_numaxes()
                for b_name in BUTTON_ORDER:
                    if self._is_pad_bind_active(self.pad_map.get(b_name), nb, na):
                        buttons.add(b_name)
                if self._is_pad_bind_active(self.pad_map.get("STATE"), nb, na):
                    state_held = True
                if self._is_pad_bind_active(self.pad_map.get("RESET"), nb, na):
                    reset_held = True
                if self._is_pad_bind_active(self.pad_map.get("STOP"), nb, na):
                    stop_held = True
            except pygame.error:
                self.joystick = None

        self.curr_dir = 5 + max(-1, min(1, dx)) + max(-1, min(1, dy)) * 3
        self.curr_buttons = buttons
        self.curr_lanes = set(NUMPAD_TO_DIR_LANES.get(self.curr_dir, ())) | buttons
        self.curr_state_held = state_held
        self.curr_reset_held = reset_held
        self.curr_stop_held = stop_held

        dir_triggered = self.curr_dir != 5 and self.curr_dir != self.prev_dir
        return (
            self.curr_dir,
            self.curr_buttons,
            dir_triggered,
            self.curr_buttons - self.prev_buttons,
            self.curr_lanes,
            self.curr_lanes - self.prev_lanes,
        )


# --- Playable Item Projection ---
@dataclass
class PlayItem:
    start_frame: int
    duration: int
    lane: str
    direction: int = 5
    anchor: bool = False

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.duration


def build_play_items(chart: ComboChart, dir_mode: str) -> List[PlayItem]:
    items: List[PlayItem] = []
    if dir_mode == "DIR":
        for blk in chart.build_dir_blocks():
            items.append(PlayItem(blk["start_frame"], blk["duration"], "DIR", blk["direction"], False))
        for n in chart.notes:
            if n.lane in BUTTON_ORDER:
                items.append(PlayItem(n.start_frame, n.duration, n.lane, 5, bool(getattr(n, "anchor", False))))
        order = {ln: i for i, ln in enumerate(DIR_MODE_LANES)}
    else:
        for n in chart.notes:
            d = DIR_LANE_TO_NUMPAD.get(n.lane, 5)
            anc = bool(getattr(n, "anchor", False)) and (n.lane in BUTTON_ORDER)
            items.append(PlayItem(n.start_frame, n.duration, n.lane, d, anc))
        order = LANE_INDEX

    items.sort(key=lambda it: (it.start_frame, order.get(it.lane, 99), it.duration))
    return items


# --- Chart Editor View (Multi-Select, Top/Bottom Stretch, Button Gaps, Anchors, Undo/Redo) ---
class ChartEditor:
    def __init__(self) -> None:
        self.scroll_frame = 0.0
        self.px_per_frame = 8.0
        self.dir_mode = "SPLIT"
        self.ripple_mode = False
        self._cursor_kind = "arrow"

        # Selection state
        self.selected_notes: List[ComboNote] = []
        self.selected_dir_blocks: List[Tuple[int, int, int]] = []  # (start, end, direction)
        self.selected_gap: Optional[Tuple[int, int]] = None        # (gap_start, gap_end)

        # Inspector gap input state ("gap" | "below" | "above" | None)
        self._active_gap_field: Optional[str] = None
        self.gap_pill_text = ""
        self.gap_below_text = ""
        self.gap_above_text = ""
        self.gap_pill_rect = pygame.Rect(988, 304, 68, 26)
        self.gap_below_rect = pygame.Rect(988, 324, 64, 26)
        self.gap_above_rect = pygame.Rect(988, 396, 64, 26)

        # Drag state (built non-destructively from snapshot at drag start)
        self.drag_kind: Optional[str] = None  # "move" | "resize_top" | "resize_bottom" | "gap"
        self.drag_anchor_y = 0
        self.drag_moved = False
        self.drag_clicked_note: Optional[ComboNote] = None
        self.drag_clicked_dir: Optional[Tuple[int, int, int]] = None
        self.drag_collapse_on_up = False
        self.drag_snapshot: Optional[ChartSnapshot] = None
        self.drag_orig_notes: List[ComboNote] = []
        self.drag_sel_note_indices: Set[int] = set()
        self.drag_sel_dir_blocks: List[Tuple[int, int, int]] = []
        self.drag_orig_min_start = 0
        self.drag_orig_max_end = 0
        self.drag_orig_min_dur = 1
        self.drag_orig_gap: Optional[Tuple[int, int]] = None
        self.last_click_time = 0

        # Cached button-gap pill rects from last draw
        self._gap_pills: List[Tuple[Tuple[int, int], pygame.Rect]] = []

        self.timeline_rect = pygame.Rect(30, TOP_BAR_H + 54, 820, WIN_H - TOP_BAR_H - 76)
        self.lane_x_start = self.timeline_rect.x + 72
        self.insp_rect = pygame.Rect(875, TOP_BAR_H + 16, WIN_W - 905, WIN_H - TOP_BAR_H - 38)

        # Static Inspector buttons
        self.btn_undo = UIButton(pygame.Rect(1082, 88, 72, 26), "Undo", "undo", color=(48, 54, 70))
        self.btn_redo = UIButton(pygame.Rect(1160, 88, 72, 26), "Redo", "redo", color=(48, 54, 70))
        self.btn_ripple = UIButton(
            pygame.Rect(891, 208, 122, 26), "Ripple: OFF", "toggle_ripple",
            color=(48, 54, 70), active_color=(176, 108, 34),
        )
        self.btn_sel_after = UIButton(pygame.Rect(1019, 208, 102, 26), "Sel After", "sel_after", color=(48, 54, 70))
        self.btn_merge = UIButton(pygame.Rect(1127, 208, 105, 26), "Merge (M)", "merge", color=(48, 54, 70))
        self.btn_anchor = UIButton(
            pygame.Rect(self.insp_rect.right - 134, 248, 118, 26),
            "Anchor (T)",
            "toggle_anchor",
            color=(48, 60, 72),
            active_color=(36, 138, 134),
        )

        self.gap_pill_buttons: List[UIButton] = []
        self.gap_below_buttons: List[UIButton] = []
        self.gap_above_buttons: List[UIButton] = []

    @property
    def gap_input_focused(self) -> bool:
        return self._active_gap_field is not None

    @gap_input_focused.setter
    def gap_input_focused(self, val: bool) -> None:
        if not val:
            self._active_gap_field = None

    def _set_cursor(self, kind: str) -> None:
        if kind == self._cursor_kind:
            return
        self._cursor_kind = kind
        try:
            pygame.mouse.set_cursor(
                pygame.SYSTEM_CURSOR_SIZENS if kind == "sizens" else pygame.SYSTEM_CURSOR_ARROW
            )
        except Exception:
            pass

    def clear_selection(self) -> None:
        self.selected_notes = []
        self.selected_dir_blocks = []
        self.selected_gap = None
        self._active_gap_field = None
        self.gap_pill_text = ""
        self.gap_below_text = ""
        self.gap_above_text = ""
        self._cancel_drag(None)

    def _cancel_drag(self, chart: Optional[ComboChart]) -> None:
        if self.drag_kind is not None and self.drag_snapshot is not None and chart is not None:
            _restore_chart(chart, self.drag_snapshot)
            self._reselect_after_cancel(chart)
        self.drag_kind = None
        self.drag_moved = False
        self.drag_clicked_note = None
        self.drag_clicked_dir = None
        self.drag_collapse_on_up = False
        self.drag_snapshot = None
        self.drag_orig_notes = []
        self.drag_sel_note_indices = set()
        self.drag_sel_dir_blocks = []
        self.drag_orig_gap = None

    def _reselect_after_cancel(self, chart: ComboChart) -> None:
        self.selected_notes = [
            chart.notes[i] for i in sorted(self.drag_sel_note_indices) if 0 <= i < len(chart.notes)
        ]
        self.selected_dir_blocks = list(self.drag_sel_dir_blocks)
        if self.drag_orig_gap is not None:
            self.selected_gap = self.drag_orig_gap

    def _sanitize_selection(self, chart: ComboChart) -> None:
        live_ids = {id(n) for n in chart.notes}
        self.selected_notes = [n for n in self.selected_notes if id(n) in live_ids]
        if self.dir_mode == "DIR":
            self.selected_notes = [n for n in self.selected_notes if n.lane in BUTTON_ORDER]
            valid_dirs = {
                (b["start_frame"], b["end_frame"], b["direction"])
                for b in chart.build_dir_blocks()
            }
            self.selected_dir_blocks = [b for b in self.selected_dir_blocks if b in valid_dirs]
        else:
            self.selected_dir_blocks = []

    def _has_bar_selection(self) -> bool:
        return bool(self.selected_notes or self.selected_dir_blocks)

    def _selection_has_button(self) -> bool:
        return any(n.lane in BUTTON_ORDER for n in self.selected_notes)

    def _total_selected(self) -> int:
        return len(self.selected_notes) + len(self.selected_dir_blocks)

    def _selection_bounds(self) -> Tuple[int, int]:
        starts = [n.start_frame for n in self.selected_notes] + [b[0] for b in self.selected_dir_blocks]
        ends = [n.end_frame for n in self.selected_notes] + [b[1] for b in self.selected_dir_blocks]
        return (min(starts), max(ends)) if starts else (0, 0)

    def _toggle_selected_anchor(self, chart: ComboChart, undo: UndoManager) -> str:
        btn_notes = [n for n in self.selected_notes if n.lane in BUTTON_ORDER]
        if not btn_notes:
            return "Select a button bar (A/B/C/S) to mark as an anchor."
        undo.push(chart)
        new_state = not all(bool(getattr(n, "anchor", False)) for n in btn_notes)
        for n in btn_notes:
            n.anchor = new_state
        tag = "marked as ANCHOR" if new_state else "unmarked as anchor"
        return f"{len(btn_notes)} button(s) {tag}."

    def _unselected_notes(self, chart: ComboChart) -> List[ComboNote]:
        sel_ids = {id(n) for n in self.selected_notes}
        remaining = [n for n in chart.notes if id(n) not in sel_ids]
        if self.selected_dir_blocks:
            remaining = _subtract_dir_spans(remaining, [(s, e) for s, e, _ in self.selected_dir_blocks])
        return remaining

    def _compute_gap_before(self, chart: ComboChart) -> Tuple[int, int]:
        """Return (prev_end, gap_before). Counts buttons only when a button is selected."""
        if not self._has_bar_selection():
            return 0, 0
        sel_start, _ = self._selection_bounds()
        pool = self._unselected_notes(chart)
        if self._selection_has_button():
            pool = [n for n in pool if n.lane in BUTTON_ORDER]
        prev_ends = [n.end_frame for n in pool if n.end_frame <= sel_start]
        prev_end = max(prev_ends) if prev_ends else 0
        return prev_end, sel_start - prev_end

    def _compute_gap_after(self, chart: ComboChart) -> Optional[Tuple[int, int]]:
        """Return (next_start, gap_after) or None if nothing follows. Counts buttons only when a button is selected."""
        if not self._has_bar_selection():
            return None
        _, sel_end = self._selection_bounds()
        pool = self._unselected_notes(chart)
        if self._selection_has_button():
            pool = [n for n in pool if n.lane in BUTTON_ORDER]
        next_starts = [n.start_frame for n in pool if n.start_frame >= sel_end]
        if not next_starts:
            return None
        next_start = min(next_starts)
        return next_start, next_start - sel_end

    def _sync_gap_texts(self, chart: ComboChart) -> None:
        if self.selected_gap is not None:
            if self._active_gap_field != "gap":
                self.gap_pill_text = str(max(0, self.selected_gap[1] - self.selected_gap[0]))
        elif self._has_bar_selection():
            if self._active_gap_field != "below":
                _, gap_b = self._compute_gap_before(chart)
                self.gap_below_text = str(max(0, gap_b))
            if self._active_gap_field != "above":
                after = self._compute_gap_after(chart)
                self.gap_above_text = str(max(0, after[1])) if after is not None else "--"

    def _lane_layout(self) -> Tuple[Tuple[str, ...], int]:
        lanes = _lanes_for_mode(self.dir_mode)
        lane_w = (self.timeline_rect.width - 72) // len(lanes)
        return lanes, lane_w

    def _button_area_x(self, lanes: Tuple[str, ...], lane_w: int) -> Tuple[int, int]:
        split_idx = 1 if self.dir_mode == "DIR" else 4
        return self.lane_x_start + split_idx * lane_w, (len(lanes) - split_idx) * lane_w

    def frame_to_y(self, frame: float) -> float:
        base_y = self.timeline_rect.bottom - 40
        return base_y - (frame - self.scroll_frame) * self.px_per_frame

    def y_to_frame(self, y: float) -> int:
        base_y = self.timeline_rect.bottom - 40
        return max(0, int(round((base_y - y) / self.px_per_frame + self.scroll_frame)))

    def _bar_rect(self, lane_idx: int, lane_w: int, start_f: int, dur: int) -> pygame.Rect:
        y_bot = self.frame_to_y(start_f)
        gap = 1 if self.px_per_frame >= 6 else 0
        h = max(6, int(round(dur * self.px_per_frame)) - gap)
        x = self.lane_x_start + lane_idx * lane_w + 5
        return pygame.Rect(x, int(y_bot - h), lane_w - 10, h)

    @staticmethod
    def _hit_drag_kind(rect: pygame.Rect, my: int) -> str:
        if rect.h < 10:
            return "move"
        edge = min(7, max(3, rect.h // 4))
        if my - rect.top <= edge:
            return "resize_top"
        if rect.bottom - my <= edge:
            return "resize_bottom"
        return "move"

    def _rebuild_gap_controls(self, chart: ComboChart) -> None:
        if self.selected_gap is not None:
            by = 338
            self.gap_pill_buttons = [
                UIButton(pygame.Rect(891, by, 54, 26), "-5f", "pill_m5"),
                UIButton(pygame.Rect(951, by, 54, 26), "-1f", "pill_m1"),
                UIButton(pygame.Rect(1011, by, 54, 26), "+1f", "pill_p1"),
                UIButton(pygame.Rect(1071, by, 54, 26), "+5f", "pill_p5"),
                UIButton(pygame.Rect(1131, by, 101, 26), "Close 0f", "pill_zero", color=(78, 58, 66)),
            ]
            self.gap_below_buttons = []
            self.gap_above_buttons = []
            return

        if self._has_bar_selection():
            has_after = self._compute_gap_after(chart) is not None
            by_b = 356
            self.gap_below_buttons = [
                UIButton(pygame.Rect(891, by_b, 54, 26), "-5f", "below_m5"),
                UIButton(pygame.Rect(951, by_b, 54, 26), "-1f", "below_m1"),
                UIButton(pygame.Rect(1011, by_b, 54, 26), "+1f", "below_p1"),
                UIButton(pygame.Rect(1071, by_b, 54, 26), "+5f", "below_p5"),
                UIButton(pygame.Rect(1131, by_b, 101, 26), "Snap 0f", "below_zero", color=(78, 58, 66)),
            ]
            by_a = 428
            self.gap_above_buttons = [
                UIButton(pygame.Rect(891, by_a, 54, 26), "-5f", "above_m5", enabled=has_after),
                UIButton(pygame.Rect(951, by_a, 54, 26), "-1f", "above_m1", enabled=has_after),
                UIButton(pygame.Rect(1011, by_a, 54, 26), "+1f", "above_p1", enabled=has_after),
                UIButton(pygame.Rect(1071, by_a, 54, 26), "+5f", "above_p5", enabled=has_after),
                UIButton(pygame.Rect(1131, by_a, 101, 26), "Close 0f", "above_zero", color=(78, 58, 66), enabled=has_after),
            ]
            self.gap_pill_buttons = []
            return

        self.gap_pill_buttons = []
        self.gap_below_buttons = []
        self.gap_above_buttons = []

    def _compute_transform(
        self,
        orig_notes: List[ComboNote],
        sel_note_indices: Set[int],
        sel_dir_blocks: List[Tuple[int, int, int]],
        orig_min_start: int,
        orig_max_end: int,
        orig_min_dur: int,
        kind: str,
        delta_f: int,
        ripple: bool,
    ) -> Tuple[List[ComboNote], List[ComboNote], List[Tuple[int, int, int]], List[Tuple[str, int, int]]]:
        """Purely computes transformed notes from drag_orig_notes (move, resize_top, resize_bottom)."""
        base_notes = _subtract_dir_spans(
            [
                ComboNote(n.start_frame, n.duration, n.lane, bool(getattr(n, "anchor", False)))
                for i, n in enumerate(orig_notes)
                if i not in sel_note_indices
            ],
            [(s, e) for s, e, _ in sel_dir_blocks],
        )

        if kind == "move":
            d = max(-orig_min_start, delta_f)
            if ripple:
                _apply_ripple_at(base_notes, orig_min_start, d)
            moving_notes = [
                ComboNote(
                    max(0, orig_notes[i].start_frame + d),
                    orig_notes[i].duration,
                    orig_notes[i].lane,
                    bool(getattr(orig_notes[i], "anchor", False)),
                )
                for i in sorted(sel_note_indices)
            ]
            new_dirs = [(max(0, s + d), max(1, e + d), dr) for s, e, dr in sel_dir_blocks]

        elif kind == "resize_bottom":
            # Pull start_frame down (delta_f < 0 stretches downward) while pinning end_frame
            d = max(-orig_min_start, min(orig_min_dur - 1, delta_f))
            moving_notes = [
                ComboNote(
                    orig_notes[i].start_frame + d,
                    orig_notes[i].duration - d,
                    orig_notes[i].lane,
                    bool(getattr(orig_notes[i], "anchor", False)),
                )
                for i in sorted(sel_note_indices)
            ]
            new_dirs = [(s + d, e, dr) for s, e, dr in sel_dir_blocks]

        else:  # kind == "resize_top"
            d = max(-(orig_min_dur - 1), delta_f)
            if ripple:
                _apply_ripple_at(base_notes, orig_max_end, d)
            moving_notes = [
                ComboNote(
                    orig_notes[i].start_frame,
                    max(1, orig_notes[i].duration + d),
                    orig_notes[i].lane,
                    bool(getattr(orig_notes[i], "anchor", False)),
                )
                for i in sorted(sel_note_indices)
            ]
            new_dirs = [(s, max(s + 1, e + d), dr) for s, e, dr in sel_dir_blocks]

        target_spans = [(n.lane, n.start_frame, n.end_frame) for n in moving_notes]
        if new_dirs:
            base_notes = _subtract_dir_spans(base_notes, [(s, e) for s, e, _ in new_dirs])
            for s, e, dr in new_dirs:
                for ln in NUMPAD_TO_DIR_LANES.get(dr, ()):
                    base_notes.append(ComboNote(s, e - s, ln))

        return base_notes + moving_notes, moving_notes, new_dirs, target_spans

    def _reselect_after_merge(
        self,
        chart: ComboChart,
        target_note_spans: List[Tuple[str, int, int]],
        target_dir_blocks: List[Tuple[int, int, int]],
    ) -> None:
        new_sel: List[ComboNote] = []
        seen_ids: Set[int] = set()
        for n in chart.notes:
            for ln, ts, te in target_note_spans:
                if n.lane == ln and n.start_frame < te and n.end_frame > ts:
                    if id(n) not in seen_ids:
                        new_sel.append(n)
                        seen_ids.add(id(n))
                    break
        self.selected_notes = new_sel

        if self.dir_mode == "DIR" and target_dir_blocks:
            proj = chart.build_dir_blocks()
            matched_dirs: List[Tuple[int, int, int]] = []
            for ts, te, td in target_dir_blocks:
                for blk in proj:
                    bs, be, bd = blk["start_frame"], blk["end_frame"], blk["direction"]
                    if bd == td and bs < te and be > ts:
                        tup = (bs, be, bd)
                        if tup not in matched_dirs:
                            matched_dirs.append(tup)
            self.selected_dir_blocks = matched_dirs
        else:
            self.selected_dir_blocks = []

    def _snapshot_selection_for_op(self, chart: ComboChart) -> Tuple[List[ComboNote], Set[int], List[Tuple[int, int, int]], int, int, int]:
        orig = _clone_notes(chart.notes)
        sel_ids = {id(n) for n in self.selected_notes}
        sel_indices = {i for i, n in enumerate(chart.notes) if id(n) in sel_ids}
        sel_dirs = list(self.selected_dir_blocks)
        starts = [orig[i].start_frame for i in sel_indices] + [s for s, _, _ in sel_dirs]
        ends = [orig[i].end_frame for i in sel_indices] + [e for _, e, _ in sel_dirs]
        durs = [orig[i].duration for i in sel_indices] + [e - s for s, e, _ in sel_dirs]
        return orig, sel_indices, sel_dirs, (min(starts) if starts else 0), (max(ends) if ends else 0), (min(durs) if durs else 1)

    def _apply_selection_transform_immediate(
        self, chart: ComboChart, undo: UndoManager, kind: str, delta_f: int, ripple: bool
    ) -> None:
        if not self._has_bar_selection() or delta_f == 0:
            return
        pre_snap = _snapshot_chart(chart)
        orig, sel_idx, sel_dirs, min_s, max_e, min_d = self._snapshot_selection_for_op(chart)
        all_n, _, new_dirs, t_spans = self._compute_transform(
            orig, sel_idx, sel_dirs, min_s, max_e, min_d, kind, delta_f, ripple
        )
        chart.notes = all_n
        chart.merge_contiguous()
        if _snapshot_chart(chart) != pre_snap:
            undo.push_snapshot(pre_snap)
        self._reselect_after_merge(chart, t_spans, new_dirs)

    def _apply_gap_pill_value(self, chart: ComboChart, undo: UndoManager, new_gap: int) -> str:
        if self.selected_gap is None:
            return "Select a button gap first."
        new_gap = max(0, min(999, int(new_gap)))
        gs, ge = self.selected_gap
        old_gap = max(0, ge - gs)
        delta_f = new_gap - old_gap
        if delta_f == 0:
            return f"Button gap unchanged ({new_gap}f)."
        undo.push(chart)
        _apply_button_gap_delta(chart.notes, gs, ge, delta_f)
        chart.merge_contiguous()
        self.selected_gap = (gs, gs + new_gap)
        self.gap_pill_text = str(new_gap)
        return f"Button gap set to {new_gap}f ({'+' if delta_f > 0 else ''}{delta_f}f)."

    def _apply_gap_below(self, chart: ComboChart, undo: UndoManager, new_gap: int) -> str:
        if not self._has_bar_selection():
            return "Select a bar first."
        new_gap = max(0, min(999, int(new_gap)))
        _, old_gap = self._compute_gap_before(chart)
        delta_f = new_gap - old_gap
        if delta_f == 0:
            return f"Gap below unchanged ({new_gap}f)."
        self._apply_selection_transform_immediate(chart, undo, "move", delta_f, ripple=True)
        self.gap_below_text = str(new_gap)
        return f"Gap below set to {new_gap}f ({'+' if delta_f > 0 else ''}{delta_f}f ripple)."

    def _apply_gap_above(self, chart: ComboChart, undo: UndoManager, new_gap: int) -> str:
        if not self._has_bar_selection():
            return "Select a bar first."
        after = self._compute_gap_after(chart)
        if after is None:
            return "No next button/bar above to adjust."
        new_gap = max(0, min(999, int(new_gap)))
        _, old_gap = after
        delta_f = new_gap - old_gap
        if delta_f == 0:
            return f"Gap above unchanged ({new_gap}f)."

        pre_snap = _snapshot_chart(chart)
        _, sel_end = self._selection_bounds()
        target_spans = [(n.lane, n.start_frame, n.end_frame) for n in self.selected_notes]
        target_dirs = list(self.selected_dir_blocks)

        # Keep selected bars pinned; push everything strictly after sel_end & stretch holds spanning sel_end
        sel_ids = {id(n) for n in self.selected_notes}
        for n in chart.notes:
            if id(n) in sel_ids:
                continue
            if n.start_frame >= sel_end:
                n.start_frame = max(sel_end, n.start_frame + delta_f)
            elif n.end_frame > sel_end:
                n.duration = max(1, n.duration + delta_f)

        chart.merge_contiguous()
        if _snapshot_chart(chart) != pre_snap:
            undo.push_snapshot(pre_snap)
        self._reselect_after_merge(chart, target_spans, target_dirs)
        self.gap_above_text = str(new_gap)
        return f"Gap above set to {new_gap}f ({'+' if delta_f > 0 else ''}{delta_f}f pushed)."

    def commit_gap_input(self, chart: ComboChart, undo: UndoManager) -> Optional[str]:
        field = self._active_gap_field
        if field is None:
            return None
        self._active_gap_field = None
        raw = (
            self.gap_pill_text if field == "gap"
            else (self.gap_below_text if field == "below" else self.gap_above_text)
        ).strip()
        if not raw:
            self._sync_gap_texts(chart)
            return None
        try:
            val = int(raw)
        except ValueError:
            self._sync_gap_texts(chart)
            return "Invalid gap value."
        if field == "gap":
            return self._apply_gap_pill_value(chart, undo, val)
        if field == "below":
            return self._apply_gap_below(chart, undo, val)
        return self._apply_gap_above(chart, undo, val)

    def _begin_bar_drag(self, chart: ComboChart, kind: str, my: int) -> None:
        orig, sel_idx, sel_dirs, min_s, max_e, min_d = self._snapshot_selection_for_op(chart)
        self.drag_kind = kind
        self.drag_anchor_y = my
        self.drag_moved = False
        self.drag_snapshot = _snapshot_chart(chart)
        self.drag_orig_notes = orig
        self.drag_sel_note_indices = sel_idx
        self.drag_sel_dir_blocks = sel_dirs
        self.drag_orig_min_start = min_s
        self.drag_orig_max_end = max_e
        self.drag_orig_min_dur = min_d
        self.drag_orig_gap = None

    def _select_all_visible(self, chart: ComboChart) -> str:
        self.selected_gap = None
        self._active_gap_field = None
        if self.dir_mode == "DIR":
            self.selected_dir_blocks = [
                (b["start_frame"], b["end_frame"], b["direction"]) for b in chart.build_dir_blocks()
            ]
            self.selected_notes = [n for n in chart.notes if n.lane in BUTTON_ORDER]
        else:
            self.selected_dir_blocks = []
            self.selected_notes = list(chart.notes)
        return f"Selected {self._total_selected()} bar(s)."

    def _select_after(self, chart: ComboChart) -> str:
        if self.selected_gap is not None:
            anchor = self.selected_gap[1]
            self.selected_gap = None
        elif self._has_bar_selection():
            anchor, _ = self._selection_bounds()
        else:
            return "Select a bar or gap first."

        self._active_gap_field = None
        if self.dir_mode == "DIR":
            self.selected_dir_blocks = [
                (b["start_frame"], b["end_frame"], b["direction"])
                for b in chart.build_dir_blocks()
                if b["start_frame"] >= anchor
            ]
            self.selected_notes = [
                n for n in chart.notes if n.lane in BUTTON_ORDER and n.start_frame >= anchor
            ]
        else:
            self.selected_dir_blocks = []
            self.selected_notes = [n for n in chart.notes if n.start_frame >= anchor]
        return f"Selected {self._total_selected()} bar(s) from {anchor}f onward."

    def handle_event(
        self, event: pygame.event.Event, chart: ComboChart, undo: UndoManager
    ) -> Optional[str]:
        if self.drag_kind is None:
            self._sanitize_selection(chart)

        lanes, lane_w = self._lane_layout()
        mods = pygame.key.get_mods()
        ctrl = bool(mods & pygame.KMOD_CTRL)
        shift = bool(mods & pygame.KMOD_SHIFT)
        ripple_now = self.ripple_mode or shift

        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE and self.drag_kind is not None:
            self._cancel_drag(chart)
            return "Drag cancelled."

        # Typing inside active Inspector gap field
        if self._active_gap_field is not None and event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return self.commit_gap_input(chart, undo)
            if event.key == pygame.K_ESCAPE:
                self._active_gap_field = None
                self._sync_gap_texts(chart)
                return "Gap edit cancelled."
            cur = (
                self.gap_pill_text if self._active_gap_field == "gap"
                else (self.gap_below_text if self._active_gap_field == "below" else self.gap_above_text)
            )
            if event.key == pygame.K_BACKSPACE:
                cur = cur[:-1]
            elif event.key == pygame.K_DELETE:
                cur = ""
            elif event.unicode.isdigit() and len(cur) < 3:
                cur += event.unicode
            if self._active_gap_field == "gap":
                self.gap_pill_text = cur
            elif self._active_gap_field == "below":
                self.gap_below_text = cur
            else:
                self.gap_above_text = cur
            return None

        if event.type == pygame.MOUSEWHEEL:
            mpos = pygame.mouse.get_pos()
            if self.timeline_rect.collidepoint(mpos):
                if ctrl:
                    self.px_per_frame = max(1.5, min(28.0, self.px_per_frame + event.y * 1.25))
                else:
                    scroll_step = max(4.0, 72.0 / max(1.5, self.px_per_frame))
                    self.scroll_frame = max(0.0, self.scroll_frame + event.y * scroll_step)
                return None

            step = 5 if shift else 1
            if self.selected_gap is not None and self.gap_pill_rect.collidepoint(mpos):
                return self._apply_gap_pill_value(chart, undo, (self.selected_gap[1] - self.selected_gap[0]) + event.y * step)
            if self._has_bar_selection():
                if self.gap_below_rect.collidepoint(mpos):
                    return self._apply_gap_below(chart, undo, self._compute_gap_before(chart)[1] + event.y * step)
                if self.gap_above_rect.collidepoint(mpos):
                    after = self._compute_gap_after(chart)
                    if after is not None:
                        return self._apply_gap_above(chart, undo, after[1] + event.y * step)
            return None

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mx, my = event.pos

            # --- Inspector panel clicks ---
            if self.insp_rect.collidepoint(mx, my):
                self._rebuild_gap_controls(chart)
                if self.selected_gap is not None and self.gap_pill_rect.collidepoint(mx, my):
                    self._active_gap_field = "gap"
                    return "Type button gap frames (0-999), then Enter."
                if self._has_bar_selection():
                    if self.gap_below_rect.collidepoint(mx, my):
                        self._active_gap_field = "below"
                        return "Type gap below frames (0-999), then Enter."
                    if self.gap_above_rect.collidepoint(mx, my) and self._compute_gap_after(chart) is not None:
                        self._active_gap_field = "above"
                        return "Type gap above frames (0-999), then Enter."

                commit_msg = self.commit_gap_input(chart, undo) if self._active_gap_field is not None else None

                if self.btn_undo.rect.collidepoint(mx, my):
                    msg = undo.undo(chart)
                    self.clear_selection()
                    return msg
                if self.btn_redo.rect.collidepoint(mx, my):
                    msg = undo.redo(chart)
                    self.clear_selection()
                    return msg
                if self.btn_ripple.rect.collidepoint(mx, my):
                    self.ripple_mode = not self.ripple_mode
                    self.btn_ripple.active = self.ripple_mode
                    self.btn_ripple.label = f"Ripple: {'ON' if self.ripple_mode else 'OFF'}"
                    return f"Ripple mode {'ON (edits push rest)' if self.ripple_mode else 'OFF'}."
                if self.btn_sel_after.rect.collidepoint(mx, my):
                    return self._select_after(chart)
                if self.btn_merge.rect.collidepoint(mx, my):
                    pre = _snapshot_chart(chart)
                    chart.merge_contiguous()
                    if _snapshot_chart(chart) != pre:
                        undo.push_snapshot(pre)
                        self.clear_selection()
                        return "Merged touching same-lane bars."
                    return "No touching same-lane bars to merge."
                if self._selection_has_button() and self.btn_anchor.rect.collidepoint(mx, my):
                    return self._toggle_selected_anchor(chart, undo)

                for gb in self.gap_pill_buttons:
                    if gb.rect.collidepoint(mx, my) and self.selected_gap is not None:
                        cur_g = self.selected_gap[1] - self.selected_gap[0]
                        delta_map = {"pill_m5": -5, "pill_m1": -1, "pill_p1": 1, "pill_p5": 5}
                        if gb.action in delta_map:
                            return self._apply_gap_pill_value(chart, undo, cur_g + delta_map[gb.action])
                        if gb.action == "pill_zero":
                            return self._apply_gap_pill_value(chart, undo, 0)

                for gb in self.gap_below_buttons:
                    if gb.rect.collidepoint(mx, my):
                        cur_g = self._compute_gap_before(chart)[1]
                        delta_map = {"below_m5": -5, "below_m1": -1, "below_p1": 1, "below_p5": 5}
                        if gb.action in delta_map:
                            return self._apply_gap_below(chart, undo, cur_g + delta_map[gb.action])
                        if gb.action == "below_zero":
                            return self._apply_gap_below(chart, undo, 0)

                for gb in self.gap_above_buttons:
                    if gb.rect.collidepoint(mx, my) and gb.enabled:
                        after = self._compute_gap_after(chart)
                        if after is not None:
                            cur_g = after[1]
                            delta_map = {"above_m5": -5, "above_m1": -1, "above_p1": 1, "above_p5": 5}
                            if gb.action in delta_map:
                                return self._apply_gap_above(chart, undo, cur_g + delta_map[gb.action])
                            if gb.action == "above_zero":
                                return self._apply_gap_above(chart, undo, 0)

                return commit_msg

            if self._active_gap_field is not None:
                self.commit_gap_input(chart, undo)

            if not self.timeline_rect.collidepoint(mx, my):
                return None

            now = pygame.time.get_ticks()
            lane_idx = (mx - self.lane_x_start) // lane_w
            if not (0 <= lane_idx < len(lanes)):
                if not ctrl:
                    self.clear_selection()
                return None
            lane_name = lanes[lane_idx]

            # 1) Hit on DIR projected block (Stick mode)
            if self.dir_mode == "DIR" and lane_name == "DIR":
                hit_blk = None
                for blk in reversed(chart.build_dir_blocks()):
                    r = self._bar_rect(0, lane_w, blk["start_frame"], blk["duration"])
                    if r.collidepoint(mx, my):
                        hit_blk = (blk, r)
                        break

                if hit_blk is not None:
                    blk, r = hit_blk
                    tup = (blk["start_frame"], blk["end_frame"], blk["direction"])
                    self.selected_gap = None
                    if ctrl:
                        if tup in self.selected_dir_blocks:
                            self.selected_dir_blocks.remove(tup)
                        else:
                            self.selected_dir_blocks.append(tup)
                        self.last_click_time = now
                        return f"Selected {self._total_selected()} bar(s)."

                    self.drag_collapse_on_up = False
                    if tup not in self.selected_dir_blocks:
                        self.selected_notes = []
                        self.selected_dir_blocks = [tup]
                    elif self._total_selected() > 1:
                        self.drag_collapse_on_up = True
                        self.drag_clicked_note = None
                        self.drag_clicked_dir = tup

                    self._begin_bar_drag(chart, self._hit_drag_kind(r, my), my)
                    self.last_click_time = now
                    return None

            # 2) Hit on regular ComboNote bar
            hit_note = None
            for n in reversed(chart.notes):
                if n.lane != lane_name:
                    continue
                if self.dir_mode == "DIR" and n.lane in DIR_LANES:
                    continue
                r = self._bar_rect(lane_idx, lane_w, n.start_frame, n.duration)
                if r.collidepoint(mx, my):
                    hit_note = (n, r)
                    break

            if hit_note is not None:
                n, r = hit_note
                self.selected_gap = None
                if ctrl:
                    if any(id(x) == id(n) for x in self.selected_notes):
                        self.selected_notes = [x for x in self.selected_notes if id(x) != id(n)]
                    else:
                        self.selected_notes.append(n)
                    self.last_click_time = now
                    return f"Selected {self._total_selected()} bar(s)."

                self.drag_collapse_on_up = False
                if not any(id(x) == id(n) for x in self.selected_notes):
                    self.selected_notes = [n]
                    self.selected_dir_blocks = []
                elif self._total_selected() > 1:
                    self.drag_collapse_on_up = True
                    self.drag_clicked_note = n
                    self.drag_clicked_dir = None

                self._begin_bar_drag(chart, self._hit_drag_kind(r, my), my)
                self.last_click_time = now
                return None

            # 3) Hit on clickable button-gap pill
            for gap_span, pill_r in self._gap_pills:
                if pill_r.collidepoint(mx, my):
                    self.selected_notes = []
                    self.selected_dir_blocks = []
                    self.selected_gap = gap_span
                    self.gap_pill_text = str(max(0, gap_span[1] - gap_span[0]))
                    self.drag_kind = "gap"
                    self.drag_anchor_y = my
                    self.drag_moved = False
                    self.drag_snapshot = _snapshot_chart(chart)
                    self.drag_orig_notes = _clone_notes(chart.notes)
                    self.drag_orig_gap = gap_span
                    self.last_click_time = now
                    return None

            # 4) Empty timeline click / double-click to insert 3f bar
            if now - self.last_click_time < 320 and not ctrl:
                f = self.y_to_frame(my)
                undo.push(chart)
                self.selected_gap = None
                if self.dir_mode == "DIR" and lane_name == "DIR":
                    chart.replace_dir_span(0, 0, f, f + 3, 6)
                    self.selected_notes = []
                    self.selected_dir_blocks = [(f, f + 3, 6)]
                else:
                    chart.notes.append(ComboNote(f, 3, lane_name))
                    chart.merge_contiguous()
                    self._reselect_after_merge(chart, [(lane_name, f, f + 3)], [])
                self.last_click_time = now
                return f"Added {lane_name} (3f) at {f}f."

            if not ctrl:
                self.clear_selection()
            self.last_click_time = now
            return None

        if event.type == pygame.MOUSEMOTION and self.drag_kind is not None:
            dy = self.drag_anchor_y - event.pos[1]
            if abs(dy) >= 3:
                self.drag_moved = True
            delta_f = int(round(dy / self.px_per_frame))

            if self.drag_kind == "gap" and self.drag_orig_gap is not None:
                gs, ge = self.drag_orig_gap
                old_gap = ge - gs
                new_gap = max(0, old_gap + delta_f)
                eff_d = new_gap - old_gap
                preview = _clone_notes(self.drag_orig_notes)
                _apply_button_gap_delta(preview, gs, ge, eff_d)
                chart.notes = preview
                self.selected_gap = (gs, gs + new_gap)
                self.gap_pill_text = str(new_gap)
            elif self.drag_kind in ("move", "resize_top", "resize_bottom"):
                all_n, sel_n, new_dirs, _ = self._compute_transform(
                    self.drag_orig_notes,
                    self.drag_sel_note_indices,
                    self.drag_sel_dir_blocks,
                    self.drag_orig_min_start,
                    self.drag_orig_max_end,
                    self.drag_orig_min_dur,
                    self.drag_kind,
                    delta_f,
                    ripple_now,
                )
                chart.notes = all_n
                self.selected_notes = sel_n
                self.selected_dir_blocks = new_dirs
            return None

        if event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self.drag_kind is not None:
            kind = self.drag_kind
            snap = self.drag_snapshot
            was_moved = self.drag_moved
            collapse = self.drag_collapse_on_up
            clicked_note = self.drag_clicked_note
            clicked_dir = self.drag_clicked_dir
            dy = self.drag_anchor_y - event.pos[1]
            delta_f = int(round(dy / self.px_per_frame))

            self.drag_kind = None
            self.drag_moved = False
            self.drag_collapse_on_up = False
            self.drag_clicked_note = None
            self.drag_clicked_dir = None
            self.drag_snapshot = None

            if not was_moved and collapse and snap is not None:
                _restore_chart(chart, snap)
                if clicked_dir is not None:
                    self.selected_notes = []
                    self.selected_dir_blocks = [clicked_dir]
                elif clicked_note is not None:
                    self.selected_notes = [
                        n for n in chart.notes
                        if n.lane == clicked_note.lane
                        and n.start_frame == clicked_note.start_frame
                        and n.duration == clicked_note.duration
                    ][:1]
                    self.selected_dir_blocks = []
                return None

            if kind == "gap" and self.drag_orig_gap is not None and snap is not None:
                gs, ge = self.drag_orig_gap
                old_gap = ge - gs
                new_gap = max(0, old_gap + delta_f)
                eff_d = new_gap - old_gap
                final_notes = _clone_notes(self.drag_orig_notes)
                _apply_button_gap_delta(final_notes, gs, ge, eff_d)
                chart.notes = final_notes
                chart.merge_contiguous()
                self.selected_gap = (gs, gs + new_gap)
                self.gap_pill_text = str(new_gap)
                self.drag_orig_gap = None
                if _snapshot_chart(chart) != snap:
                    undo.push_snapshot(snap)
                    return f"Button gap set to {new_gap}f ({'+' if eff_d > 0 else ''}{eff_d}f)."
                return None

            if kind in ("move", "resize_top", "resize_bottom") and snap is not None:
                all_n, _, new_dirs, t_spans = self._compute_transform(
                    self.drag_orig_notes,
                    self.drag_sel_note_indices,
                    self.drag_sel_dir_blocks,
                    self.drag_orig_min_start,
                    self.drag_orig_max_end,
                    self.drag_orig_min_dur,
                    kind,
                    delta_f,
                    ripple_now,
                )
                chart.notes = all_n
                chart.merge_contiguous()
                self._reselect_after_merge(chart, t_spans, new_dirs)
                if _snapshot_chart(chart) != snap:
                    undo.push_snapshot(snap)
                    r_tag = " [ripple]" if (ripple_now and kind != "resize_bottom") else ""
                    if kind == "move":
                        return f"Moved {self._total_selected()} bar(s) {'+' if delta_f > 0 else ''}{delta_f}f{r_tag}."
                    if kind == "resize_bottom":
                        dur_d = -delta_f
                        return f"Stretched bottom {'+' if dur_d > 0 else ''}{dur_d}f ({self._total_selected()} bar)."
                    return f"Stretched top {'+' if delta_f > 0 else ''}{delta_f}f{r_tag}."
            return None

        if event.type == pygame.KEYDOWN:
            if ctrl:
                if event.key == pygame.K_a:
                    return self._select_all_visible(chart)
                return None

            if event.key == pygame.K_m:
                pre = _snapshot_chart(chart)
                chart.merge_contiguous()
                if _snapshot_chart(chart) != pre:
                    undo.push_snapshot(pre)
                    self.clear_selection()
                    return "Merged touching same-lane bars."
                return "No touching same-lane bars to merge."

            if self.selected_gap is not None:
                cur_g = max(0, self.selected_gap[1] - self.selected_gap[0])
                step = 5 if shift else 1
                if event.key in (pygame.K_UP, pygame.K_RIGHTBRACKET):
                    return self._apply_gap_pill_value(chart, undo, cur_g + step)
                if event.key in (pygame.K_DOWN, pygame.K_LEFTBRACKET):
                    return self._apply_gap_pill_value(chart, undo, cur_g - step)
                if event.key in (pygame.K_DELETE, pygame.K_BACKSPACE):
                    return self._apply_gap_pill_value(chart, undo, 0)
                return None

            if self._has_bar_selection():
                if event.key == pygame.K_t:
                    return self._toggle_selected_anchor(chart, undo)
                if event.key == pygame.K_UP:
                    self._apply_selection_transform_immediate(chart, undo, "move", 1, ripple_now)
                    return None
                if event.key == pygame.K_DOWN:
                    self._apply_selection_transform_immediate(chart, undo, "move", -1, ripple_now)
                    return None
                if event.key == pygame.K_RIGHTBRACKET:
                    self._apply_selection_transform_immediate(chart, undo, "resize_top", 1, ripple_now)
                    return None
                if event.key == pygame.K_LEFTBRACKET:
                    self._apply_selection_transform_immediate(chart, undo, "resize_top", -1, ripple_now)
                    return None
                if event.key == pygame.K_EQUALS:
                    # Stretch bottom edge downward (+1f duration, start -1f)
                    self._apply_selection_transform_immediate(chart, undo, "resize_bottom", -1, False)
                    return None
                if event.key == pygame.K_MINUS:
                    # Trim bottom edge upward (-1f duration, start +1f)
                    self._apply_selection_transform_immediate(chart, undo, "resize_bottom", 1, False)
                    return None
                if event.key in (pygame.K_DELETE, pygame.K_BACKSPACE):
                    count = self._total_selected()
                    undo.push(chart)
                    sel_ids = {id(n) for n in self.selected_notes}
                    kept = [n for n in chart.notes if id(n) not in sel_ids]
                    if self.selected_dir_blocks:
                        kept = _subtract_dir_spans(kept, [(s, e) for s, e, _ in self.selected_dir_blocks])
                    chart.notes = kept
                    chart.merge_contiguous()
                    self.clear_selection()
                    return f"Deleted {count} bar(s)."

                if self.dir_mode == "DIR" and self.selected_dir_blocks:
                    num_map = {
                        pygame.K_1: 1, pygame.K_KP1: 1,
                        pygame.K_2: 2, pygame.K_KP2: 2,
                        pygame.K_3: 3, pygame.K_KP3: 3,
                        pygame.K_4: 4, pygame.K_KP4: 4,
                        pygame.K_5: 5, pygame.K_KP5: 5,
                        pygame.K_6: 6, pygame.K_KP6: 6,
                        pygame.K_7: 7, pygame.K_KP7: 7,
                        pygame.K_8: 8, pygame.K_KP8: 8,
                        pygame.K_9: 9, pygame.K_KP9: 9,
                    }
                    if event.key in num_map:
                        nd = num_map[event.key]
                        undo.push(chart)
                        targets = []
                        for s, e, _ in self.selected_dir_blocks:
                            chart.replace_dir_span(s, e, s, e, nd)
                            if nd != 5:
                                targets.append((s, e, nd))
                        sel_btn_spans = [(n.lane, n.start_frame, n.end_frame) for n in self.selected_notes]
                        self._reselect_after_merge(chart, sel_btn_spans, targets)
                        return None

                if self._total_selected() == 1 and event.key in (pygame.K_a, pygame.K_b, pygame.K_c, pygame.K_s):
                    b_lane = {pygame.K_a: "A", pygame.K_b: "B", pygame.K_c: "C", pygame.K_s: "S"}[event.key]
                    s, e = self._selection_bounds()
                    undo.push(chart)
                    self._toggle_matching_button(chart, s, max(1, e - s), b_lane)
                    return None

        return None

    @staticmethod
    def _toggle_matching_button(chart: ComboChart, start_f: int, dur: int, lane: str) -> None:
        exact = [n for n in chart.notes if n.lane == lane and n.start_frame == start_f and n.duration == dur]
        if exact:
            for n in exact:
                chart.notes.remove(n)
        else:
            chart.notes.append(ComboNote(start_f, max(1, dur), lane))
            chart.merge_contiguous()

    def _draw_lane_bar(
        self,
        surf: pygame.Surface,
        rect: pygame.Rect,
        lane_name: str,
        duration: int,
        selected: bool,
        small_font: pygame.font.Font,
        direction: Optional[int] = None,
        anchor: bool = False,
    ) -> None:
        col = LANE_COLORS[lane_name]
        pygame.draw.rect(surf, col, rect, border_radius=4)

        if rect.h >= 12:
            if direction is not None:
                if rect.w >= 86 and rect.h >= 16:
                    txt_str = f"{duration}f" if lane_name != "DIR" else f"{direction} ({duration}f)"
                    dtxt = small_font.render(txt_str, True, (15, 15, 18))
                    surf.blit(dtxt, dtxt.get_rect(center=(rect.centerx - 11, rect.centery)))
                    arrow_r = min(8.0, max(4.5, rect.h * 0.34))
                    draw_dir_arrow(surf, rect.right - 16, rect.centery, direction, arrow_r, (15, 15, 18))
                else:
                    arrow_r = min(9.0, max(4.5, rect.h * 0.38))
                    draw_dir_arrow(surf, rect.centerx, rect.centery, direction, arrow_r, (15, 15, 18))
            else:
                label = f"{lane_name} {duration}f" if rect.h >= 15 else lane_name
                btxt = small_font.render(label, True, (15, 15, 18))
                surf.blit(btxt, btxt.get_rect(center=rect.center))

        if anchor:
            pygame.draw.rect(surf, ANCHOR_COLOR, rect, 2, border_radius=4)
            if rect.h >= 8:
                dy_c = rect.centery
                dx_l = rect.left + 6
                pygame.draw.polygon(
                    surf,
                    ANCHOR_COLOR,
                    [(dx_l, dy_c - 4), (dx_l + 4, dy_c), (dx_l, dy_c + 4), (dx_l - 4, dy_c)],
                )

        if selected:
            pygame.draw.rect(surf, (255, 255, 255), rect, 2, border_radius=4)
            # Top & bottom cyan handles show both ends can be stretched
            pygame.draw.line(surf, (120, 220, 255), (rect.left + 5, rect.top + 1), (rect.right - 5, rect.top + 1), 3)
            if rect.h >= 10:
                pygame.draw.line(surf, (120, 220, 255), (rect.left + 5, rect.bottom - 2), (rect.right - 5, rect.bottom - 2), 3)

    def _draw_gap_pill(
        self,
        surf: pygame.Surface,
        gs: int,
        ge: int,
        btn_x0: int,
        btn_w: int,
        hover: bool,
        selected: bool,
        small_font: pygame.font.Font,
    ) -> Optional[pygame.Rect]:
        gap_f = ge - gs
        y_bot = self.frame_to_y(gs)
        y_top = self.frame_to_y(ge)
        y_mid = (y_bot + y_top) * 0.5
        px_span = gap_f * self.px_per_frame

        if not selected and (px_span < 16 or y_top > self.timeline_rect.bottom or y_bot < self.timeline_rect.top):
            return None

        if hover or selected:
            band_h = max(4, int(abs(y_bot - y_top)))
            band_top = int(min(y_top, y_bot))
            band = pygame.Surface((btn_w, band_h), pygame.SRCALPHA)
            band.fill((*GAP_COLOR, 38 if selected else 24))
            surf.blit(band, (btn_x0, band_top))
            _draw_dashed_hline(surf, btn_x0, btn_x0 + btn_w, y_bot, GAP_COLOR, 6, 4, 2 if selected else 1)
            if gap_f > 0:
                _draw_dashed_hline(surf, btn_x0, btn_x0 + btn_w, y_top, GAP_COLOR, 6, 4, 2 if selected else 1)

        pill_h = 20 if selected or hover else max(16, min(22, int(px_span) - 2))
        pill_w = 114
        cx = btn_x0 + btn_w // 2
        pill = pygame.Rect(0, 0, pill_w, pill_h)
        pill.center = (cx, int(y_mid))

        bg = (28, 48, 68) if selected else ((24, 34, 48) if hover else (18, 22, 30))
        border = GAP_COLOR if (selected or hover) else (66, 76, 98)
        tcol = TEXT_COLOR if (selected or hover) else (130, 142, 168)
        pygame.draw.rect(surf, bg, pill, border_radius=10)
        pygame.draw.rect(surf, border, pill, 2 if selected else 1, border_radius=10)

        lbl = small_font.render(f"{gap_f}f gap", True, tcol)
        surf.blit(lbl, lbl.get_rect(center=(pill.centerx, pill.centery - 1)))

        c_arr = GAP_COLOR if (selected or hover) else (98, 110, 136)
        ax_l = pill.left + 11
        ax_r = pill.right - 11
        pygame.draw.polygon(surf, c_arr, [(ax_l, pill.centery - 5), (ax_l - 4, pill.centery), (ax_l + 4, pill.centery)])
        pygame.draw.polygon(surf, c_arr, [(ax_r, pill.centery + 5), (ax_r - 4, pill.centery), (ax_r + 4, pill.centery)])
        return pill

    def draw(
        self,
        surf: pygame.Surface,
        chart: ComboChart,
        undo: UndoManager,
        font: pygame.font.Font,
        small_font: pygame.font.Font,
        tiny_font: pygame.font.Font,
        saved_state_frame: Optional[float] = None,
    ) -> None:
        if self.drag_kind is None:
            self._sanitize_selection(chart)
        self._rebuild_gap_controls(chart)
        self._sync_gap_texts(chart)

        lanes, lane_w = self._lane_layout()
        lane_area_w = len(lanes) * lane_w
        btn_x0, btn_w = self._button_area_x(lanes, lane_w)
        header_y = TOP_BAR_H + 16
        hdr_bg = pygame.Rect(self.timeline_rect.x, header_y, self.timeline_rect.width, 34)
        pygame.draw.rect(surf, PANEL_COLOR, hdr_bg, border_radius=6)
        surf.blit(small_font.render("FRAME", True, MUTED_TEXT), (self.timeline_rect.x + 12, header_y + 9))

        for i, name in enumerate(lanes):
            cx = self.lane_x_start + i * lane_w + lane_w // 2
            if name in DIR_LANES:
                lbl = font.render(name, True, LANE_COLORS[name])
                surf.blit(lbl, lbl.get_rect(center=(cx - 10, header_y + 17)))
                draw_dir_arrow(surf, cx + 10, header_y + 17, DIR_LANE_TO_NUMPAD[name], 7.0, LANE_COLORS[name])
            else:
                lbl = font.render(name, True, LANE_COLORS[name])
                surf.blit(lbl, lbl.get_rect(center=(cx, header_y + 17)))

        pygame.draw.rect(surf, (14, 16, 22), self.timeline_rect, border_radius=6)
        surf.set_clip(self.timeline_rect)

        min_f = max(0, int(self.scroll_frame) - 5)
        max_f = int(self.scroll_frame + self.timeline_rect.height / self.px_per_frame) + 10
        step = 1 if self.px_per_frame >= 14 else (5 if self.px_per_frame >= 6 else (10 if self.px_per_frame >= 3 else 20))

        for f in range((min_f // step) * step, max_f, step):
            y = int(self.frame_to_y(f))
            if self.timeline_rect.top <= y <= self.timeline_rect.bottom:
                major = f % (step * 2) == 0 or f % 10 == 0
                col = (44, 48, 62) if major else (26, 29, 38)
                pygame.draw.line(surf, col, (self.timeline_rect.x, y), (self.timeline_rect.right, y))
                if major or step == 1:
                    ftxt = small_font.render(f"{f}f", True, MUTED_TEXT)
                    surf.blit(ftxt, (self.timeline_rect.x + 8, y - 8))

        split_idx = 1 if self.dir_mode == "DIR" else 4
        for i in range(len(lanes) + 1):
            lx = self.lane_x_start + i * lane_w
            is_group_sep = i == split_idx
            pygame.draw.line(
                surf,
                (92, 102, 128) if is_group_sep else (36, 40, 52),
                (lx, self.timeline_rect.top),
                (lx, self.timeline_rect.bottom),
                2 if is_group_sep else 1,
            )

        # Button-only gap pills (centered across A/B/C/S columns)
        mouse = pygame.mouse.get_pos()
        hover_sizens = self.drag_kind in ("resize_top", "resize_bottom", "gap")
        self._gap_pills = []
        gaps = chart.build_button_gaps()
        drawn_selected_gap = False
        for gs, ge in gaps:
            is_sel = (self.selected_gap == (gs, ge))
            if is_sel:
                drawn_selected_gap = True
            y_mid = (self.frame_to_y(gs) + self.frame_to_y(ge)) * 0.5
            est_rect = pygame.Rect(0, 0, 114, 22)
            est_rect.center = (btn_x0 + btn_w // 2, int(y_mid))
            hover = est_rect.collidepoint(mouse) and self.timeline_rect.collidepoint(mouse)
            if hover:
                hover_sizens = True
            pill = self._draw_gap_pill(surf, gs, ge, btn_x0, btn_w, hover, is_sel, small_font)
            if pill is not None:
                self._gap_pills.append(((gs, ge), pill))

        if self.selected_gap is not None and not drawn_selected_gap:
            gs, ge = self.selected_gap
            pill = self._draw_gap_pill(surf, gs, ge, btn_x0, btn_w, False, True, small_font)
            if pill is not None:
                self._gap_pills.append(((gs, ge), pill))

        if self.dir_mode == "DIR":
            sel_dir_set = set(self.selected_dir_blocks)
            for blk in chart.build_dir_blocks():
                tup = (blk["start_frame"], blk["end_frame"], blk["direction"])
                rect = self._bar_rect(0, lane_w, blk["start_frame"], blk["duration"])
                if rect.bottom < self.timeline_rect.top or rect.top > self.timeline_rect.bottom:
                    continue
                if rect.collidepoint(mouse) and self._hit_drag_kind(rect, mouse[1]) != "move":
                    hover_sizens = True
                self._draw_lane_bar(
                    surf, rect, "DIR", blk["duration"],
                    selected=(tup in sel_dir_set),
                    small_font=small_font,
                    direction=blk["direction"],
                )

        sel_note_ids = {id(n) for n in self.selected_notes}
        for n in chart.notes:
            if self.dir_mode == "DIR" and n.lane in DIR_LANES:
                continue
            lane_i = lanes.index(n.lane)
            rect = self._bar_rect(lane_i, lane_w, n.start_frame, n.duration)
            if rect.bottom < self.timeline_rect.top or rect.top > self.timeline_rect.bottom:
                continue
            if rect.collidepoint(mouse) and self._hit_drag_kind(rect, mouse[1]) != "move":
                hover_sizens = True
            direction = DIR_LANE_TO_NUMPAD.get(n.lane) if n.lane in DIR_LANES else None
            self._draw_lane_bar(
                surf, rect, n.lane, n.duration,
                selected=(id(n) in sel_note_ids),
                small_font=small_font,
                direction=direction,
                anchor=bool(getattr(n, "anchor", False)) and (n.lane in BUTTON_ORDER),
            )

        self._set_cursor("sizens" if hover_sizens else "arrow")

        qc_patterns = chart.detect_quarter_circles()
        if qc_patterns:
            _draw_quarter_circle_links(
                surf, qc_patterns, self.dir_mode, lanes, self.lane_x_start, lane_w,
                self.frame_to_y, self.timeline_rect.top, self.timeline_rect.bottom,
                tiny_font, subtle=True,
            )

        anchor_frames = sorted(
            {n.start_frame for n in chart.notes if n.lane in BUTTON_ORDER and getattr(n, "anchor", False)}
        )
        for af in anchor_frames:
            ya = self.frame_to_y(af)
            if self.timeline_rect.top <= ya <= self.timeline_rect.bottom:
                _draw_dashed_hline(surf, self.timeline_rect.x, self.timeline_rect.right, ya, ANCHOR_COLOR, 7, 5, 2)
                badge_x = self.timeline_rect.right - (
                    124 if (saved_state_frame is not None and abs(saved_state_frame - af) < 2) else 52
                )
                _draw_motion_badge(surf, badge_x, ya - 10, f"ANCHOR {af}f", ANCHOR_COLOR, tiny_font)

        if saved_state_frame is not None:
            y_state = self.frame_to_y(saved_state_frame)
            if self.timeline_rect.top <= y_state <= self.timeline_rect.bottom:
                _draw_dashed_hline(surf, self.timeline_rect.x, self.timeline_rect.right, y_state, STATE_COLOR, 7, 5, 2)
                _draw_motion_badge(surf, self.timeline_rect.right - 48, y_state - 10, f"STATE {int(round(saved_state_frame))}f", STATE_COLOR, tiny_font)

        if self.drag_kind in ("move", "resize_top") and (self.ripple_mode or (pygame.key.get_mods() & pygame.KMOD_SHIFT)):
            anchor = self.drag_orig_min_start if self.drag_kind == "move" else self.drag_orig_max_end
            ya = self.frame_to_y(anchor)
            if self.timeline_rect.top <= ya <= self.timeline_rect.bottom:
                _draw_dashed_hline(surf, self.lane_x_start, self.lane_x_start + lane_area_w, ya, RIPPLE_COLOR, 6, 4, 2)

        surf.set_clip(None)
        pygame.draw.rect(surf, BORDER_COLOR, self.timeline_rect, 1, border_radius=6)

        # --- Inspector Panel ---
        insp = self.insp_rect
        pygame.draw.rect(surf, PANEL_COLOR, insp, border_radius=8)
        pygame.draw.rect(surf, BORDER_COLOR, insp, 1, border_radius=8)

        surf.blit(font.render("CHART INSPECTOR", True, TEXT_COLOR), (insp.x + 16, insp.y + 14))
        self.btn_undo.enabled = bool(undo.undo_stack)
        self.btn_redo.enabled = bool(undo.redo_stack)
        self.btn_undo.draw(surf, small_font, self.btn_undo.rect.collidepoint(mouse))
        self.btn_redo.draw(surf, small_font, self.btn_redo.rect.collidepoint(mouse))

        visible_count = (
            len(chart.build_dir_blocks()) + sum(1 for n in chart.notes if n.lane in BUTTON_ORDER)
            if self.dir_mode == "DIR"
            else len(chart.notes)
        )
        mode_name = "L/D/R/U" if self.dir_mode == "SPLIT" else "Stick"
        state_lbl = f"{int(round(saved_state_frame))}f" if saved_state_frame is not None else "None"
        summary = [
            f"Name: {chart.name}",
            f"Player: {chart.player}   FPS: {chart.fps}   Layout: {mode_name}",
            f"Bars: {visible_count}   Anchors: {len(anchor_frames)}   Len: {chart.total_frames()}f",
            f"Undo: {len(undo.undo_stack)}   Redo: {len(undo.redo_stack)}   State: {state_lbl}",
        ]
        y = insp.y + 44
        for line in summary:
            surf.blit(small_font.render(line, True, MUTED_TEXT), (insp.x + 16, y))
            y += 18

        pygame.draw.line(surf, BORDER_COLOR, (insp.x + 14, 200), (insp.right - 14, 200))

        self.btn_ripple.active = self.ripple_mode
        self.btn_ripple.label = f"Ripple: {'ON' if self.ripple_mode else 'OFF'}"
        self.btn_sel_after.enabled = self._has_bar_selection() or (self.selected_gap is not None)
        self.btn_ripple.draw(surf, small_font, self.btn_ripple.rect.collidepoint(mouse))
        self.btn_sel_after.draw(surf, small_font, self.btn_sel_after.rect.collidepoint(mouse))
        self.btn_merge.draw(surf, small_font, self.btn_merge.rect.collidepoint(mouse))

        pygame.draw.line(surf, BORDER_COLOR, (insp.x + 14, 242), (insp.right - 14, 242))

        def _draw_gap_row(
            lbl_text: str,
            box_rect: pygame.Rect,
            text_val: str,
            focused: bool,
            suffix: str,
            buttons: List[UIButton],
            enabled: bool = True,
        ) -> None:
            surf.blit(small_font.render(lbl_text, True, TEXT_COLOR if enabled else MUTED_TEXT), (insp.x + 16, box_rect.y + 4))
            bg_in = (20, 24, 34) if focused else ((36, 40, 52) if enabled else (26, 29, 36))
            bd_in = GAP_COLOR if focused else BORDER_COLOR
            pygame.draw.rect(surf, bg_in, box_rect, border_radius=5)
            pygame.draw.rect(surf, bd_in, box_rect, 2 if focused else 1, border_radius=5)
            show_caret = focused and ((pygame.time.get_ticks() // 450) % 2 == 0)
            in_txt = small_font.render(text_val + ("|" if show_caret else ""), True, TEXT_COLOR if enabled else MUTED_TEXT)
            surf.blit(in_txt, (box_rect.x + 8, box_rect.y + 4))
            surf.blit(small_font.render(suffix, True, MUTED_TEXT), (box_rect.right + 8, box_rect.y + 4))
            for gb in buttons:
                gb.draw(surf, small_font, gb.rect.collidepoint(mouse))

        if self.selected_gap is not None:
            gs, ge = self.selected_gap
            surf.blit(font.render("Selected Button Gap", True, GAP_COLOR), (insp.x + 16, 252))
            surf.blit(small_font.render(f"Range: {gs}f -> {ge}f  ({ge - gs}f between btns)", True, TEXT_COLOR), (insp.x + 16, 278))
            _draw_gap_row(
                "Gap Size:", self.gap_pill_rect, self.gap_pill_text,
                self._active_gap_field == "gap", "f (pushes rest)", self.gap_pill_buttons,
            )
            surf.blit(small_font.render("Drag pill or type frames + Enter.", True, MUTED_TEXT), (insp.x + 16, 376))
            surf.blit(small_font.render("Up/Down: ±1f (Shift ±5f), Del: 0f.", True, MUTED_TEXT), (insp.x + 16, 396))
        elif self._has_bar_selection():
            if self._total_selected() > 1:
                ss, se = self._selection_bounds()
                lane_set = sorted(
                    {n.lane for n in self.selected_notes} | ({"DIR"} if self.selected_dir_blocks else set()),
                    key=lambda x: LANE_INDEX.get(x, -1),
                )
                surf.blit(font.render(f"Selected: {self._total_selected()} bars", True, TEXT_COLOR), (insp.x + 16, 250))
                surf.blit(small_font.render(f"Span: {ss}f -> {se}f  ({se - ss}f)", True, TEXT_COLOR), (insp.x + 16, 276))
                surf.blit(small_font.render(f"Lanes: {', '.join(lane_set)}", True, MUTED_TEXT), (insp.x + 16, 296))
            elif len(self.selected_dir_blocks) == 1:
                s, e, d = self.selected_dir_blocks[0]
                surf.blit(font.render("Selected DIR Block", True, TEXT_COLOR), (insp.x + 16, 250))
                surf.blit(small_font.render(f"Start: {s}f   End: {e}f   Dur: {e - s}f", True, TEXT_COLOR), (insp.x + 16, 276))
                surf.blit(small_font.render(f"Direction: {d} ({DIR_LABELS[d]})", True, TEXT_COLOR), (insp.x + 16, 296))
                draw_dir_arrow(surf, insp.x + 175, 304, d, 8.0, LANE_COLORS["DIR"])
            else:
                n = self.selected_notes[0]
                prev_ends = [p.end_frame for p in chart.notes if p.lane == n.lane and p.end_frame <= n.start_frame]
                lane_gap = (n.start_frame - max(prev_ends)) if prev_ends else 0
                surf.blit(font.render(f"Selected Lane: {n.lane}", True, TEXT_COLOR), (insp.x + 16, 250))
                if n.lane in DIR_LANES:
                    draw_dir_arrow(surf, insp.x + 185, 261, DIR_LANE_TO_NUMPAD[n.lane], 9.0, LANE_COLORS[n.lane])
                surf.blit(small_font.render(f"Start: {n.start_frame}f   End: {n.end_frame}f   Dur: {n.duration}f", True, TEXT_COLOR), (insp.x + 16, 276))
                surf.blit(small_font.render(f"Same-Lane Gap: {lane_gap}f", True, MUTED_TEXT), (insp.x + 16, 296))

            sel_btns = [n for n in self.selected_notes if n.lane in BUTTON_ORDER]
            self.btn_anchor.enabled = bool(sel_btns)
            self.btn_anchor.active = bool(sel_btns) and all(bool(getattr(n, "anchor", False)) for n in sel_btns)
            self.btn_anchor.label = "Anchor: ON (T)" if self.btn_anchor.active else "Anchor (T)"
            self.btn_anchor.draw(surf, small_font, self.btn_anchor.enabled and self.btn_anchor.rect.collidepoint(mouse))

            has_after = self._compute_gap_after(chart) is not None
            _draw_gap_row(
                "Gap Below:", self.gap_below_rect, self.gap_below_text,
                self._active_gap_field == "below", "f (pushes sel+)", self.gap_below_buttons,
            )
            _draw_gap_row(
                "Gap Above:", self.gap_above_rect, self.gap_above_text,
                self._active_gap_field == "above",
                "f (pushes above)" if has_after else "(no bar above)",
                self.gap_above_buttons,
                enabled=has_after,
            )
            surf.blit(small_font.render("Drag top or bottom cyan edge to stretch.", True, MUTED_TEXT), (insp.x + 16, 466))
            surf.blit(small_font.render("Shift+Drag pushes downstream too.", True, MUTED_TEXT), (insp.x + 16, 486))
        else:
            surf.blit(small_font.render("Click a bar or button-gap pill to edit.", True, MUTED_TEXT), (insp.x + 16, 258))
            surf.blit(small_font.render("Ctrl+Click bars to multi-select.", True, MUTED_TEXT), (insp.x + 16, 280))
            surf.blit(small_font.render("Drag top or bottom edge to stretch.", True, MUTED_TEXT), (insp.x + 16, 302))

        pygame.draw.line(surf, BORDER_COLOR, (insp.x + 14, 516), (insp.right - 14, 516))
        surf.blit(font.render("EDITOR CONTROLS", True, TEXT_COLOR), (insp.x + 16, 524))
        tips = [
            "Click / Ctrl+Click: Select / multi-select",
            "T: Toggle Anchor resync on button(s)",
            "Drag body: Move   Top/Bot cyan: Stretch",
            "Shift+Drag (or Ripple): Push rest up/down",
            "Click/Drag btn gap pill: Edit gap & push",
            "Double-click empty lane: Add 3f bar",
            "Up/Down: ±1f   [ / ]: Top   - / =: Bottom",
            "Ctrl+Z / Ctrl+Y: Undo / Redo",
            "Ctrl+A: Select all   M: Merge touching",
            "Keys 1-9 (Stick): DIR   Del: Remove",
            "Wheel: Scroll   Ctrl+Wheel: Zoom",
        ]
        ty = 546
        for tip in tips:
            surf.blit(small_font.render(tip, True, MUTED_TEXT), (insp.x + 16, ty))
            ty += 19

# --- Guitar Hero Style Rhythm Mini-Game ---
class RhythmTrainer:
    def __init__(
        self,
        bg_mode: str = "PAD",
        always_on_top: bool = False,
        state_hold_ms: int = 500,
        state_lead_in_frames: int = 0,
        wait_for_input: bool = True,
    ) -> None:
        self.dir_mode = "SPLIT"
        self.bg_mode = bg_mode if bg_mode in BG_MODES else "PAD"
        self.always_on_top = bool(always_on_top)
        self.state_hold_ms = max(200, int(state_hold_ms))
        self.state_lead_in_frames = max(0, min(300, int(state_lead_in_frames)))
        self.lead_in_text = str(self.state_lead_in_frames)
        self.lead_in_focused = False
        self.lead_in_rect = pygame.Rect(980, TOP_BAR_H + 212, 86, 30)

        self.playing = False
        self.speed = 1.0
        self.loop = True
        self.metronome = True
        self.wait_for_input = bool(wait_for_input)
        self.waiting_for_input = False
        self._wait_buttons: Set[str] = set()
        self._wait_target_frame = 0.0

        self.lead_in_frames = 90.0
        self._lead_target = 0.0
        self.current_frame = -self.lead_in_frames
        self._raw_frame = -self.lead_in_frames
        self.px_per_frame = 9.0

        # Sequential button pointer & anchor resync state
        self._ptr_steps: List[ButtonStep] = []
        self._ptr_idx = 0
        self._chord_seen: Dict[str, float] = {}
        self._active_snaps: List[AnchorSnap] = []
        self._resync_flash_timer = 0

        self.saved_state_frame: Optional[float] = None
        self._state_press_ms: Optional[int] = None
        self._state_press_frame: float = 0.0
        self._state_long_fired = False
        self._state_ignore_until_release = False
        self._reset_ignore_until_release = False
        self._stop_ignore_until_release = False

        # Ghost recording & review (100% speed only, monotonic raw clock, last 10 runs)
        self.ghost_runs: List[GhostRun] = []
        self._ghost_run_counter = 0
        self._ghost_active: Dict[str, float] = {}
        self._ghost_current: List[ComboNote] = []
        self._ghost_run_start = 0.0
        self.ghost_mode = False
        self.ghost_idx = -1
        self.ghost_scroll = 0.0
        self.ghost_px_per_frame = 10.0

        self.hit_status: Dict[int, str] = {}
        self.offsets: List[int] = []
        self.streak = 0
        self.best_streak = 0
        self.last_judgement = ""
        self.last_judgement_color = TEXT_COLOR
        self.judgement_timer = 0

        self._bind_queue: List[str] = []
        self._bind_axis_rest: List[float] = []
        self._bind_axis_seen_wake: Set[int] = set()
        self._bind_locked_axes: Set[int] = set()
        self._last_metro_beat = -999

        self.sfx_perfect = _make_tone(880, 70, 0.22)
        self.sfx_good = _make_tone(620, 70, 0.18)
        self.sfx_miss = _make_tone(180, 120, 0.22)
        self.sfx_tick = _make_tone(1200, 25, 0.10)
        self.sfx_anchor = _make_tone(1120, 65, 0.20)
        self.sfx_state_save = _make_tone(1040, 75, 0.22)
        self.sfx_state_reset = _make_tone(520, 45, 0.16)
        self.sfx_state_clear = _make_tone(260, 140, 0.22)

        self.btn_play = UIButton(
            pygame.Rect(810, TOP_BAR_H + 20, 190, 34),
            "Play / Restart (Space)",
            "toggle_play",
            active_color=(52, 168, 92),
        )
        self.btn_wait = UIButton(
            pygame.Rect(1079, TOP_BAR_H + 60, 126, 32),
            f"Wait Btn: {'ON' if self.wait_for_input else 'OFF'}",
            "toggle_wait",
            active=self.wait_for_input,
            active_color=(72, 138, 198),
        )
        self.btn_state = UIButton(
            pygame.Rect(810, TOP_BAR_H + 174, 185, 32),
            "STATE: None",
            "state_btn",
            color=(52, 54, 68),
            active_color=(158, 126, 36),
        )
        self.btn_state_minus = UIButton(pygame.Rect(1003, TOP_BAR_H + 174, 58, 32), "<Btn", "state_minus")
        self.btn_state_plus = UIButton(pygame.Rect(1067, TOP_BAR_H + 174, 58, 32), "Btn>", "state_plus")
        self.btn_ghost = UIButton(
            pygame.Rect(810, TOP_BAR_H + 248, 175, 32),
            "Ghost: OFF (G)",
            "toggle_ghost",
            color=(52, 58, 76),
            active_color=(64, 148, 188),
        )
        self.btn_ghost_prev = UIButton(pygame.Rect(991, TOP_BAR_H + 248, 42, 32), "<", "ghost_prev")
        self.btn_ghost_next = UIButton(pygame.Rect(1163, TOP_BAR_H + 248, 42, 32), ">", "ghost_next")

        self.buttons = [
            self.btn_play,
            UIButton(pygame.Rect(1015, TOP_BAR_H + 20, 190, 34), "Speed: 100%", "cycle_speed"),
            UIButton(pygame.Rect(810, TOP_BAR_H + 60, 126, 32), "Loop: ON", "toggle_loop", active=True),
            UIButton(pygame.Rect(944, TOP_BAR_H + 60, 127, 32), "Metro: ON", "toggle_metro", active=True),
            self.btn_wait,
            UIButton(
                pygame.Rect(810, TOP_BAR_H + 98, 190, 32),
                BG_LABELS[self.bg_mode],
                "cycle_bg",
                active=(self.bg_mode != "OFF"),
                active_color=(62, 134, 152),
            ),
            UIButton(
                pygame.Rect(1015, TOP_BAR_H + 98, 190, 32),
                f"On Top: {'ON' if self.always_on_top else 'OFF'}",
                "toggle_top",
                active=self.always_on_top,
                active_color=(122, 86, 178),
            ),
            UIButton(pygame.Rect(810, TOP_BAR_H + 136, 94, 32), "Bind All", "bind_all"),
            UIButton(pygame.Rect(910, TOP_BAR_H + 136, 94, 32), "Bind State", "bind_state", color=(68, 66, 94)),
            UIButton(pygame.Rect(1010, TOP_BAR_H + 136, 94, 32), "Bind Reset", "bind_reset", color=(88, 62, 72)),
            UIButton(pygame.Rect(1110, TOP_BAR_H + 136, 95, 32), "Bind Stop", "bind_stop", color=(94, 58, 58)),
            self.btn_state,
            self.btn_state_minus,
            self.btn_state_plus,
            UIButton(pygame.Rect(1131, TOP_BAR_H + 174, 74, 32), "Clear", "state_clear", color=(88, 52, 58)),
            self.btn_ghost,
            self.btn_ghost_prev,
            self.btn_ghost_next,
        ]

    @property
    def is_binding(self) -> bool:
        return bool(self._bind_queue)

    def _highway_layout(self) -> Tuple[pygame.Rect, Tuple[str, ...], int, int]:
        lanes = _lanes_for_mode(self.dir_mode)
        if self.dir_mode == "DIR":
            rect = pygame.Rect(190, TOP_BAR_H + 24, 510, WIN_H - TOP_BAR_H - 48)
            lane_w = rect.width // 5
        else:
            rect = pygame.Rect(110, TOP_BAR_H + 24, 656, WIN_H - TOP_BAR_H - 48)
            lane_w = rect.width // 8
        hit_y = rect.bottom - 95
        return rect, lanes, lane_w, hit_y

    @staticmethod
    def _button_start_frames(chart: ComboChart) -> List[int]:
        return sorted({n.start_frame for n in chart.notes if n.lane in BUTTON_ORDER})

    @staticmethod
    def _build_button_steps(chart: ComboChart, from_frame: float) -> List[ButtonStep]:
        """Group button notes by exact start_frame into ordered single/chord steps."""
        by_frame: Dict[int, List[ComboNote]] = {}
        for n in chart.notes:
            if n.lane in BUTTON_ORDER and n.start_frame >= from_frame:
                by_frame.setdefault(n.start_frame, []).append(n)
        steps: List[ButtonStep] = []
        for f in sorted(by_frame.keys()):
            grp = by_frame[f]
            steps.append(
                ButtonStep(
                    frame=f,
                    buttons={n.lane for n in grp},
                    is_anchor=any(bool(getattr(n, "anchor", False)) for n in grp),
                )
            )
        return steps

    @staticmethod
    def _find_next_button_snap(chart: ComboChart, from_frame: float) -> Optional[Tuple[int, Set[str]]]:
        cands = [n for n in chart.notes if n.lane in BUTTON_ORDER and n.start_frame >= from_frame]
        if not cands:
            return None
        snap_f = min(n.start_frame for n in cands)
        btns = {n.lane for n in cands if n.start_frame == snap_f}
        return snap_f, btns

    def _snap_frame_to_nearest_button(self, chart: ComboChart, frame: float) -> float:
        starts = self._button_start_frames(chart)
        if not starts:
            return float(int(round(max(0.0, min(float(chart.total_frames()), frame)))))
        return float(min(starts, key=lambda f: abs(f - frame)))

    def _step_state_button(self, chart: ComboChart, direction: int) -> Optional[float]:
        starts = self._button_start_frames(chart)
        if not starts or self.saved_state_frame is None:
            return None
        cur = self.saved_state_frame
        if direction < 0:
            earlier = [f for f in starts if f < cur - 0.5]
            return float(earlier[-1]) if earlier else float(starts[0])
        later = [f for f in starts if f > cur + 0.5]
        return float(later[0]) if later else float(starts[-1])

    def clear_ghosts(self) -> None:
        self.ghost_runs.clear()
        self._ghost_run_counter = 0
        self._ghost_active.clear()
        self._ghost_current.clear()
        self._active_snaps.clear()
        self.ghost_mode = False
        self.ghost_idx = -1

    def _archive_current_ghost(self) -> None:
        """Flush held inputs on the monotonic raw clock (100% speed only, last 10 runs)."""
        if self.speed != 1.0:
            self._ghost_active.clear()
            self._ghost_current.clear()
            self._active_snaps.clear()
            return
        for lane, s_f in list(self._ghost_active.items()):
            dur = max(1, int(round(self._raw_frame - s_f)))
            self._ghost_current.append(ComboNote(int(round(s_f)), dur, lane))
        self._ghost_active.clear()
        if not self._ghost_current:
            self._active_snaps.clear()
            return

        active_st = [v for v in self.hit_status.values() if v not in ("SKIP", "HOLD")]
        hits = sum(1 for v in active_st if v != "MISS")
        acc = (100.0 * hits / len(active_st)) if active_st else 0.0

        notes = sorted(self._ghost_current, key=lambda n: (n.start_frame, LANE_INDEX.get(n.lane, 99)))
        snaps = list(self._active_snaps)
        self._ghost_current.clear()
        self._active_snaps.clear()
        self._ghost_run_counter += 1
        self.ghost_runs.append(
            GhostRun(
                run_num=self._ghost_run_counter,
                chart=ComboChart(name=f"Run #{self._ghost_run_counter}", fps=60, player="P1", notes=notes),
                start_frame=self._ghost_run_start,
                accuracy=acc,
                snaps=snaps,
            )
        )
        if len(self.ghost_runs) > 10:
            self.ghost_runs = self.ghost_runs[-10:]
        self.ghost_idx = len(self.ghost_runs) - 1

    def _toggle_ghost_mode(self) -> str:
        if not self.ghost_mode:
            self._archive_current_ghost()
            self.playing = False
            self.waiting_for_input = False
            self.ghost_mode = True
            if self.ghost_runs:
                self.ghost_idx = len(self.ghost_runs) - 1
                self.ghost_scroll = max(-15.0, self.ghost_runs[self.ghost_idx].start_frame - 5.0)
                return f"Ghost Review: Run #{self.ghost_runs[self.ghost_idx].run_num} (wheel scroll, Ctrl+wheel zoom)."
            return "Ghost Review: no 100%-speed runs recorded yet."
        self.ghost_mode = False
        return "Exited Ghost Review."

    def commit_lead_in(self, config: Dict[str, Any]) -> str:
        raw = self.lead_in_text.strip()
        if not raw:
            val = 0
        else:
            try:
                val = int(raw)
            except ValueError:
                val = self.state_lead_in_frames
        val = max(0, min(300, val))
        self.state_lead_in_frames = val
        self.lead_in_text = str(val)
        self.lead_in_focused = False
        config["state_lead_in_frames"] = val
        save_config(config)
        return f"State lead-in: {val}f ({val / 60.0:.2f}s)."

    def clear_saved_state(self) -> None:
        self.saved_state_frame = None
        self._state_press_ms = None
        self._state_long_fired = False

    def reset(
        self,
        start_immediately: bool = True,
        use_saved_state: bool = True,
        chart: Optional[ComboChart] = None,
    ) -> None:
        self._archive_current_ghost()
        self.hit_status.clear()
        self.offsets.clear()
        self.streak = 0
        self.last_judgement = ""
        self.judgement_timer = 0
        self._last_metro_beat = -999
        self.waiting_for_input = False
        self._wait_buttons = set()
        self._ptr_steps = []
        self._ptr_idx = 0
        self._chord_seen.clear()
        self._active_snaps.clear()
        self._resync_flash_timer = 0

        if start_immediately:
            self.ghost_mode = False

        anchor = 0.0
        has_state = use_saved_state and self.saved_state_frame is not None
        if has_state:
            if chart is not None:
                self.saved_state_frame = max(0.0, min(float(chart.total_frames()), self.saved_state_frame))
            anchor = float(self.saved_state_frame)

        snap = self._find_next_button_snap(chart, anchor) if (self.wait_for_input and chart is not None) else None
        if snap is not None:
            snap_f, wait_btns = snap
            if has_state:
                self.saved_state_frame = float(snap_f)
            target = float(snap_f)
            self._lead_target = target
            self._wait_target_frame = target
            self.current_frame = target
            self._raw_frame = target
            self._wait_buttons = wait_btns
            self.waiting_for_input = start_immediately
            play_items = build_play_items(chart, self.dir_mode)
            for idx, item in enumerate(play_items):
                if item.start_frame < target:
                    self.hit_status[idx] = "HOLD" if item.end_frame > target else "SKIP"
        elif has_state:
            target = anchor
            self._lead_target = target
            self.current_frame = target - float(self.state_lead_in_frames)
            self._raw_frame = self.current_frame
            if chart is not None:
                play_items = build_play_items(chart, self.dir_mode)
                for idx, item in enumerate(play_items):
                    if item.start_frame < target:
                        self.hit_status[idx] = "HOLD" if item.end_frame > target else "SKIP"
        else:
            self._lead_target = 0.0
            self.current_frame = -self.lead_in_frames
            self._raw_frame = self.current_frame

        if chart is not None:
            self._ptr_steps = self._build_button_steps(chart, self._lead_target)

        self._ghost_run_start = self._lead_target
        self.playing = start_immediately

    def _start_binding(self, queue_names: List[str], inputs: LiveInputTracker) -> Optional[str]:
        inputs.refresh_joystick()
        if inputs.joystick is None:
            return "No gamepad connected to bind."
        self._bind_queue = list(queue_names)
        self._bind_axis_rest = [inputs.joystick.get_axis(i) for i in range(inputs.joystick.get_numaxes())]
        self._bind_axis_seen_wake = set()
        self._bind_locked_axes = set()
        return f"Press pad input for '{self._bind_queue[0]}' (Space skip, ESC cancel)."

    def _finish_one_bind(self, bind_spec: Dict[str, Any], inputs: LiveInputTracker) -> str:
        name = self._bind_queue.pop(0)
        inputs.pad_map[name] = bind_spec
        if not self._bind_queue:
            inputs.save_pad_map()
            self._state_ignore_until_release = True
            self._reset_ignore_until_release = True
            self._stop_ignore_until_release = True
            return f"Saved pad mapping ({name}:{_format_binding(bind_spec)})."
        return f"Bound {name}. Next: press '{self._bind_queue[0]}' (Space skip)."

    def handle_event(
        self,
        event: pygame.event.Event,
        inputs: LiveInputTracker,
        config: Dict[str, Any],
        chart: ComboChart,
    ) -> Optional[str]:
        if self._bind_queue:
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self._bind_queue.clear()
                    return "Binding cancelled."
                if event.key == pygame.K_SPACE:
                    skipped = self._bind_queue.pop(0)
                    if not self._bind_queue:
                        inputs.save_pad_map()
                        self._state_ignore_until_release = True
                        self._reset_ignore_until_release = True
                        self._stop_ignore_until_release = True
                        return f"Skipped {skipped}. Mapping saved."
                    return f"Skipped {skipped}. Next: press '{self._bind_queue[0]}'."
                return None

            if event.type == pygame.JOYBUTTONDOWN:
                return self._finish_one_bind({"type": "btn", "index": int(event.button)}, inputs)

            if event.type == pygame.JOYAXISMOTION:
                ax = int(event.axis)
                if ax < len(self._bind_axis_rest):
                    if len(self._bind_axis_rest) >= 4 and ax in (0, 1):
                        return None
                    rest = self._bind_axis_rest[ax]
                    if (
                        abs(rest) < 0.1
                        and ax >= 3
                        and event.value <= -0.85
                        and ax not in self._bind_axis_seen_wake
                    ):
                        self._bind_axis_rest[ax] = float(event.value)
                        self._bind_axis_seen_wake.add(ax)
                        return None

                    delta = event.value - rest
                    if ax in self._bind_locked_axes:
                        if abs(delta) < 0.35 or (rest <= -0.5 and event.value < 0.0):
                            self._bind_locked_axes.discard(ax)
                        return None

                    if abs(delta) >= 0.70 and abs(event.value) >= 0.55:
                        self._bind_locked_axes.add(ax)
                        return self._finish_one_bind(
                            {
                                "type": "axis",
                                "index": ax,
                                "rest": round(rest, 2),
                                "sign": 1 if delta > 0 else -1,
                            },
                            inputs,
                        )
            return None

        if self.lead_in_focused and event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return self.commit_lead_in(config)
            if event.key == pygame.K_ESCAPE:
                self.lead_in_text = str(self.state_lead_in_frames)
                self.lead_in_focused = False
                return "Lead-in edit cancelled."
            if event.key == pygame.K_BACKSPACE:
                self.lead_in_text = self.lead_in_text[:-1]
                return None
            if event.key == pygame.K_DELETE:
                self.lead_in_text = ""
                return None
            if event.unicode.isdigit() and len(self.lead_in_text) < 3:
                self.lead_in_text += event.unicode
                return None
            return None

        if event.type == pygame.MOUSEWHEEL:
            mpos = pygame.mouse.get_pos()
            if self.ghost_mode:
                highway_rect, _, _, _ = self._highway_layout()
                if highway_rect.collidepoint(mpos):
                    if pygame.key.get_mods() & pygame.KMOD_CTRL:
                        self.ghost_px_per_frame = max(3.0, min(24.0, self.ghost_px_per_frame + event.y * 1.25))
                    else:
                        step = max(4.0, 72.0 / max(3.0, self.ghost_px_per_frame))
                        self.ghost_scroll = max(-20.0, self.ghost_scroll + event.y * step)
                    return None
            if self.lead_in_rect.collidepoint(mpos):
                step = 1 if (pygame.key.get_mods() & pygame.KMOD_SHIFT) else 5
                val = max(0, min(300, self.state_lead_in_frames + event.y * step))
                self.state_lead_in_frames = val
                self.lead_in_text = str(val)
                config["state_lead_in_frames"] = val
                save_config(config)
                return f"State lead-in: {val}f ({val / 60.0:.2f}s)."

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                self.reset(start_immediately=not self.playing, use_saved_state=True, chart=chart)
            elif event.key == pygame.K_r:
                self.reset(start_immediately=True, use_saved_state=True, chart=chart)
            elif event.key == pygame.K_g:
                return self._toggle_ghost_mode()
            elif self.ghost_mode and event.key == pygame.K_LEFT and self.ghost_runs:
                self.ghost_idx = max(0, self.ghost_idx - 1)
                self.ghost_scroll = max(-15.0, self.ghost_runs[self.ghost_idx].start_frame - 5.0)
            elif self.ghost_mode and event.key == pygame.K_RIGHT and self.ghost_runs:
                self.ghost_idx = min(len(self.ghost_runs) - 1, self.ghost_idx + 1)
                self.ghost_scroll = max(-15.0, self.ghost_runs[self.ghost_idx].start_frame - 5.0)
            elif event.key == pygame.K_ESCAPE:
                if self.ghost_mode:
                    self.ghost_mode = False
                    return "Exited Ghost Review."
                self._bind_queue.clear()
            return None

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.lead_in_rect.collidepoint(event.pos):
                self.lead_in_focused = True
                return "Type state lead-in frames (0-300), then Enter."

            commit_msg: Optional[str] = None
            if self.lead_in_focused:
                commit_msg = self.commit_lead_in(config)

            for b in self.buttons:
                if b.enabled and b.rect.collidepoint(event.pos):
                    if b.action == "toggle_play":
                        self.reset(start_immediately=not self.playing, use_saved_state=True, chart=chart)
                    elif b.action == "cycle_speed":
                        speeds = [0.5, 0.75, 1.0]
                        nxt = speeds[(speeds.index(self.speed) + 1) % len(speeds)]
                        self.speed = nxt
                        b.label = f"Speed: {int(self.speed * 100)}%"
                        if self.speed != 1.0:
                            self._ghost_active.clear()
                            self._ghost_current.clear()
                            self._active_snaps.clear()
                    elif b.action == "toggle_loop":
                        self.loop = not self.loop
                        b.active = self.loop
                        b.label = f"Loop: {'ON' if self.loop else 'OFF'}"
                    elif b.action == "toggle_metro":
                        self.metronome = not self.metronome
                        b.active = self.metronome
                        b.label = f"Metro: {'ON' if self.metronome else 'OFF'}"
                    elif b.action == "toggle_wait":
                        self.wait_for_input = not self.wait_for_input
                        b.active = self.wait_for_input
                        b.label = f"Wait Btn: {'ON' if self.wait_for_input else 'OFF'}"
                        config["wait_for_input"] = self.wait_for_input
                        save_config(config)
                        if self.wait_for_input and self.saved_state_frame is not None:
                            self.saved_state_frame = self._snap_frame_to_nearest_button(chart, self.saved_state_frame)
                        if self.playing or self.waiting_for_input:
                            self.reset(start_immediately=True, use_saved_state=True, chart=chart)
                        return f"Wait for first button: {'ON' if self.wait_for_input else 'OFF'}."
                    elif b.action == "cycle_bg":
                        nxt = BG_MODES[(BG_MODES.index(self.bg_mode) + 1) % len(BG_MODES)]
                        self.bg_mode = nxt
                        b.label = BG_LABELS[nxt]
                        b.active = nxt != "OFF"
                        config["bg_mode"] = nxt
                        save_config(config)
                        return f"Background input: {nxt}"
                    elif b.action == "toggle_top":
                        self.always_on_top = not self.always_on_top
                        ok = _set_window_topmost(self.always_on_top)
                        b.active = self.always_on_top
                        b.label = f"On Top: {'ON' if self.always_on_top else 'OFF'}"
                        config["always_on_top"] = self.always_on_top
                        save_config(config)
                        return "Window pinned on top." if (self.always_on_top and ok) else ("Unpinned." if ok else "On Top unavailable.")
                    elif b.action == "bind_all":
                        return self._start_binding(list(BIND_ORDER), inputs)
                    elif b.action == "bind_state":
                        return self._start_binding(["STATE"], inputs)
                    elif b.action == "bind_reset":
                        return self._start_binding(["RESET"], inputs)
                    elif b.action == "bind_stop":
                        return self._start_binding(["STOP"], inputs)
                    elif b.action == "state_btn":
                        if self.saved_state_frame is None:
                            raw_f = max(0.0, min(float(chart.total_frames()), self.current_frame))
                            self.saved_state_frame = (
                                self._snap_frame_to_nearest_button(chart, raw_f)
                                if self.wait_for_input
                                else float(int(round(raw_f)))
                            )
                            if self.sfx_state_save:
                                self.sfx_state_save.play()
                            return f"Saved state at {int(self.saved_state_frame)}f."
                        self.reset(start_immediately=True, use_saved_state=True, chart=chart)
                        if self.sfx_state_reset:
                            self.sfx_state_reset.play()
                        return f"Reset to state {int(self.saved_state_frame)}f."
                    elif b.action == "state_minus" and self.saved_state_frame is not None:
                        if self.wait_for_input:
                            stepped = self._step_state_button(chart, -1)
                            if stepped is not None:
                                self.saved_state_frame = stepped
                        else:
                            self.saved_state_frame = max(0.0, self.saved_state_frame - 1.0)
                        if not self.playing or self.waiting_for_input:
                            self.reset(start_immediately=self.waiting_for_input, use_saved_state=True, chart=chart)
                        return f"Save state at {int(self.saved_state_frame)}f."
                    elif b.action == "state_plus" and self.saved_state_frame is not None:
                        if self.wait_for_input:
                            stepped = self._step_state_button(chart, 1)
                            if stepped is not None:
                                self.saved_state_frame = stepped
                        else:
                            self.saved_state_frame = min(float(chart.total_frames()), self.saved_state_frame + 1.0)
                        if not self.playing or self.waiting_for_input:
                            self.reset(start_immediately=self.waiting_for_input, use_saved_state=True, chart=chart)
                        return f"Save state at {int(self.saved_state_frame)}f."
                    elif b.action == "state_clear":
                        was_waiting = self.waiting_for_input
                        self.clear_saved_state()
                        if was_waiting:
                            self.reset(start_immediately=True, use_saved_state=False, chart=chart)
                        if self.sfx_state_clear:
                            self.sfx_state_clear.play()
                        return "Save state cleared."
                    elif b.action == "toggle_ghost":
                        return self._toggle_ghost_mode()
                    elif b.action == "ghost_prev" and self.ghost_runs:
                        self.ghost_idx = max(0, self.ghost_idx - 1)
                        self.ghost_scroll = max(-15.0, self.ghost_runs[self.ghost_idx].start_frame - 5.0)
                    elif b.action == "ghost_next" and self.ghost_runs:
                        self.ghost_idx = min(len(self.ghost_runs) - 1, self.ghost_idx + 1)
                        self.ghost_scroll = max(-15.0, self.ghost_runs[self.ghost_idx].start_frame - 5.0)
                    return commit_msg
            return commit_msg
        return None

    def _process_state_button(
        self, chart: ComboChart, inputs: LiveInputTracker
    ) -> Tuple[Optional[str], bool]:
        if self._bind_queue:
            self._state_press_ms = None
            self._state_long_fired = False
            return None, False

        if self._state_ignore_until_release:
            if not inputs.curr_state_held:
                self._state_ignore_until_release = False
            return None, False

        now = pygame.time.get_ticks()

        if inputs.curr_state_held and not inputs.prev_state_held:
            self._state_press_ms = now
            self._state_press_frame = max(0.0, min(float(chart.total_frames()), self.current_frame))
            self._state_long_fired = False

        if inputs.curr_state_held and self._state_press_ms is not None and not self._state_long_fired:
            if (now - self._state_press_ms) >= self.state_hold_ms:
                self._state_long_fired = True
                if self.saved_state_frame is not None:
                    was_waiting = self.waiting_for_input
                    self.saved_state_frame = None
                    if was_waiting:
                        self.reset(start_immediately=True, use_saved_state=False, chart=chart)
                    if self.sfx_state_clear:
                        self.sfx_state_clear.play()
                    return "Save state cleared.", False
                return "No save state to clear.", False

        if not inputs.curr_state_held and inputs.prev_state_held:
            msg: Optional[str] = None
            did_reset = False
            if self._state_press_ms is not None and not self._state_long_fired:
                if self.saved_state_frame is None:
                    if not self.ghost_mode:
                        self.saved_state_frame = (
                            self._snap_frame_to_nearest_button(chart, self._state_press_frame)
                            if self.wait_for_input
                            else float(int(round(self._state_press_frame)))
                        )
                        if self.sfx_state_save:
                            self.sfx_state_save.play()
                        snap_note = " (snapped to btn)" if self.wait_for_input else ""
                        msg = f"Saved state at {int(self.saved_state_frame)}f{snap_note}."
                else:
                    self.reset(start_immediately=True, use_saved_state=True, chart=chart)
                    if self.sfx_state_reset:
                        self.sfx_state_reset.play()
                    if self.waiting_for_input:
                        b_str = "/".join(sorted(self._wait_buttons, key=BUTTON_ORDER.index))
                        msg = f"Waiting for {b_str} at {int(self._wait_target_frame)}f..."
                    else:
                        msg = f"Reset to state {int(self.saved_state_frame)}f (-{self.state_lead_in_frames}f)."
                    did_reset = True
            self._state_press_ms = None
            self._state_long_fired = False
            return msg, did_reset

        return None, False

    def _register_hit(self, idx: int, delta: float) -> Tuple[str, Tuple[int, int, int]]:
        df = int(round(delta))
        abs_df = abs(df)
        if abs_df <= 1:
            grade, col = "PERFECT", (90, 235, 255)
        elif abs_df <= 3:
            grade, col = "GREAT", (95, 230, 125)
        else:
            grade, col = "GOOD", (245, 210, 75)

        self.hit_status[idx] = grade
        self.offsets.append(df)
        self.streak += 1
        self.best_streak = max(self.best_streak, self.streak)
        tag = "ON TIME" if df == 0 else (f"{df}f EARLY" if df < 0 else f"+{df}f LATE")
        self.last_judgement = f"{grade}  ({tag})"
        self.last_judgement_color = col
        self.judgement_timer = 45
        return grade, col

    def _apply_anchor_snap(
        self,
        step: ButtonStep,
        play_items: List[PlayItem],
        curr_dir: int,
        curr_lanes: Set[str],
    ) -> None:
        """Snap highway clock to step.frame, log raw drift, and reset downstream hit statuses."""
        anchor_f = float(step.frame)
        section_drift = self.current_frame - anchor_f
        self.current_frame = anchor_f
        cum_shift = self._raw_frame - anchor_f
        self._active_snaps.append(
            AnchorSnap(anchor_frame=step.frame, section_drift=section_drift, cum_shift=cum_shift)
        )

        for idx, item in enumerate(play_items):
            if item.start_frame > step.frame:
                self.hit_status.pop(idx, None)
            elif item.start_frame < step.frame:
                if idx not in self.hit_status:
                    self.hit_status[idx] = "HOLD" if item.end_frame > step.frame else "SKIP"
            else:
                if item.lane in step.buttons:
                    self.hit_status[idx] = "ANCHOR"
                elif (item.lane == "DIR" and curr_dir == item.direction) or (
                    item.lane in DIR_LANES and item.lane in curr_lanes
                ):
                    self.hit_status[idx] = "ANCHOR"

        df = int(round(section_drift))
        self.offsets.append(df)
        self.streak += 1
        self.best_streak = max(self.best_streak, self.streak)
        tag = "0f" if df == 0 else f"{df:+d}f"
        self.last_judgement = f"RESYNC  ({tag})"
        self.last_judgement_color = ANCHOR_COLOR
        self.judgement_timer = 50
        self._resync_flash_timer = 18
        self._last_metro_beat = int(math.floor(self.current_frame / 15.0))
        if self.sfx_anchor:
            self.sfx_anchor.play()

    def _step_button_pointer(
        self,
        new_btns: Set[str],
        play_items: List[PlayItem],
        curr_dir: int,
        curr_lanes: Set[str],
    ) -> Set[str]:
        """Advance sequential button pointer (2f unordered chord window). Returns buttons consumed by an anchor snap."""
        if self._ptr_idx >= len(self._ptr_steps):
            return set()

        step = self._ptr_steps[self._ptr_idx]

        # Expire partial chord presses older than 2 frames
        if self._chord_seen:
            self._chord_seen = {
                b: t for b, t in self._chord_seen.items() if (self._raw_frame - t) <= 2.0
            }

        if not new_btns:
            return set()

        if len(step.buttons) == 1:
            req = next(iter(step.buttons))
            if req not in new_btns:
                return set()
            self._chord_seen.clear()
            self._ptr_idx += 1
            if step.is_anchor:
                self._apply_anchor_snap(step, play_items, curr_dir, curr_lanes)
                return set(step.buttons)
            return set()

        # Multi-button chord: unordered within 2f, completes on the latest press
        for b in new_btns & step.buttons:
            self._chord_seen[b] = self._raw_frame

        if step.buttons.issubset(self._chord_seen.keys()):
            self._chord_seen.clear()
            self._ptr_idx += 1
            if step.is_anchor:
                self._apply_anchor_snap(step, play_items, curr_dir, curr_lanes)
                return set(step.buttons)
        return set()

    def update(
        self, chart: ComboChart, inputs: LiveInputTracker, recording: bool = False
    ) -> Optional[str]:
        curr_dir, curr_btns, dir_trig, new_btns, curr_lanes, new_lanes = inputs.poll(bg_mode=self.bg_mode)

        if self._reset_ignore_until_release and not inputs.curr_reset_held:
            self._reset_ignore_until_release = False
        if self._state_ignore_until_release and not inputs.curr_state_held:
            self._state_ignore_until_release = False
        if self._stop_ignore_until_release and not inputs.curr_stop_held:
            self._stop_ignore_until_release = False

        state_msg: Optional[str] = None
        if not recording:
            # STOP button (Xbox Start): stops playback/waiting only, never starts it
            if (
                not self._bind_queue
                and not self._stop_ignore_until_release
                and inputs.stop_just_pressed
            ):
                if self.playing or self.waiting_for_input:
                    self._archive_current_ghost()
                    self.playing = False
                    self.waiting_for_input = False
                    return "Playback stopped."
                return None

            state_msg, did_reset = self._process_state_button(chart, inputs)
            if did_reset:
                return state_msg

            state_bind = inputs.pad_map.get("STATE")
            reset_bind = inputs.pad_map.get("RESET")
            same_as_state = (reset_bind is not None and reset_bind == state_bind)
            if (
                not self._bind_queue
                and not self._reset_ignore_until_release
                and not same_as_state
                and inputs.reset_just_pressed
            ):
                self.reset(start_immediately=True, use_saved_state=True, chart=chart)
                if self.sfx_state_reset:
                    self.sfx_state_reset.play()
                if self.waiting_for_input:
                    b_str = "/".join(sorted(self._wait_buttons, key=BUTTON_ORDER.index))
                    return f"Waiting for {b_str} at {int(self._wait_target_frame)}f..."
                tag = f"state {int(round(self.saved_state_frame))}f" if self.saved_state_frame is not None else "start"
                return f"Reset to {tag}."

        play_items = build_play_items(chart, self.dir_mode)
        if not self.playing or not play_items:
            return state_msg

        # Pause at the snapped start button until the player presses it
        if self.waiting_for_input:
            triggered = new_btns & self._wait_buttons
            if not triggered:
                return state_msg

            self.waiting_for_input = False
            self.current_frame = self._wait_target_frame
            self._raw_frame = self._wait_target_frame
            self._last_metro_beat = int(math.floor(self.current_frame / 15.0))
            target_int = int(round(self._wait_target_frame))

            for idx, item in enumerate(play_items):
                if idx in self.hit_status or item.start_frame != target_int:
                    continue
                if item.lane in triggered:
                    self._register_hit(idx, 0.0)
                elif item.lane == "DIR" and curr_dir == item.direction:
                    self._register_hit(idx, 0.0)
                elif item.lane in DIR_LANES and item.lane in curr_lanes:
                    self._register_hit(idx, 0.0)

            # Advance pointer on the opening step (or hold chord progress for 2f if multi-button)
            if self._ptr_idx < len(self._ptr_steps) and self._ptr_steps[self._ptr_idx].frame == target_int:
                step0 = self._ptr_steps[self._ptr_idx]
                if len(step0.buttons) == 1 or step0.buttons.issubset(triggered):
                    self._ptr_idx += 1
                    self._chord_seen.clear()
                else:
                    for b in triggered:
                        self._chord_seen[b] = self._raw_frame

            if self.sfx_perfect:
                self.sfx_perfect.play()

            # Stamp trigger button + held directions into the raw Ghost at 0f
            if self.speed == 1.0 and not self.ghost_mode:
                for lane in curr_lanes:
                    self._ghost_active[lane] = self._raw_frame
            return state_msg

        self.current_frame += self.speed
        self._raw_frame += self.speed
        if self.judgement_timer > 0:
            self.judgement_timer -= 1
        if self._resync_flash_timer > 0:
            self._resync_flash_timer -= 1

        # Record live ghost inputs on the monotonic raw clock (100% speed only)
        if self.speed == 1.0 and not self.ghost_mode and self._raw_frame >= self._lead_target - 15.0:
            for lane in LANE_ORDER:
                if lane in curr_lanes:
                    if lane not in self._ghost_active:
                        self._ghost_active[lane] = self._raw_frame
                elif lane in self._ghost_active:
                    s_f = self._ghost_active.pop(lane)
                    dur = max(1, int(round(self._raw_frame - s_f)))
                    self._ghost_current.append(ComboNote(int(round(s_f)), dur, lane))

        # Sequential button pointer & anchor clock resync
        anchor_consumed: Set[str] = set()
        if self.current_frame >= self._lead_target - 15.0:
            anchor_consumed = self._step_button_pointer(new_btns, play_items, curr_dir, curr_lanes)

        if self.metronome and self.sfx_tick is not None:
            beat = int(math.floor(self.current_frame / 15.0))
            if beat != self._last_metro_beat:
                self._last_metro_beat = beat
                self.sfx_tick.play()

        hit_window = 6.0
        played_grade: Optional[str] = None

        if self.dir_mode == "SPLIT":
            for lane in new_lanes:
                if lane in anchor_consumed:
                    continue
                best_idx: Optional[int] = None
                best_abs = hit_window + 1.0
                best_delta = 0.0
                for idx, item in enumerate(play_items):
                    if idx in self.hit_status or item.lane != lane:
                        continue
                    delta = self.current_frame - item.start_frame
                    if abs(delta) <= hit_window and abs(delta) < best_abs:
                        best_abs = abs(delta)
                        best_idx = idx
                        best_delta = delta
                if best_idx is not None:
                    grade, _ = self._register_hit(best_idx, best_delta)
                    if played_grade != "PERFECT":
                        played_grade = grade
        else:
            if dir_trig:
                best_idx = None
                best_abs = hit_window + 1.0
                best_delta = 0.0
                for idx, item in enumerate(play_items):
                    if idx in self.hit_status or item.lane != "DIR" or item.direction != curr_dir:
                        continue
                    delta = self.current_frame - item.start_frame
                    if abs(delta) <= hit_window and abs(delta) < best_abs:
                        best_abs = abs(delta)
                        best_idx = idx
                        best_delta = delta
                if best_idx is not None:
                    grade, _ = self._register_hit(best_idx, best_delta)
                    if played_grade != "PERFECT":
                        played_grade = grade

            for b in new_btns:
                if b in anchor_consumed:
                    continue
                best_idx = None
                best_abs = hit_window + 1.0
                best_delta = 0.0
                for idx, item in enumerate(play_items):
                    if idx in self.hit_status or item.lane != b:
                        continue
                    delta = self.current_frame - item.start_frame
                    if abs(delta) <= hit_window and abs(delta) < best_abs:
                        best_abs = abs(delta)
                        best_idx = idx
                        best_delta = delta
                if best_idx is not None:
                    grade, _ = self._register_hit(best_idx, best_delta)
                    if played_grade != "PERFECT":
                        played_grade = grade

        if played_grade == "PERFECT" and self.sfx_perfect:
            self.sfx_perfect.play()
        elif played_grade in ("GREAT", "GOOD") and self.sfx_good:
            self.sfx_good.play()

        for idx, item in enumerate(play_items):
            if idx not in self.hit_status and self.current_frame - item.start_frame > hit_window:
                self.hit_status[idx] = "MISS"
                self.streak = 0
                self.last_judgement = "MISS"
                self.last_judgement_color = (240, 80, 80)
                self.judgement_timer = 40
                if self.sfx_miss:
                    self.sfx_miss.play()

        if self.current_frame > chart.total_frames() + 45:
            if self.loop:
                self.reset(start_immediately=True, use_saved_state=True, chart=chart)
            else:
                self._archive_current_ghost()
                self.playing = False

        return state_msg

    def _draw_ghost_review(
        self,
        surf: pygame.Surface,
        highway_rect: pygame.Rect,
        chart: ComboChart,
        lanes: Tuple[str, ...],
        font: pygame.font.Font,
        small_font: pygame.font.Font,
        tiny_font: pygame.font.Font,
    ) -> None:
        pygame.draw.rect(surf, (13, 15, 22), highway_rect, border_radius=10)
        hdr_h = 34
        hdr = pygame.Rect(highway_rect.x, highway_rect.y, highway_rect.w, hdr_h)
        pygame.draw.rect(surf, PANEL_COLOR, hdr, border_radius=8)

        margin_l = 42
        lane_x0 = highway_rect.x + margin_l
        lane_w = (highway_rect.w - margin_l) // len(lanes)
        body = pygame.Rect(highway_rect.x, highway_rect.y + hdr_h, highway_rect.w, highway_rect.h - hdr_h)

        surf.blit(tiny_font.render("FRM", True, MUTED_TEXT), (highway_rect.x + 8, hdr.y + 10))
        for i, name in enumerate(lanes):
            cx = lane_x0 + i * lane_w + lane_w // 2
            lbl = small_font.render(name, True, LANE_COLORS[name])
            surf.blit(lbl, lbl.get_rect(center=(cx, hdr.centery)))

        surf.set_clip(body)
        px_f = self.ghost_px_per_frame
        base_y = body.bottom - 34

        def f_to_y(f: float) -> float:
            return base_y - (f - self.ghost_scroll) * px_f

        min_f = int(self.ghost_scroll) - 10
        max_f = int(self.ghost_scroll + body.h / px_f) + 12
        step = 1 if px_f >= 14 else (5 if px_f >= 6 else 10)
        for f in range((min_f // step) * step, max_f, step):
            y = int(f_to_y(f))
            if body.top <= y <= body.bottom:
                major = (f % 10 == 0)
                pygame.draw.line(surf, (44, 48, 62) if major else (24, 27, 36), (body.left, y), (body.right, y))
                if major or step == 1:
                    surf.blit(tiny_font.render(f"{f}f", True, MUTED_TEXT), (body.left + 6, y - 6))

        split_idx = 4 if self.dir_mode == "SPLIT" else 1
        for i in range(len(lanes) + 1):
            lx = lane_x0 + i * lane_w
            pygame.draw.line(
                surf,
                (92, 102, 128) if i == split_idx else (36, 40, 52),
                (lx, body.top),
                (lx, body.bottom),
                2 if i == split_idx else 1,
            )

        run: Optional[GhostRun] = (
            self.ghost_runs[self.ghost_idx] if (0 <= self.ghost_idx < len(self.ghost_runs)) else None
        )
        snaps: List[AnchorSnap] = run.snaps if run is not None else []

        def shift_for_frame(f: float) -> float:
            sh = 0.0
            for sn in snaps:
                if f >= sn.anchor_frame:
                    sh = sn.cum_shift
            return sh

        target_items = build_play_items(chart, self.dir_mode)
        qc_patterns = chart.detect_quarter_circles()
        if qc_patterns:
            _draw_quarter_circle_links(
                surf, qc_patterns, self.dir_mode, lanes, lane_x0, lane_w,
                lambda f: f_to_y(f + shift_for_frame(f)),
                body.top, body.bottom, tiny_font, subtle=True,
            )

        # Draw anchor resync divider lines (shifted to where the player actually snapped)
        snapped_frames = {sn.anchor_frame for sn in snaps}
        for sn in snaps:
            ys = f_to_y(sn.anchor_frame + sn.cum_shift)
            if body.top <= ys <= body.bottom:
                _draw_dashed_hline(surf, body.left, body.right, ys, ANCHOR_COLOR, 7, 5, 2)
                df_i = int(round(sn.section_drift))
                dtag = "0f" if df_i == 0 else f"{df_i:+d}f"
                _draw_motion_badge(surf, body.right - 72, ys - 10, f"RESYNC {dtag}", ANCHOR_COLOR, tiny_font)

        for af in sorted({n.start_frame for n in chart.notes if n.lane in BUTTON_ORDER and getattr(n, "anchor", False)}):
            if af in snapped_frames:
                continue
            ys = f_to_y(af + shift_for_frame(af))
            if body.top <= ys <= body.bottom:
                _draw_dashed_hline(surf, body.left, body.right, ys, (48, 128, 130), 5, 6, 1)
                _draw_motion_badge(surf, body.right - 64, ys - 10, f"ANCHOR {af}f", (48, 128, 130), tiny_font)

        # Shifted Target bars (Left half of each lane)
        half_w = max(8, (lane_w // 2) - 4)
        shifted_targets: List[Tuple[float, PlayItem]] = []
        for item in target_items:
            t_start = item.start_frame + shift_for_frame(item.start_frame)
            shifted_targets.append((t_start, item))
            y_bot = f_to_y(t_start)
            h_px = max(5, int(round(item.duration * px_f)) - 1)
            if y_bot < body.top or (y_bot - h_px) > body.bottom:
                continue
            li = lanes.index(item.lane)
            r = pygame.Rect(lane_x0 + li * lane_w + 3, int(y_bot - h_px), half_w, h_px)
            pygame.draw.rect(surf, LANE_COLORS[item.lane], r, border_radius=3)
            if getattr(item, "anchor", False):
                pygame.draw.rect(surf, ANCHOR_COLOR, r, 2, border_radius=3)
            if item.lane == "DIR" and h_px >= 12:
                draw_dir_arrow(surf, r.centerx, r.centery, item.direction, min(7.0, h_px * 0.35), (15, 16, 20))

        # Raw Monotonic Ghost bars (Right half of each lane, white border + ±Xf diff vs shifted target)
        if run is not None:
            ghost_items = build_play_items(run.chart, self.dir_mode)
            for g in ghost_items:
                y_bot = f_to_y(g.start_frame)
                h_px = max(5, int(round(g.duration * px_f)) - 1)
                if y_bot < body.top or (y_bot - h_px) > body.bottom:
                    continue
                li = lanes.index(g.lane)
                r = pygame.Rect(lane_x0 + li * lane_w + (lane_w // 2) + 1, int(y_bot - h_px), half_w, h_px)
                col = LANE_COLORS[g.lane]
                fill = tuple(min(255, int(c * 0.55 + 90)) for c in col)
                pygame.draw.rect(surf, fill, r, border_radius=3)
                pygame.draw.rect(surf, (255, 255, 255), r, 1, border_radius=3)
                if g.lane == "DIR" and h_px >= 12:
                    draw_dir_arrow(surf, r.centerx, r.centery, g.direction, min(7.0, h_px * 0.35), (15, 16, 20))

                cands = [
                    t_s
                    for t_s, t_it in shifted_targets
                    if t_it.lane == g.lane and (g.lane != "DIR" or t_it.direction == g.direction)
                ]
                if cands:
                    nearest = min(cands, key=lambda tf: abs(g.start_frame - tf))
                    df = int(round(g.start_frame - nearest))
                    if abs(df) <= 8:
                        tag = "0" if df == 0 else f"{df:+d}"
                        tcol = (90, 235, 255) if abs(df) <= 1 else ((95, 230, 125) if abs(df) <= 3 else (245, 210, 75))
                        tt = tiny_font.render(tag, True, tcol)
                        surf.blit(tt, tt.get_rect(midtop=(r.centerx, r.bottom + 1)))

            snap_note = f"  |  Snaps: {len(snaps)}" if snaps else ""
            banner = f"Run #{run.run_num} ({run.accuracy:.0f}%){snap_note}  |  L: Target (Snapped)   R: Ghost (Raw)"
            btxt = tiny_font.render(banner, True, STATE_COLOR)
            surf.blit(btxt, (body.left + 8, body.top + 6))
        else:
            msg = font.render("No 100%-speed runs recorded yet.", True, MUTED_TEXT)
            surf.blit(msg, msg.get_rect(center=body.center))

        if self.saved_state_frame is not None:
            ys = f_to_y(self.saved_state_frame)
            if body.top <= ys <= body.bottom:
                _draw_dashed_hline(surf, body.left, body.right, ys, STATE_COLOR, 7, 5, 2)
                _draw_motion_badge(surf, body.left + 46, ys - 10, f"STATE {int(round(self.saved_state_frame))}f", STATE_COLOR, tiny_font)

        surf.set_clip(None)
        pygame.draw.rect(surf, (90, 200, 240), highway_rect, 2, border_radius=10)

    def draw(
        self,
        surf: pygame.Surface,
        chart: ComboChart,
        inputs: LiveInputTracker,
        font: pygame.font.Font,
        big_font: pygame.font.Font,
        small_font: pygame.font.Font,
        tiny_font: pygame.font.Font,
    ) -> None:
        highway_rect, lanes, lane_w, hit_y = self._highway_layout()
        play_items = build_play_items(chart, self.dir_mode)

        if self.ghost_mode:
            self._draw_ghost_review(surf, highway_rect, chart, lanes, font, small_font, tiny_font)
        else:
            qc_patterns = chart.detect_quarter_circles()
            is_split = self.dir_mode == "SPLIT"
            rec_r = 22 if is_split else 24
            note_r = 19 if is_split else 21
            bar_w = 18 if is_split else 20

            pygame.draw.rect(surf, (13, 15, 22), highway_rect, border_radius=10)
            surf.set_clip(highway_rect)

            first_beat = int(math.floor((self.current_frame - 20) / 15.0)) * 15
            for f in range(first_beat, first_beat + 180, 15):
                y = hit_y - (f - self.current_frame) * self.px_per_frame
                if highway_rect.top <= y <= highway_rect.bottom:
                    col = (46, 52, 68) if f % 60 == 0 else (26, 30, 40)
                    pygame.draw.line(surf, col, (highway_rect.left, y), (highway_rect.right, y), 2 if f % 60 == 0 else 1)

            split_idx = 4 if is_split else 1
            for i in range(1, len(lanes)):
                lx = highway_rect.x + i * lane_w
                is_sep = i == split_idx
                pygame.draw.line(
                    surf,
                    (92, 102, 128) if is_sep else (36, 40, 52),
                    (lx, highway_rect.top),
                    (lx, highway_rect.bottom),
                    2 if is_sep else 1,
                )

            if qc_patterns:
                _draw_quarter_circle_links(
                    surf, qc_patterns, self.dir_mode, lanes, highway_rect.x, lane_w,
                    lambda f: hit_y - (f - self.current_frame) * self.px_per_frame,
                    highway_rect.top, highway_rect.bottom,
                    tiny_font, subtle=False,
                )

            # Anchor section divider lines on the live highway
            for af in sorted({n.start_frame for n in chart.notes if n.lane in BUTTON_ORDER and getattr(n, "anchor", False)}):
                ya = hit_y - (af - self.current_frame) * self.px_per_frame
                if highway_rect.top <= ya <= highway_rect.bottom:
                    _draw_dashed_hline(surf, highway_rect.left, highway_rect.right, ya, ANCHOR_COLOR, 7, 5, 2)
                    _draw_motion_badge(surf, highway_rect.right - 52, ya - 10, f"ANCHOR {af}f", ANCHOR_COLOR, tiny_font)

            if self.saved_state_frame is not None:
                y_state = hit_y - (self.saved_state_frame - self.current_frame) * self.px_per_frame
                if highway_rect.top <= y_state <= highway_rect.bottom:
                    _draw_dashed_hline(surf, highway_rect.left, highway_rect.right, y_state, STATE_COLOR, 7, 5, 2)
                    _draw_motion_badge(surf, highway_rect.left + 46, y_state - 10, f"STATE {int(round(self.saved_state_frame))}f", STATE_COLOR, tiny_font)

            hit_line_col = ANCHOR_COLOR if self._resync_flash_timer > 0 else (220, 225, 240)
            pygame.draw.line(surf, hit_line_col, (highway_rect.left, hit_y), (highway_rect.right, hit_y), 5 if self._resync_flash_timer > 0 else 3)

            for i, name in enumerate(lanes):
                cx = highway_rect.x + i * lane_w + lane_w // 2
                pressed = (inputs.curr_dir != 5) if name == "DIR" else (name in inputs.curr_lanes)
                r_col = LANE_COLORS[name] if pressed else (55, 62, 78)
                pygame.draw.circle(surf, r_col, (cx, hit_y), rec_r, 0 if pressed else 3)

                if name == "DIR" and pressed:
                    draw_dir_arrow(surf, cx, hit_y, inputs.curr_dir, 13.0, (15, 16, 20))
                elif name in DIR_LANES:
                    draw_dir_arrow(surf, cx, hit_y, DIR_LANE_TO_NUMPAD[name], 11.0, (15, 16, 20) if pressed else MUTED_TEXT)
                else:
                    tcol = (15, 16, 20) if pressed else MUTED_TEXT
                    lbl = font.render(name, True, tcol)
                    surf.blit(lbl, lbl.get_rect(center=(cx, hit_y)))

            for idx, item in enumerate(play_items):
                y_head = hit_y - (item.start_frame - self.current_frame) * self.px_per_frame
                tail_h = max(0.0, (item.duration - 1) * self.px_per_frame)
                if y_head + 30 < highway_rect.top or y_head - tail_h - 30 > highway_rect.bottom:
                    continue

                status = self.hit_status.get(idx)
                is_skipped = status == "SKIP"
                is_carry_hold = status == "HOLD"
                was_hit = status is not None and status not in ("MISS", "SKIP", "HOLD")
                is_anchor_item = getattr(item, "anchor", False)
                lane_i = lanes.index(item.lane)
                cx = highway_rect.x + lane_i * lane_w + lane_w // 2
                base_col = LANE_COLORS[item.lane]

                if is_skipped:
                    c = tuple(int(v * 0.22) for v in base_col)
                elif is_carry_hold:
                    c = tuple(int(v * 0.62) for v in base_col)
                elif was_hit:
                    c = tuple(int(v * 0.48) for v in base_col)
                else:
                    c = base_col

                lane_held = (
                    (item.lane == "DIR" and inputs.curr_dir == item.direction)
                    or (item.lane != "DIR" and item.lane in inputs.curr_lanes)
                )
                holding_now = (
                    (was_hit or is_carry_hold)
                    and item.duration >= 3
                    and item.start_frame <= self.current_frame <= item.end_frame
                    and lane_held
                )

                if item.duration >= 3:
                    bar_col = base_col if holding_now else tuple(int(v * 0.68) for v in c)
                    bar_rect = pygame.Rect(cx - bar_w // 2, int(y_head - tail_h), bar_w, int(tail_h))
                    pygame.draw.rect(surf, bar_col, bar_rect, border_radius=6)
                    if holding_now:
                        inner = bar_rect.inflate(-8, -2)
                        if inner.w > 2 and inner.h > 2:
                            pygame.draw.rect(surf, (255, 255, 255), inner, border_radius=4)

                pygame.draw.circle(surf, c, (cx, int(y_head)), note_r)
                is_wait_note = (
                    self.waiting_for_input
                    and item.lane in self._wait_buttons
                    and item.start_frame == int(round(self._wait_target_frame))
                )
                if is_anchor_item and not is_skipped:
                    pygame.draw.circle(surf, ANCHOR_COLOR, (cx, int(y_head)), note_r + 4, 2)
                border_c = (
                    STATE_COLOR
                    if (is_carry_hold or is_wait_note)
                    else (ANCHOR_COLOR if is_anchor_item else ((120, 128, 145) if is_skipped else (255, 255, 255)))
                )
                pygame.draw.circle(surf, border_c, (cx, int(y_head)), note_r, 3 if (is_wait_note or is_anchor_item) else 2)
                if item.lane == "DIR" or item.lane in DIR_LANES:
                    draw_dir_arrow(surf, cx, int(y_head), item.direction, 11.0 if is_split else 12.0, (14, 16, 20))
                else:
                    nt = font.render(item.lane, True, (14, 16, 20))
                    surf.blit(nt, nt.get_rect(center=(cx, int(y_head))))

            if self.waiting_for_input and self._wait_buttons:
                ordered = sorted(self._wait_buttons, key=BUTTON_ORDER.index)
                b_str = " / ".join(ordered)
                prompt_col = LANE_COLORS[ordered[0]] if len(ordered) == 1 else STATE_COLOR
                pill = pygame.Rect(0, 0, 290, 56)
                pill.center = (highway_rect.centerx, hit_y - 115)
                pygame.draw.rect(surf, (16, 20, 30), pill, border_radius=10)
                pygame.draw.rect(surf, prompt_col, pill, 2, border_radius=10)
                p1 = font.render(f"PRESS [ {b_str} ] TO START", True, prompt_col)
                p2 = small_font.render(f"Paused at {int(round(self._wait_target_frame))}f  (Start = Stop)", True, MUTED_TEXT)
                surf.blit(p1, p1.get_rect(center=(pill.centerx, pill.centery - 10)))
                surf.blit(p2, p2.get_rect(center=(pill.centerx, pill.centery + 13)))
            elif self.playing and self.current_frame < self._lead_target:
                rem = self._lead_target - self.current_frame
                sec = int(math.ceil(rem / 60.0))
                cd_col = STATE_COLOR if self.saved_state_frame is not None else (255, 230, 120)
                cd = big_font.render(str(sec), True, cd_col)
                surf.blit(cd, cd.get_rect(center=(highway_rect.centerx, highway_rect.centery - 46)))
                sub = small_font.render(f"-{int(math.ceil(rem))}f", True, cd_col)
                surf.blit(sub, sub.get_rect(center=(highway_rect.centerx, highway_rect.centery - 18)))

            if not self.waiting_for_input and self.judgement_timer > 0 and self.last_judgement:
                jtxt = big_font.render(self.last_judgement, True, self.last_judgement_color)
                surf.blit(jtxt, jtxt.get_rect(center=(highway_rect.centerx, hit_y - 120)))

            surf.set_clip(None)
            hw_border = ANCHOR_COLOR if self._resync_flash_timer > 0 else (STATE_COLOR if self.waiting_for_input else BORDER_COLOR)
            pygame.draw.rect(surf, hw_border, highway_rect, 2, border_radius=10)

        # Right-hand controls
        mouse = pygame.mouse.get_pos()
        self.btn_play.active = self.playing
        self.btn_play.label = "Waiting... (Space)" if self.waiting_for_input else "Play / Restart (Space)"
        self.btn_wait.active = self.wait_for_input
        self.btn_wait.label = f"Wait Btn: {'ON' if self.wait_for_input else 'OFF'}"
        self.btn_state.active = self.saved_state_frame is not None
        self.btn_state.label = (
            f"STATE: {int(round(self.saved_state_frame))}f"
            if self.saved_state_frame is not None
            else "STATE: None"
        )
        self.btn_state_minus.label = "<Btn" if self.wait_for_input else "-1f"
        self.btn_state_plus.label = "Btn>" if self.wait_for_input else "+1f"
        self.btn_state_minus.enabled = self.saved_state_frame is not None
        self.btn_state_plus.enabled = self.saved_state_frame is not None

        self.btn_ghost.active = self.ghost_mode
        self.btn_ghost.label = (
            "Ghost: ON (G)"
            if self.ghost_mode
            else ("Ghost (100% only)" if self.speed != 1.0 else "Ghost: OFF (G)")
        )
        self.btn_ghost_prev.enabled = bool(self.ghost_runs) and self.ghost_idx > 0
        self.btn_ghost_next.enabled = bool(self.ghost_runs) and self.ghost_idx < len(self.ghost_runs) - 1

        for b in self.buttons:
            b.draw(surf, small_font, b.enabled and b.rect.collidepoint(mouse))

        if self._state_press_ms is not None and not self._state_long_fired and inputs.curr_state_held:
            frac = min(1.0, (pygame.time.get_ticks() - self._state_press_ms) / float(self.state_hold_ms))
            badge_r = self.btn_state.rect
            fill_w = max(2, int((badge_r.width - 4) * frac))
            fill_col = (240, 88, 88) if self.saved_state_frame is not None else STATE_COLOR
            pygame.draw.rect(surf, fill_col, (badge_r.x + 2, badge_r.bottom - 5, fill_w, 3), border_radius=2)

        # Lead-in text field (used when Wait Btn is OFF)
        lbl_col = MUTED_TEXT if self.wait_for_input else TEXT_COLOR
        surf.blit(small_font.render("State Lead-in (frames):", True, lbl_col), (812, self.lead_in_rect.y + 6))
        bg_in = (20, 24, 34) if self.lead_in_focused else (36, 40, 52)
        border_in = STATE_COLOR if self.lead_in_focused else BORDER_COLOR
        pygame.draw.rect(surf, bg_in, self.lead_in_rect, border_radius=5)
        pygame.draw.rect(surf, border_in, self.lead_in_rect, 2 if self.lead_in_focused else 1, border_radius=5)

        show_caret = self.lead_in_focused and ((pygame.time.get_ticks() // 450) % 2 == 0)
        disp = self.lead_in_text + ("|" if show_caret else "")
        in_txt = small_font.render(disp, True, lbl_col)
        surf.blit(in_txt, (self.lead_in_rect.x + 8, self.lead_in_rect.y + 6))

        sec_note = "(Wait ON: bypassed)" if self.wait_for_input else f"({self.state_lead_in_frames / 60.0:.2f}s, 0-300f)"
        surf.blit(small_font.render(sec_note, True, MUTED_TEXT), (self.lead_in_rect.right + 10, self.lead_in_rect.y + 6))

        # Ghost run readout between < and >
        run_lbl = (
            f"#{self.ghost_runs[self.ghost_idx].run_num} ({self.ghost_idx + 1}/{len(self.ghost_runs)})"
            if (0 <= self.ghost_idx < len(self.ghost_runs))
            else "0/0"
        )
        rtxt = small_font.render(run_lbl, True, TEXT_COLOR if self.ghost_runs else MUTED_TEXT)
        surf.blit(rtxt, rtxt.get_rect(center=(1098, TOP_BAR_H + 264)))

        # Timing stats panel
        stats_rect = pygame.Rect(810, TOP_BAR_H + 288, 395, 430)
        pygame.draw.rect(surf, PANEL_COLOR, stats_rect, border_radius=8)
        pygame.draw.rect(surf, BORDER_COLOR, stats_rect, 1, border_radius=8)

        y = stats_rect.y + 10
        surf.blit(font.render("TIMING STATS", True, TEXT_COLOR), (stats_rect.x + 18, y))
        y += 24

        active_statuses = {k: v for k, v in self.hit_status.items() if v not in ("SKIP", "HOLD")}
        active_total = sum(1 for idx in range(len(play_items)) if self.hit_status.get(idx) not in ("SKIP", "HOLD"))
        hits = sum(1 for v in active_statuses.values() if v != "MISS")
        judged = len(active_statuses)
        acc = (100.0 * hits / judged) if judged else 100.0
        avg_off = (sum(self.offsets) / len(self.offsets)) if self.offsets else 0.0

        focus_tag = "Focused" if pygame.key.get_focused() else f"BG ({self.bg_mode})"
        pad_status = inputs.joystick.get_name()[:26] if inputs.joystick else "No gamepad (KB mode)"
        st_short = _format_binding(inputs.pad_map.get("STATE"))
        rs_short = _format_binding(inputs.pad_map.get("RESET"))
        sp_short = _format_binding(inputs.pad_map.get("STOP"))
        map_summary = (
            " ".join(f"{b}:{_format_binding(inputs.pad_map.get(b))}" for b in BUTTON_ORDER)
            + f" ST:{st_short} RS:{rs_short} SP:{sp_short}"
        )
        ptr_lbl = f"{self._ptr_idx}/{len(self._ptr_steps)}"
        lines = [
            f"Combo:      {chart.name}  [Step {ptr_lbl}]",
            f"Accuracy:   {acc:5.1f}%  ({hits}/{active_total})",
            f"Streak:     {self.streak}   (Best: {self.best_streak})",
            f"Avg Offset: {avg_off:+.2f}f   Input: {focus_tag}",
            f"Controller: {pad_status}",
            f"Map: {map_summary}",
            f"Axes: {inputs.raw_axes_text()}",
        ]
        for i_line, line in enumerate(lines):
            col_l = MUTED_TEXT if i_line == 6 else TEXT_COLOR
            surf.blit(small_font.render(line, True, col_l), (stats_rect.x + 18, y))
            y += 20

        y += 4
        surf.blit(small_font.render("EARLY (-6f)          0f          LATE (+6f)", True, MUTED_TEXT), (stats_rect.x + 28, y))
        y += 18
        bar_r = pygame.Rect(stats_rect.x + 24, y, stats_rect.width - 48, 18)
        pygame.draw.rect(surf, (18, 20, 28), bar_r, border_radius=5)
        pygame.draw.line(surf, (90, 235, 255), (bar_r.centerx, bar_r.top), (bar_r.centerx, bar_r.bottom), 2)
        for off in self.offsets[-12:]:
            px = int(bar_r.centerx + (max(-6, min(6, off)) / 6.0) * (bar_r.width // 2 - 6))
            pygame.draw.circle(surf, (240, 200, 75), (px, bar_r.centery), 4)

        if self._bind_queue:
            y += 24
            target = self._bind_queue[0]
            prompt = f"PRESS '{target}' ({len(self._bind_queue)} left, Space skip, ESC cancel)"
            surf.blit(small_font.render(prompt, True, STATE_COLOR), (stats_rect.x + 18, y))
        elif self.lead_in_focused:
            y += 24
            surf.blit(small_font.render("Enter to save lead-in, ESC to cancel.", True, STATE_COLOR), (stats_rect.x + 18, y))
        elif inputs.curr_state_held and self._state_press_ms is not None and not self._state_long_fired:
            y += 24
            hint_msg = "Hold to clear save state..." if self.saved_state_frame is not None else "Release to save state..."
            surf.blit(small_font.render(hint_msg, True, STATE_COLOR), (stats_rect.x + 18, y))

        y = stats_rect.bottom - 132
        pygame.draw.line(surf, BORDER_COLOR, (stats_rect.x + 16, y), (stats_rect.right - 16, y))
        y += 8
        tips = [
            "Controls & Global Hotkeys:",
            f"  State (ST / U): Tap save/reset, Hold {self.state_hold_ms/1000:.1f}s clear",
            "  Reset (RS / F8): Clear REC if recording, else restart",
            "  Stop (SP): Stop playback   G: Ghost Review (wheel/Ctrl)",
            "  F7: Play/Stop    F9/F10: REC/STOP",
            "  KB: WASD/Arrows + J=A K=B L=C I=S U=ST",
        ]
        for tip in tips:
            surf.blit(small_font.render(tip, True, MUTED_TEXT), (stats_rect.x + 18, y))
            y += 19


# --- Main Application ---
def main() -> None:
    pygame.init()
    try:
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    except pygame.error:
        pass

    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Avatar Legends — Input Tracker, Chart Editor & Rhythm Trainer")
    try:
        pygame.scrap.init()
    except Exception:
        pass
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("segoeui,arial,sans-serif", 18, bold=True)
    big_font = pygame.font.SysFont("segoeui,arial,sans-serif", 32, bold=True)
    small_font = pygame.font.SysFont("segoeui,arial,sans-serif", 15)
    tiny_font = pygame.font.SysFont("segoeui,arial,sans-serif", 11, bold=True)

    chart = make_sample_chart()
    undo = UndoManager(max_depth=100)
    incoming_charts: "queue.Queue[ComboChart]" = queue.Queue()
    hotkey_queue: "queue.Queue[str]" = queue.Queue()

    recorder = ScreenRecorder(
        on_chart_ready=incoming_charts.put,
        on_play_hotkey=hotkey_queue.put,
    )
    recorder.start_global_hotkeys()

    saved_dir_mode = str(recorder.config.get("dir_mode", "SPLIT")).upper()
    dir_mode = "DIR" if saved_dir_mode == "DIR" else "SPLIT"
    saved_bg_mode = str(recorder.config.get("bg_mode", "PAD")).upper()
    saved_on_top = bool(recorder.config.get("always_on_top", False))
    saved_hold_ms = int(recorder.config.get("state_hold_ms", 500))
    saved_lead_in = int(recorder.config.get("state_lead_in_frames", 0))
    saved_wait_btn = bool(recorder.config.get("wait_for_input", True))

    editor = ChartEditor()
    editor.dir_mode = dir_mode
    rhythm = RhythmTrainer(
        bg_mode=saved_bg_mode,
        always_on_top=saved_on_top,
        state_hold_ms=saved_hold_ms,
        state_lead_in_frames=saved_lead_in,
        wait_for_input=saved_wait_btn,
    )
    rhythm.dir_mode = dir_mode
    if saved_on_top:
        _set_window_topmost(True)

    digit_overlay = DigitTrainerOverlay()
    inputs = LiveInputTracker(recorder.config)
    mode = "EDITOR"

    dir_btn_label = "Dir: L/D/R/U" if dir_mode == "SPLIT" else "Dir: Stick"

    top_buttons = [
        UIButton(pygame.Rect(8, 12, 58, 38), "Editor", "mode_editor", active=True),
        UIButton(pygame.Rect(71, 12, 48, 38), "Play", "mode_play"),
        UIButton(pygame.Rect(124, 12, 72, 38), "Track: P1", "toggle_player", active_color=(60, 120, 210), active=True),
        UIButton(pygame.Rect(201, 12, 96, 38), dir_btn_label, "toggle_dir_mode", color=(58, 72, 96), active_color=(98, 74, 135), active=(dir_mode == "SPLIT")),
        UIButton(pygame.Rect(302, 12, 66, 38), "REC F9", "rec_start", color=(145, 42, 48), active_color=(220, 48, 56)),
        UIButton(pygame.Rect(373, 12, 76, 38), "STOP F10", "rec_stop", color=(70, 74, 88)),
        UIButton(pygame.Rect(454, 12, 72, 38), "Calibrate", "calibrate"),
        UIButton(pygame.Rect(531, 12, 56, 38), "Digits", "train_digits", color=(58, 92, 68)),
        UIButton(pygame.Rect(592, 12, 60, 38), "Trim 0f", "trim"),
        UIButton(pygame.Rect(657, 12, 48, 38), "Load", "load"),
        UIButton(pygame.Rect(710, 12, 48, 38), "Save", "save"),
        UIButton(pygame.Rect(763, 12, 48, 38), "Copy", "copy_code", color=(52, 86, 110)),
        UIButton(pygame.Rect(816, 12, 52, 38), "Paste", "paste_code", color=(52, 86, 110)),
        UIButton(pygame.Rect(873, 12, 58, 38), "Sample", "sample"),
    ]

    def _apply_new_chart(new_chart: ComboChart, record_undo: bool = True) -> None:
        nonlocal chart
        if record_undo:
            undo.push(chart)
        chart = new_chart
        editor.clear_selection()
        editor.scroll_frame = 0.0
        rhythm.clear_saved_state()
        rhythm.clear_ghosts()
        rhythm.reset(start_immediately=False, use_saved_state=False, chart=chart)

    running = True
    while running:
        while not incoming_charts.empty():
            _apply_new_chart(incoming_charts.get_nowait(), record_undo=True)

        while not hotkey_queue.empty():
            hk = hotkey_queue.get_nowait()
            if digit_overlay.active:
                continue
            if hk == "play_toggle":
                if mode != "PLAY":
                    editor.gap_input_focused = False
                    editor._set_cursor("arrow")
                    mode = "PLAY"
                    inputs.refresh_joystick()
                    rhythm.reset(start_immediately=True, use_saved_state=True, chart=chart)
                else:
                    rhythm.reset(start_immediately=not rhythm.playing, use_saved_state=True, chart=chart)
            elif hk == "play_restart":
                if recorder.is_recording:
                    recorder.reset_recording()
                else:
                    editor.gap_input_focused = False
                    editor._set_cursor("arrow")
                    mode = "PLAY"
                    inputs.refresh_joystick()
                    rhythm.reset(start_immediately=True, use_saved_state=True, chart=chart)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            if digit_overlay.active:
                msg = digit_overlay.handle_event(event, recorder)
                if msg:
                    recorder.last_status = msg
                continue

            if event.type == pygame.DROPFILE:
                if event.file.lower().endswith(".json"):
                    try:
                        _apply_new_chart(ComboChart.load_json(event.file), record_undo=True)
                        recorder.last_status = f"Dropped: {chart.name}"
                    except Exception as exc:
                        recorder.last_status = f"Drop failed: {exc}"
                continue

            editing_text = (
                (mode == "PLAY" and rhythm.lead_in_focused)
                or (mode == "EDITOR" and editor.gap_input_focused)
            )

            if event.type == pygame.KEYDOWN and (event.mod & pygame.KMOD_CTRL) and not editing_text:
                if event.key == pygame.K_c:
                    _copy_to_clipboard(chart.to_share_code())
                    recorder.last_status = "Copied AL2 share code!"
                    continue
                if event.key == pygame.K_v:
                    try:
                        _apply_new_chart(ComboChart.from_share_code(_paste_from_clipboard()), record_undo=True)
                        recorder.last_status = f"Loaded shared: {chart.name}"
                    except Exception:
                        recorder.last_status = "Clipboard has no valid AL2/AL1/JSON."
                    continue
                if mode == "EDITOR" and event.key == pygame.K_z:
                    if editor.drag_kind is not None:
                        editor._cancel_drag(chart)
                    if event.mod & pygame.KMOD_SHIFT:
                        recorder.last_status = undo.redo(chart)
                    else:
                        recorder.last_status = undo.undo(chart)
                    editor.clear_selection()
                    continue
                if mode == "EDITOR" and event.key == pygame.K_y:
                    if editor.drag_kind is not None:
                        editor._cancel_drag(chart)
                    recorder.last_status = undo.redo(chart)
                    editor.clear_selection()
                    continue

            if (
                event.type == pygame.KEYDOWN
                and event.key == pygame.K_r
                and recorder.is_recording
                and not editing_text
                and not rhythm.is_binding
            ):
                recorder.reset_recording()
                continue

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and event.pos[1] <= TOP_BAR_H:
                if rhythm.lead_in_focused:
                    recorder.last_status = rhythm.commit_lead_in(recorder.config)
                if editor.gap_input_focused:
                    msg = editor.commit_gap_input(chart, undo)
                    if msg:
                        recorder.last_status = msg
                for btn in top_buttons:
                    if btn.rect.collidepoint(event.pos):
                        act = btn.action
                        if act == "mode_editor":
                            rhythm.lead_in_focused = False
                            mode = "EDITOR"
                            rhythm.playing = False
                        elif act == "mode_play":
                            editor.gap_input_focused = False
                            editor._set_cursor("arrow")
                            mode = "PLAY"
                            inputs.refresh_joystick()
                            rhythm.reset(start_immediately=False, use_saved_state=True, chart=chart)
                        elif act == "toggle_player":
                            nxt = "P2" if recorder.player == "P1" else "P1"
                            recorder.set_player(nxt)
                            btn.label = f"Track: {nxt}"
                        elif act == "toggle_dir_mode":
                            dir_mode = "DIR" if dir_mode == "SPLIT" else "SPLIT"
                            editor.dir_mode = dir_mode
                            rhythm.dir_mode = dir_mode
                            editor.clear_selection()
                            rhythm.reset(start_immediately=False, use_saved_state=True, chart=chart)
                            btn.label = "Dir: L/D/R/U" if dir_mode == "SPLIT" else "Dir: Stick"
                            btn.active = dir_mode == "SPLIT"
                            recorder.config["dir_mode"] = dir_mode
                            save_config(recorder.config)
                            recorder.last_status = f"Layout: {btn.label}"
                        elif act == "rec_start":
                            recorder.start_recording()
                        elif act == "rec_stop":
                            recorder.stop_recording()
                        elif act == "calibrate":
                            recorder.calibrate_roi()
                        elif act == "train_digits":
                            editor._set_cursor("arrow")
                            recorder.last_status = digit_overlay.open(recorder)
                        elif act == "trim":
                            pre = _snapshot_chart(chart)
                            chart.trim_leading_gap()
                            if _snapshot_chart(chart) != pre:
                                undo.push_snapshot(pre)
                                editor.clear_selection()
                                recorder.last_status = "Trimmed leading gap to 0f."
                            else:
                                recorder.last_status = "Already starts at 0f."
                        elif act == "load":
                            path = _file_dialog(save=False)
                            if path:
                                try:
                                    _apply_new_chart(ComboChart.load_json(path), record_undo=True)
                                    recorder.last_status = f"Loaded: {chart.name}"
                                except Exception as exc:
                                    recorder.last_status = f"Load failed: {exc}"
                        elif act == "save":
                            path = _file_dialog(save=True)
                            if path:
                                try:
                                    chart.save_json(path)
                                    recorder.last_status = f"Saved: {path}"
                                except Exception as exc:
                                    recorder.last_status = f"Save failed: {exc}"
                        elif act == "copy_code":
                            _copy_to_clipboard(chart.to_share_code())
                            recorder.last_status = "Copied AL2 share code!"
                        elif act == "paste_code":
                            try:
                                _apply_new_chart(ComboChart.from_share_code(_paste_from_clipboard()), record_undo=True)
                                recorder.last_status = f"Loaded shared: {chart.name}"
                            except Exception:
                                recorder.last_status = "Clipboard has no valid AL2/AL1/JSON."
                        elif act == "sample":
                            _apply_new_chart(make_sample_chart(), record_undo=True)
                            recorder.last_status = "Loaded sample combo."
                continue

            if mode == "EDITOR":
                msg = editor.handle_event(event, chart, undo)
                if msg:
                    recorder.last_status = msg
            else:
                msg = rhythm.handle_event(event, inputs, recorder.config, chart)
                if msg:
                    recorder.last_status = msg

        if not digit_overlay.active:
            if mode == "PLAY":
                msg = rhythm.update(chart, inputs, recording=recorder.is_recording)
                if msg:
                    recorder.last_status = msg
                if recorder.is_recording and inputs.reset_just_pressed and not rhythm.is_binding:
                    recorder.reset_recording()
            elif recorder.is_recording:
                inputs.poll(bg_mode=rhythm.bg_mode)
                if rhythm._reset_ignore_until_release and not inputs.curr_reset_held:
                    rhythm._reset_ignore_until_release = False
                if inputs.reset_just_pressed and not rhythm.is_binding:
                    recorder.reset_recording()

        screen.fill(BG_COLOR)

        pygame.draw.rect(screen, PANEL_COLOR, (0, 0, WIN_W, TOP_BAR_H))
        pygame.draw.line(screen, BORDER_COLOR, (0, TOP_BAR_H), (WIN_W, TOP_BAR_H), 2)

        top_buttons[0].active = mode == "EDITOR"
        top_buttons[1].active = mode == "PLAY"
        top_buttons[4].active = recorder.is_recording

        mouse = pygame.mouse.get_pos()
        for btn in top_buttons:
            btn.draw(screen, small_font, btn.rect.collidepoint(mouse))

        status = (
            f"REC {recorder.player} ({recorder.captured_rows} rows) [F8/RS clr]"
            if recorder.is_recording
            else recorder.last_status
        )
        s_col = (255, 95, 95) if recorder.is_recording else MUTED_TEXT
        stxt = small_font.render(status[:42], True, s_col)
        screen.blit(stxt, (942, 22))

        if mode == "EDITOR":
            editor.draw(
                screen, chart, undo, font, small_font, tiny_font,
                saved_state_frame=rhythm.saved_state_frame,
            )
        else:
            rhythm.draw(screen, chart, inputs, font, big_font, small_font, tiny_font)

        if digit_overlay.active:
            digit_overlay.draw(screen, recorder, font, big_font, small_font)

        pygame.display.flip()
        clock.tick(60)

    recorder.stop_recording()
    recorder.stop_global_hotkeys()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()