from __future__ import annotations

import base64
import json
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

DIR_LANES: Tuple[str, ...] = ("L", "D", "R", "U")
BUTTON_ORDER: Tuple[str, ...] = ("A", "B", "C", "S")
LANE_ORDER: Tuple[str, ...] = DIR_LANES + BUTTON_ORDER
LANE_INDEX: Dict[str, int] = {lane: i for i, lane in enumerate(LANE_ORDER)}

SHARE_PREFIX_V2 = "AL2:"
SHARE_CODE_RE = re.compile(r"AL[12]:[A-Za-z0-9_-]+")

NUMPAD_TO_DIR_LANES: Dict[int, Tuple[str, ...]] = {
    1: ("L", "D"),
    2: ("D",),
    3: ("D", "R"),
    4: ("L",),
    5: (),
    6: ("R",),
    7: ("L", "U"),
    8: ("U",),
    9: ("R", "U"),
}

DIR_LANE_TO_NUMPAD: Dict[str, int] = {"L": 4, "D": 2, "R": 6, "U": 8}


def dir_lanes_to_numpad(lanes: Set[str]) -> int:
    """Convert active L/D/R/U set into numpad notation 1..9 (SOCD neutral on opposites)."""
    dx = (1 if "R" in lanes else 0) - (1 if "L" in lanes else 0)
    dy = (1 if "U" in lanes else 0) - (1 if "D" in lanes else 0)
    return 5 + dx + dy * 3


@dataclass
class ComboNote:
    start_frame: int
    duration: int
    lane: str  # One of: "L", "D", "R", "U", "A", "B", "C", "S"
    anchor: bool = False

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.duration

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "start_frame": int(self.start_frame),
            "duration": max(1, int(self.duration)),
            "lane": self.lane,
        }
        if self.anchor and self.lane in BUTTON_ORDER:
            d["anchor"] = True
        return d


@dataclass(frozen=True)
class MotionPattern:
    kind: str         # "QCF" or "QCB"
    notation: str     # "236" or "214"
    horiz_lane: str   # "R" or "L"
    b0_start: int     # Down (2) block
    b0_end: int
    b1_start: int     # Diagonal (3 or 1) block
    b1_end: int
    b2_start: int     # Forward/Back (6 or 4) block
    b2_end: int
    d_note_start: int # Underlying D lane hold start/end
    d_note_end: int
    h_note_start: int # Underlying R/L lane hold start/end
    h_note_end: int


def _subtract_interval(
    notes: List[ComboNote], rem_start: int, rem_end: int
) -> List[ComboNote]:
    """Remove [rem_start, rem_end) from a list of same-lane notes, splitting as needed."""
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


@dataclass
class ComboChart:
    name: str = "Untitled Combo"
    fps: int = 60
    player: str = "P1"
    notes: List[ComboNote] = field(default_factory=list)

    def sort_notes(self) -> None:
        self.notes.sort(key=lambda n: (n.start_frame, LANE_INDEX.get(n.lane, 99), n.duration))

    def merge_contiguous(self) -> None:
        """Merge touching or overlapping notes within the same lane, preserving distinct anchor starts."""
        by_lane: Dict[str, List[ComboNote]] = {ln: [] for ln in LANE_ORDER}
        for n in self.notes:
            if n.lane in by_lane:
                is_anc = bool(n.anchor) and (n.lane in BUTTON_ORDER)
                by_lane[n.lane].append(
                    ComboNote(max(0, int(n.start_frame)), max(1, int(n.duration)), n.lane, is_anc)
                )

        merged: List[ComboNote] = []
        for ln in LANE_ORDER:
            items = by_lane[ln]
            if not items:
                continue
            items.sort(key=lambda x: (x.start_frame, x.duration))
            curr = ComboNote(items[0].start_frame, items[0].duration, ln, items[0].anchor)
            for nxt in items[1:]:
                if nxt.start_frame == curr.start_frame:
                    new_end = max(curr.end_frame, nxt.end_frame)
                    curr.duration = new_end - curr.start_frame
                    curr.anchor = curr.anchor or nxt.anchor
                elif nxt.start_frame <= curr.end_frame and not nxt.anchor:
                    new_end = max(curr.end_frame, nxt.end_frame)
                    curr.duration = new_end - curr.start_frame
                else:
                    if nxt.anchor and nxt.start_frame < curr.end_frame:
                        curr.duration = max(1, nxt.start_frame - curr.start_frame)
                    merged.append(curr)
                    curr = ComboNote(nxt.start_frame, nxt.duration, ln, nxt.anchor)
            merged.append(curr)

        self.notes = merged
        self.sort_notes()

    def trim_leading_gap(self) -> None:
        """Shift all notes so the earliest note starts at frame 0."""
        if not self.notes:
            return
        offset = min(n.start_frame for n in self.notes)
        if offset > 0:
            for n in self.notes:
                n.start_frame -= offset
        self.sort_notes()

    def total_frames(self) -> int:
        if not self.notes:
            return 60
        return max(n.end_frame for n in self.notes)

    def build_dir_blocks(self) -> List[Dict[str, int]]:
        """Project L/D/R/U notes into merged numpad 1..9 blocks for DIR/Stick view."""
        dir_notes = [n for n in self.notes if n.lane in DIR_LANES]
        if not dir_notes:
            return []

        bounds = sorted({t for n in dir_notes for t in (n.start_frame, n.end_frame)})
        blocks: List[Dict[str, int]] = []
        for i in range(len(bounds) - 1):
            t0, t1 = bounds[i], bounds[i + 1]
            if t1 <= t0:
                continue
            active = {n.lane for n in dir_notes if n.start_frame <= t0 and n.end_frame >= t1}
            numpad = dir_lanes_to_numpad(active)
            if numpad == 5:
                continue
            if blocks and blocks[-1]["direction"] == numpad and blocks[-1]["end_frame"] == t0:
                blocks[-1]["end_frame"] = t1
                blocks[-1]["duration"] = t1 - blocks[-1]["start_frame"]
            else:
                blocks.append(
                    {
                        "start_frame": t0,
                        "end_frame": t1,
                        "duration": t1 - t0,
                        "direction": numpad,
                    }
                )
        return blocks

    def detect_quarter_circles(
        self, max_gap: int = 4, max_diag_hold: int = 16, max_roll_span: int = 18
    ) -> List[MotionPattern]:
        """Detect 236 (QCF) and 214 (QCB) sequences from projected directional blocks."""
        blocks = self.build_dir_blocks()
        if len(blocks) < 3:
            return []

        d_notes = [n for n in self.notes if n.lane == "D"]
        h_notes_map = {
            "R": [n for n in self.notes if n.lane == "R"],
            "L": [n for n in self.notes if n.lane == "L"],
        }

        patterns: List[MotionPattern] = []
        i = 0
        while i <= len(blocks) - 3:
            b0, b1, b2 = blocks[i], blocks[i + 1], blocks[i + 2]
            seq = (b0["direction"], b1["direction"], b2["direction"])

            meta = None
            if seq == (2, 3, 6):
                meta = ("QCF", "236", "R")
            elif seq == (2, 1, 4):
                meta = ("QCB", "214", "L")

            if meta is not None:
                gap01 = b1["start_frame"] - b0["end_frame"]
                gap12 = b2["start_frame"] - b1["end_frame"]
                diag_dur = b1["end_frame"] - b1["start_frame"]
                roll_span = b2["start_frame"] - b1["start_frame"]

                if (
                    gap01 <= max_gap
                    and gap12 <= max_gap
                    and diag_dur <= max_diag_hold
                    and roll_span <= max_roll_span
                ):
                    kind, notation, horiz_lane = meta

                    # Resolve underlying D and R/L ComboNote spans for Split-mode visuals
                    d_hit = next(
                        (n for n in d_notes if n.start_frame < b0["end_frame"] and n.end_frame > b0["start_frame"]),
                        None,
                    )
                    h_hit = next(
                        (n for n in h_notes_map[horiz_lane] if n.start_frame <= b2["start_frame"] < n.end_frame),
                        None,
                    )

                    d_start = d_hit.start_frame if d_hit else b0["start_frame"]
                    d_end = d_hit.end_frame if d_hit else b1["end_frame"]
                    h_start = h_hit.start_frame if h_hit else b1["start_frame"]
                    h_end = h_hit.end_frame if h_hit else b2["end_frame"]

                    patterns.append(
                        MotionPattern(
                            kind=kind,
                            notation=notation,
                            horiz_lane=horiz_lane,
                            b0_start=b0["start_frame"],
                            b0_end=b0["end_frame"],
                            b1_start=b1["start_frame"],
                            b1_end=b1["end_frame"],
                            b2_start=b2["start_frame"],
                            b2_end=b2["end_frame"],
                            d_note_start=d_start,
                            d_note_end=d_end,
                            h_note_start=h_start,
                            h_note_end=h_end,
                        )
                    )
                    i += 3
                    continue

            i += 1

        return patterns

    def build_idle_gaps(self) -> List[Tuple[int, int]]:
        """Return (gap_start, gap_end) spans where zero lanes are active."""
        if not self.notes:
            return []
        spans = sorted((n.start_frame, n.end_frame) for n in self.notes)
        merged_spans: List[Tuple[int, int]] = [spans[0]]
        for s, e in spans[1:]:
            ps, pe = merged_spans[-1]
            if s <= pe:
                merged_spans[-1] = (ps, max(pe, e))
            else:
                merged_spans.append((s, e))

        gaps: List[Tuple[int, int]] = []
        for i in range(1, len(merged_spans)):
            gs, ge = merged_spans[i - 1][1], merged_spans[i][0]
            if ge > gs:
                gaps.append((gs, ge))
        return gaps

    def build_button_gaps(self) -> List[Tuple[int, int]]:
        """Return (gap_start, gap_end) spans between button presses (A/B/C/S), ignoring directions."""
        btn_notes = [n for n in self.notes if n.lane in BUTTON_ORDER]
        if not btn_notes:
            return []
        spans = sorted((n.start_frame, n.end_frame) for n in btn_notes)
        merged_spans: List[Tuple[int, int]] = [spans[0]]
        for s, e in spans[1:]:
            ps, pe = merged_spans[-1]
            if s <= pe:
                merged_spans[-1] = (ps, max(pe, e))
            else:
                merged_spans.append((s, e))

        gaps: List[Tuple[int, int]] = []
        for i in range(1, len(merged_spans)):
            gs, ge = merged_spans[i - 1][1], merged_spans[i][0]
            if ge > gs:
                gaps.append((gs, ge))
        return gaps

    def replace_dir_span(
        self, old_start: int, old_end: int, new_start: int, new_end: int, new_dir: int
    ) -> None:
        """Edit or move a projected DIR block cleanly without mangling adjacent directions."""
        btn_notes = [n for n in self.notes if n.lane in BUTTON_ORDER]
        dir_by_lane: Dict[str, List[ComboNote]] = {ln: [] for ln in DIR_LANES}
        for n in self.notes:
            if n.lane in dir_by_lane:
                dir_by_lane[n.lane].append(n)

        if old_end > old_start:
            for ln in DIR_LANES:
                dir_by_lane[ln] = _subtract_interval(dir_by_lane[ln], old_start, old_end)

        new_start = max(0, int(new_start))
        new_end = max(new_start, int(new_end))
        if new_dir != 5 and new_end > new_start:
            for ln in DIR_LANES:
                dir_by_lane[ln] = _subtract_interval(dir_by_lane[ln], new_start, new_end)
            for ln in NUMPAD_TO_DIR_LANES.get(new_dir, ()):
                dir_by_lane[ln].append(ComboNote(new_start, new_end - new_start, ln))

        self.notes = btn_notes + [n for ln in DIR_LANES for n in dir_by_lane[ln]]
        self.merge_contiguous()

    def to_dict(self) -> Dict[str, Any]:
        self.merge_contiguous()
        return {
            "version": 2,
            "name": self.name,
            "fps": int(self.fps),
            "player": self.player,
            "notes": [n.to_dict() for n in self.notes],
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def _from_parsed_dict(cls, data: Dict[str, Any], default_name: str = "Untitled Combo") -> "ComboChart":
        notes: List[ComboNote] = []
        raw_notes = data.get("notes", [])
        for item in raw_notes:
            if not isinstance(item, dict):
                continue
            start = max(0, int(item.get("start_frame", 0)))
            dur = max(1, int(item.get("duration", 1)))
            if "lane" in item:
                lane = str(item["lane"]).upper()
                if lane in LANE_INDEX:
                    anc = bool(item.get("anchor", False)) and (lane in BUTTON_ORDER)
                    notes.append(ComboNote(start, dur, lane, anc))
            else:
                direction = int(item.get("direction", 5))
                for ln in NUMPAD_TO_DIR_LANES.get(direction, ()):
                    notes.append(ComboNote(start, dur, ln))
                for b in item.get("buttons", []):
                    if b in BUTTON_ORDER:
                        notes.append(ComboNote(start, dur, b))

        chart = cls(
            name=str(data.get("name", default_name)),
            fps=int(data.get("fps", 60)),
            player=str(data.get("player", "P1")),
            notes=notes,
        )
        chart.merge_contiguous()
        return chart

    @classmethod
    def load_json(cls, path: str | Path) -> "ComboChart":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls._from_parsed_dict(data, default_name=p.stem)

    def to_share_code(self) -> str:
        """Encode the chart into a compact single-line AL2: string for Discord."""
        self.merge_contiguous()
        compact = {
            "v": 2,
            "n": self.name,
            "f": int(self.fps),
            "p": self.player,
            "k": [
                [int(n.start_frame), max(1, int(n.duration)), n.lane, 1]
                if (n.anchor and n.lane in BUTTON_ORDER)
                else [int(n.start_frame), max(1, int(n.duration)), n.lane]
                for n in self.notes
            ],
        }
        raw = json.dumps(compact, separators=(",", ":")).encode("utf-8")
        compressed = zlib.compress(raw, level=9)
        token = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
        return f"{SHARE_PREFIX_V2}{token}"

    @classmethod
    def from_share_code(cls, text: str) -> "ComboChart":
        """Decode an AL2:/AL1: share code (even inside a Discord message) or raw JSON."""
        text = text.strip()
        match = SHARE_CODE_RE.search(text)
        if match:
            code = match.group(0)
            prefix, token = code[:4], code[4:]
            pad = "=" * (-len(token) % 4)
            raw = zlib.decompress(base64.urlsafe_b64decode(token + pad))
            data = json.loads(raw.decode("utf-8"))
            notes: List[ComboNote] = []

            if prefix == "AL2:":
                for row in data.get("k", []):
                    lane = str(row[2]).upper()
                    if lane in LANE_INDEX:
                        anc = (len(row) > 3 and bool(row[3])) and (lane in BUTTON_ORDER)
                        notes.append(ComboNote(max(0, int(row[0])), max(1, int(row[1])), lane, anc))
            else:
                for row in data.get("k", []):
                    start = max(0, int(row[0]))
                    dur = max(1, int(row[1]))
                    direction = int(row[2])
                    for ln in NUMPAD_TO_DIR_LANES.get(direction, ()):
                        notes.append(ComboNote(start, dur, ln))
                    for ch in str(row[3]):
                        if ch in BUTTON_ORDER:
                            notes.append(ComboNote(start, dur, ch))

            chart = cls(
                name=str(data.get("n", "Shared Combo")),
                fps=int(data.get("f", 60)),
                player=str(data.get("p", "P1")),
                notes=notes,
            )
            chart.merge_contiguous()
            return chart

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        data = json.loads(cleaned)
        return cls._from_parsed_dict(data, default_name="Pasted Combo")

    @classmethod
    def from_raw_rows(
        cls,
        raw_rows: List[Dict[str, Any]],
        name: str = "Captured Combo",
        player: str = "P1",
        fps: int = 60,
    ) -> "ComboChart":
        """Convert chronological input-history rows into merged per-lane holds."""
        notes: List[ComboNote] = []
        current_frame = 0
        for row in raw_rows:
            frames = max(1, int(row.get("frames", 1)))
            direction = int(row.get("direction", 5))
            for ln in NUMPAD_TO_DIR_LANES.get(direction, ()):
                notes.append(ComboNote(current_frame, frames, ln))
            for b in row.get("buttons", []):
                if b in BUTTON_ORDER:
                    notes.append(ComboNote(current_frame, frames, b))
            current_frame += frames

        chart = cls(name=name, fps=fps, player=player, notes=notes)
        chart.merge_contiguous()
        chart.trim_leading_gap()
        return chart


def make_sample_chart() -> ComboChart:
    """Demonstrates merged holds plus both QCB (214) and QCF (236) motion links."""
    raw = [
        {"direction": 6, "buttons": [], "frames": 2},
        {"direction": 9, "buttons": [], "frames": 16},
        {"direction": 9, "buttons": ["S"], "frames": 10},
        {"direction": 9, "buttons": [], "frames": 4},
        {"direction": 8, "buttons": [], "frames": 4},
        {"direction": 5, "buttons": [], "frames": 22},
        # Quarter-circle back (214 + B)
        {"direction": 2, "buttons": [], "frames": 5},
        {"direction": 1, "buttons": [], "frames": 2},
        {"direction": 4, "buttons": [], "frames": 2},
        {"direction": 4, "buttons": ["B"], "frames": 3},
        {"direction": 5, "buttons": ["B"], "frames": 2},
        {"direction": 5, "buttons": [], "frames": 24},
        # Quarter-circle forward (236 + A)
        {"direction": 2, "buttons": [], "frames": 4},
        {"direction": 3, "buttons": [], "frames": 3},
        {"direction": 6, "buttons": [], "frames": 2},
        {"direction": 6, "buttons": ["A"], "frames": 4},
    ]
    return ComboChart.from_raw_rows(raw, name="Sample Merge & QC Demo", player="P1")