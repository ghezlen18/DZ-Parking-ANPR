"""Algerian license plate normalization, grammar validation (01-58), and multi-frame voting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
from typing import Dict, Iterable, Optional, Tuple


# Common OCR letter-to-digit confusions on numeric-only Algerian plates
OCR_CHAR_MAP = str.maketrans({
    "O": "0", "o": "0", "D": "0", "Q": "0",
    "I": "1", "l": "1", "|": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "G": "6", "b": "6",
    "B": "8",
})

DZ_PLATE_RE = re.compile(r"^(?P<serial>\d{5,6})(?P<vtype>[1-9])(?P<year>\d{2})(?P<wilaya>\d{2})$")


@dataclass(frozen=True)
class DZPlate:
    raw: str
    serial: str
    vehicle_type: str
    year: str
    wilaya: str

    @property
    def formatted(self) -> str:
        return f"{self.serial}-{self.vehicle_type}{self.year}-{self.wilaya}"


def clean_plate_digits(text: str) -> str:
    """Normalize common OCR confusions and strip everything except digits 0-9."""
    normalized = text.strip().translate(OCR_CHAR_MAP)
    return re.sub(r"\D+", "", normalized)


def parse_dz_plate(text: str) -> Optional[DZPlate]:
    """Validate and parse a standard 10- or 11-digit Algerian license plate (wilaya 01-58)."""
    digits = clean_plate_digits(text)
    m = DZ_PLATE_RE.match(digits)
    if not m:
        return None
    wilaya_num = int(m.group("wilaya"))
    if not (1 <= wilaya_num <= 58):
        return None
    return DZPlate(
        raw=digits,
        serial=m.group("serial"),
        vehicle_type=m.group("vtype"),
        year=m.group("year"),
        wilaya=m.group("wilaya"),
    )


def vote_track_plates(
    frame_reads: Iterable[Tuple[str, float]],
    min_votes: int = 2,
) -> Optional[Tuple[DZPlate, float]]:
    """Aggregate multiple OCR reads from a vehicle track into one consensus Algerian plate.

    Prefers valid Algerian-format strings weighted by OCR confidence, with per-position
    digit voting across reads sharing the winning plate length.
    """
    valid_by_length: Dict[int, list[Tuple[str, float]]] = defaultdict(list)
    for raw_text, conf in frame_reads:
        if conf <= 0:
            continue
        parsed = parse_dz_plate(raw_text)
        if parsed is not None:
            valid_by_length[len(parsed.raw)].append((parsed.raw, float(conf)))

    if not valid_by_length:
        return None

    # Pick length bucket with highest total confidence
    best_len = max(
        valid_by_length.keys(),
        key=lambda k: sum(c for _, c in valid_by_length[k]),
    )
    reads = valid_by_length[best_len]
    if len(reads) < min_votes:
        return None

    voted_chars = []
    pos_confidences = []
    for pos in range(best_len):
        tally: Dict[str, float] = defaultdict(float)
        total_w = 0.0
        for digits, conf in reads:
            tally[digits[pos]] += conf
            total_w += conf
        best_char, best_w = max(tally.items(), key=lambda kv: kv[1])
        voted_chars.append(best_char)
        pos_confidences.append(best_w / total_w if total_w > 0 else 0.0)

    consensus = parse_dz_plate("".join(voted_chars))
    if consensus is None:
        return None

    mean_conf = sum(pos_confidences) / len(pos_confidences)
    return consensus, round(mean_conf, 4)
