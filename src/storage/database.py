"""SQLite storage for authorized vehicles, gate entry/exit logs, and guard review alerts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from src.postprocess.dz_plate_validator import clean_plate_digits, parse_dz_plate


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def levenshtein_distance(a: str, b: str) -> int:
    """Compute edit distance between two plate digit strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


@dataclass(frozen=True)
class WhitelistMatch:
    status: str  # "authorized" | "fuzzy_review" | "unauthorized"
    matched_plate: Optional[str] = None
    owner_name: Optional[str] = None
    distance: Optional[int] = None


class ParkingDatabase:
    """Thread-safe SQLite store implementing the 3 tables described in docs/GUIDE.md."""

    def __init__(self, db_path: str | Path = "data/parking_anpr.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS authorized_vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT NOT NULL UNIQUE,
                    raw_digits TEXT NOT NULL UNIQUE,
                    owner_name TEXT NOT NULL,
                    vehicle_description TEXT NOT NULL DEFAULT '',
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS gate_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    authorized INTEGER NOT NULL DEFAULT 0,
                    matched_plate TEXT,
                    match_distance INTEGER,
                    shadow_mode INTEGER NOT NULL DEFAULT 1,
                    latency_ms INTEGER NOT NULL DEFAULT 0,
                    snapshot_path TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS guard_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    raw_plate TEXT NOT NULL,
                    suggested_plate TEXT,
                    reason TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    snapshot_path TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    resolved_plate TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ── Authorized Vehicles (Whitelist) ─────────────────────────────────────────

    def add_authorized_vehicle(
        self,
        plate_number: str,
        owner_name: str,
        vehicle_description: str = "",
        active: bool = True,
    ) -> Dict[str, Any]:
        parsed = parse_dz_plate(plate_number)
        formatted = parsed.formatted if parsed else plate_number.strip().upper()
        raw_digits = parsed.raw if parsed else clean_plate_digits(plate_number)
        if not raw_digits:
            raise ValueError("Plate number must contain digits")

        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO authorized_vehicles (
                    plate_number, raw_digits, owner_name, vehicle_description, active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(raw_digits) DO UPDATE SET
                    plate_number = excluded.plate_number,
                    owner_name = excluded.owner_name,
                    vehicle_description = excluded.vehicle_description,
                    active = excluded.active
                """,
                (formatted, raw_digits, owner_name.strip(), vehicle_description.strip(), int(active), now),
            )
            self._conn.commit()
            row = cur.execute(
                "SELECT * FROM authorized_vehicles WHERE raw_digits = ?",
                (raw_digits,),
            ).fetchone()
            return dict(row)

    def list_authorized_vehicles(self, active_only: bool = False) -> List[Dict[str, Any]]:
        query = "SELECT * FROM authorized_vehicles"
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY id DESC"
        with self._lock:
            rows = self._conn.execute(query).fetchall()
            return [dict(r) for r in rows]

    def remove_authorized_vehicle(self, vehicle_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM authorized_vehicles WHERE id = ?", (vehicle_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def check_whitelist(
        self,
        plate_text: str,
        max_fuzzy_distance: int = 1,
    ) -> WhitelistMatch:
        """Check exact or near-exact (fuzzy review) match against active authorized plates."""
        target_digits = clean_plate_digits(plate_text)
        if not target_digits:
            return WhitelistMatch(status="unauthorized")

        vehicles = self.list_authorized_vehicles(active_only=True)
        best_fuzzy: Optional[WhitelistMatch] = None

        for v in vehicles:
            cand = v["raw_digits"]
            if cand == target_digits:
                return WhitelistMatch(
                    status="authorized",
                    matched_plate=v["plate_number"],
                    owner_name=v["owner_name"],
                    distance=0,
                )
            if max_fuzzy_distance > 0 and abs(len(cand) - len(target_digits)) <= max_fuzzy_distance:
                dist = levenshtein_distance(target_digits, cand)
                if 1 <= dist <= max_fuzzy_distance:
                    if best_fuzzy is None or (best_fuzzy.distance is not None and dist < best_fuzzy.distance):
                        best_fuzzy = WhitelistMatch(
                            status="fuzzy_review",
                            matched_plate=v["plate_number"],
                            owner_name=v["owner_name"],
                            distance=dist,
                        )

        return best_fuzzy if best_fuzzy is not None else WhitelistMatch(status="unauthorized")

    # ── Gate Events ─────────────────────────────────────────────────────────────

    def log_gate_event(
        self,
        plate_number: str,
        camera_id: str,
        direction: str,
        confidence: float,
        authorized: bool,
        matched_plate: Optional[str] = None,
        match_distance: Optional[int] = None,
        shadow_mode: bool = True,
        latency_ms: int = 0,
        snapshot_path: str = "",
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = timestamp or _utc_now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO gate_events (
                    plate_number, camera_id, direction, confidence, authorized,
                    matched_plate, match_distance, shadow_mode, latency_ms,
                    snapshot_path, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plate_number,
                    camera_id,
                    direction,
                    round(float(confidence), 4),
                    int(authorized),
                    matched_plate,
                    match_distance,
                    int(shadow_mode),
                    int(latency_ms),
                    snapshot_path,
                    ts,
                ),
            )
            event_id = cur.lastrowid
            self._conn.commit()
            row = cur.execute("SELECT * FROM gate_events WHERE id = ?", (event_id,)).fetchone()
            return dict(row)

    def list_gate_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM gate_events ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Guard Alerts ────────────────────────────────────────────────────────────

    def create_guard_alert(
        self,
        raw_plate: str,
        reason: str,
        camera_id: str,
        direction: str,
        confidence: float,
        suggested_plate: Optional[str] = None,
        snapshot_path: str = "",
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO guard_alerts (
                    raw_plate, suggested_plate, reason, camera_id, direction,
                    confidence, snapshot_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    raw_plate,
                    suggested_plate,
                    reason,
                    camera_id,
                    direction,
                    round(float(confidence), 4),
                    snapshot_path,
                    now,
                ),
            )
            alert_id = cur.lastrowid
            self._conn.commit()
            row = cur.execute("SELECT * FROM guard_alerts WHERE id = ?", (alert_id,)).fetchone()
            return dict(row)

    def list_guard_alerts(self, status: Optional[str] = "pending", limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM guard_alerts WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM guard_alerts ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def confirm_guard_alert(
        self,
        alert_id: int,
        resolved_plate: Optional[str] = None,
        shadow_mode: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Mark alert confirmed by the security guard and log the approved gate event."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM guard_alerts WHERE id = ?", (alert_id,)).fetchone()
            if row is None:
                return None
            alert = dict(row)

        chosen = (resolved_plate or alert.get("suggested_plate") or alert.get("raw_plate") or "").strip()
        parsed = parse_dz_plate(chosen)
        final_plate = parsed.formatted if parsed else chosen
        match = self.check_whitelist(final_plate, max_fuzzy_distance=0)

        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                UPDATE guard_alerts
                SET status = 'confirmed', resolved_plate = ?, resolved_at = ?
                WHERE id = ?
                """,
                (final_plate, now, alert_id),
            )
            self._conn.commit()

        event = self.log_gate_event(
            plate_number=final_plate,
            camera_id=alert["camera_id"],
            direction=alert["direction"],
            confidence=alert["confidence"],
            authorized=(match.status == "authorized"),
            matched_plate=match.matched_plate,
            match_distance=match.distance,
            shadow_mode=shadow_mode,
            snapshot_path=alert["snapshot_path"],
        )
        return {"alert_id": alert_id, "resolved_plate": final_plate, "gate_event": event}

    def dismiss_guard_alert(self, alert_id: int) -> bool:
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE guard_alerts SET status = 'dismissed', resolved_at = ? WHERE id = ?",
                (now, alert_id),
            )
            self._conn.commit()
            return cur.rowcount > 0
