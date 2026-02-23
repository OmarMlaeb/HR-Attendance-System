# services/attendance_store_csv.py
#
# Local CSV “database” for attendance (offline).
#
# CSV columns:
# employee_no, date, check_in, check_out, status, confidence, updated_at
#
# Rules:
# - One row per employee per day
# - First recognition -> CHECK_IN
# - Second recognition (same day) -> CHECK_OUT
# - If already checked out -> ALREADY_DONE
# - Optional cooldown to prevent double scans (default 120 seconds)

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, date, time, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Tuple


@dataclass
class AttendanceRow:
    employee_no: str
    date: str                 # YYYY-MM-DD
    check_in: str             # ISO timestamp or ""
    check_out: str            # ISO timestamp or ""
    status: str               # ON_TIME / LATE / PRESENT / EARLY_LEAVE / etc.
    confidence: str           # best match confidence/score as string
    updated_at: str           # ISO timestamp


class AttendanceStoreCSV:
    HEADER = [
        "employee_no",
        "date",
        "check_in",
        "check_out",
        "status",
        "confidence",
        "updated_at",
    ]

    def __init__(
        self,
        csv_path: str | Path = Path("data/attendance.csv"),
        cooldown_seconds: int = 120,
        late_after: time = time(8, 15),  # 08:15
    ):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = int(cooldown_seconds)
        self.late_after = late_after
        self._ensure_file()

    # ---------- Public API ----------

    def list_all(self) -> List[AttendanceRow]:
        rows = self._read_all_rows()
        return [self._row_to_obj(r) for r in rows]

    def list_by_date(self, d: date) -> List[AttendanceRow]:
        day = d.isoformat()
        return [r for r in self.list_all() if r.date == day]

    def get_today(self, employee_no: str, d: Optional[date] = None) -> Optional[AttendanceRow]:
        employee_no = employee_no.strip()
        day = (d or date.today()).isoformat()
        for r in self.list_all():
            if r.employee_no == employee_no and r.date == day:
                return r
        return None

    def record_scan(
        self,
        employee_no: str,
        confidence: float,
        d: Optional[date] = None,
        now_dt: Optional[datetime] = None,
    ) -> Tuple[str, AttendanceRow]:
        """
        Main function: call this after successful recognition.

        Returns:
          (action, row)

        action in:
          - "CHECK_IN"
          - "CHECK_OUT"
          - "ALREADY_DONE"
          - "COOLDOWN"
        """
        employee_no = employee_no.strip()
        if not employee_no:
            raise ValueError("employee_no is required")

        d = d or date.today()
        now_dt = now_dt or datetime.now()

        rows = self._read_all_rows()
        idx = next((i for i, r in enumerate(rows)
                    if r["employee_no"] == employee_no and r["date"] == d.isoformat()), None)

        now_iso = now_dt.isoformat(timespec="seconds")
        conf_str = f"{confidence:.4f}"

        if idx is None:
            # First entry today -> check-in
            status = self._status_for_checkin(now_dt.time())
            new_row = {
                "employee_no": employee_no,
                "date": d.isoformat(),
                "check_in": now_iso,
                "check_out": "",
                "status": status,
                "confidence": conf_str,
                "updated_at": now_iso,
            }
            rows.append(new_row)
            self._write_all_rows(rows)
            return "CHECK_IN", self._row_to_obj(new_row)

        # Existing row for today
        row = rows[idx]

        # Cooldown: block repeated scans too quickly
        if self.cooldown_seconds > 0:
            last_ts = row.get("updated_at", "") or row.get("check_out", "") or row.get("check_in", "")
            if last_ts:
                try:
                    last_dt = datetime.fromisoformat(last_ts)
                    if (now_dt - last_dt) < timedelta(seconds=self.cooldown_seconds):
                        return "COOLDOWN", self._row_to_obj(row)
                except Exception:
                    pass  # ignore parse errors

        if row.get("check_in", "") and not row.get("check_out", ""):
            check_in_dt = datetime.fromisoformat(row["check_in"])
            if (now_dt - check_in_dt) < timedelta(seconds=30):
                return "COOLDOWN", self._row_to_obj(row)
            # Second entry -> check-out
            row["check_out"] = now_iso
            # If you want, you can compute EARLY_LEAVE here based on a configured time.
            row["status"] = row.get("status", "") or "PRESENT"
            row["confidence"] = conf_str
            row["updated_at"] = now_iso
            rows[idx] = row
            self._write_all_rows(rows)
            return "CHECK_OUT", self._row_to_obj(row)

        # Already checked out
        row["confidence"] = conf_str
        row["updated_at"] = now_iso
        rows[idx] = row
        self._write_all_rows(rows)
        return "ALREADY_DONE", self._row_to_obj(row)

    # ---------- Internals ----------

    def _status_for_checkin(self, t: time) -> str:
        # Minimal but HR-like:
        # - ON_TIME if <= late_after
        # - LATE otherwise
        if t <= self.late_after:
            return "ON_TIME"
        return "LATE"

    def _ensure_file(self) -> None:
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.HEADER)
                w.writeheader()

    def _read_all_rows(self) -> List[Dict[str, str]]:
        if not self.csv_path.exists():
            self._ensure_file()

        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            missing = [h for h in self.HEADER if h not in (r.fieldnames or [])]
            if missing:
                return self._migrate_and_read(r.fieldnames or [])
            return [dict(row) for row in r]

    def _migrate_and_read(self, existing_fields: List[str]) -> List[Dict[str, str]]:
        # Read existing rows
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            old_rows = [dict(row) for row in r]

        normalized: List[Dict[str, str]] = []
        for row in old_rows:
            new_row = {h: row.get(h, "") for h in self.HEADER}
            # Legacy mapping example: if old had "timestamp" etc. you can map here
            normalized.append(new_row)

        self._write_all_rows(normalized)
        return normalized

    def _write_all_rows(self, rows: List[Dict[str, str]]) -> None:
        tmp = self.csv_path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.HEADER)
            w.writeheader()
            for row in rows:
                w.writerow({h: row.get(h, "") for h in self.HEADER})
        tmp.replace(self.csv_path)

    def _row_to_obj(self, row: Dict[str, str]) -> AttendanceRow:
        return AttendanceRow(
            employee_no=row.get("employee_no", ""),
            date=row.get("date", ""),
            check_in=row.get("check_in", ""),
            check_out=row.get("check_out", ""),
            status=row.get("status", ""),
            confidence=row.get("confidence", ""),
            updated_at=row.get("updated_at", ""),
        )