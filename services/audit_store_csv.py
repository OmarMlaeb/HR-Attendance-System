# services/audit_store_csv.py
#
# Logs security / AI events (unknown faces, spoof attempts, etc.)
# Saves snapshots locally.
#
# CSV columns:
# timestamp, event_type, employee_no, confidence, snapshot_path

import csv
from datetime import datetime
from pathlib import Path
import cv2


class AuditStoreCSV:
    HEADER = [
        "timestamp",
        "event_type",
        "employee_no",
        "confidence",
        "snapshot_path",
    ]

    def __init__(self, csv_path="data/audit.csv", snapshot_dir="data/snapshots"):
        self.csv_path = Path(csv_path)
        self.snapshot_dir = Path(snapshot_dir)

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self._ensure_file()

    def log_event(
        self,
        event_type: str,
        frame=None,
        employee_no: str = "",
        confidence: float = 0.0,
    ):
        now = datetime.now().isoformat(timespec="seconds")
        snapshot_path = ""

        if frame is not None:
            filename = f"{event_type}_{now.replace(':','-')}.jpg"
            snapshot_path = str(self.snapshot_dir / filename)
            cv2.imwrite(snapshot_path, frame)

        row = {
            "timestamp": now,
            "event_type": event_type,
            "employee_no": employee_no,
            "confidence": f"{confidence:.4f}",
            "snapshot_path": snapshot_path,
        }

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.HEADER)
            writer.writerow(row)

    def _ensure_file(self):
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.HEADER)
                writer.writeheader()