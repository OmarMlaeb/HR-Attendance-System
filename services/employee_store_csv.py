# services/employee_store_csv.py
#
# Local CSV “database” for employees (offline).
# Stores InsightFace 512-d embeddings as JSON strings.
#
# CSV columns:
# employee_no, full_name, department, embedding_mean, embedding_samples, created_at, updated_at

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
from typing import List, Optional, Dict, Any

import numpy as np

# Allow very large CSV fields (needed for embedding_samples JSON)
csv.field_size_limit(min(50 * 1024 * 1024, sys.maxsize))  # 50MB cap

@dataclass
class Employee:
    employee_no: str
    full_name: str = ""
    department: str = ""
    embedding_mean: np.ndarray | None = None          # shape: (512,)
    embedding_samples: List[np.ndarray] | None = None # list of (512,)
    created_at: str = ""
    updated_at: str = ""


class EmployeeStoreCSV:
    HEADER = [
        "employee_no",
        "full_name",
        "department",
        "embedding_mean",
        "embedding_samples",
        "created_at",
        "updated_at",
    ]

    def __init__(self, csv_path: str | Path = Path("data/employees.csv")):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_file()

    # ---------- Public API ----------

    def list_all(self) -> List[Employee]:
        rows = self._read_all_rows()
        return [self._row_to_employee(r) for r in rows]

    def get_by_employee_no(self, employee_no: str) -> Optional[Employee]:
        employee_no = employee_no.strip()
        for emp in self.list_all():
            if emp.employee_no == employee_no:
                return emp
        return None

    def add_employee(
        self,
        employee_no: str,
        embedding_samples: List[np.ndarray],
        full_name: str = "",
        department: str = "",
        overwrite: bool = False,
    ) -> Employee:
        """
        Adds an employee with multiple embeddings (recommended).
        We store:
          - embedding_mean: mean vector (L2-normalized)
          - embedding_samples: list of vectors (as JSON)
        """
        employee_no = employee_no.strip()
        if not employee_no:
            raise ValueError("employee_no is required")

        if not embedding_samples:
            raise ValueError("embedding_samples cannot be empty")

        # Validate samples
        samples = [self._to_vec512(x) for x in embedding_samples]
        mean = self._l2_normalize(np.mean(np.stack(samples, axis=0), axis=0))

        now = datetime.now().isoformat(timespec="seconds")

        rows = self._read_all_rows()
        idx = next((i for i, r in enumerate(rows) if r["employee_no"] == employee_no), None)

        new_row = {
            "employee_no": employee_no,
            "full_name": full_name.strip(),
            "department": department.strip(),
            "embedding_mean": self._vec_to_json(mean),
            "embedding_samples": self._vecs_to_json(samples),
            "created_at": now if idx is None else rows[idx]["created_at"],
            "updated_at": now,
        }

        if idx is not None and not overwrite:
            raise ValueError(f"Employee {employee_no} already exists (set overwrite=True to replace).")

        if idx is None:
            rows.append(new_row)
        else:
            rows[idx] = new_row

        self._write_all_rows(rows)
        return self._row_to_employee(new_row)

    def update_profile(
        self,
        employee_no: str,
        full_name: Optional[str] = None,
        department: Optional[str] = None,
    ) -> Employee:
        employee_no = employee_no.strip()
        rows = self._read_all_rows()
        idx = next((i for i, r in enumerate(rows) if r["employee_no"] == employee_no), None)
        if idx is None:
            raise ValueError(f"Employee {employee_no} not found")

        if full_name is not None:
            rows[idx]["full_name"] = full_name.strip()
        if department is not None:
            rows[idx]["department"] = department.strip()

        rows[idx]["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self._write_all_rows(rows)
        return self._row_to_employee(rows[idx])

    def delete_employee(self, employee_no: str) -> bool:
        employee_no = employee_no.strip()
        rows = self._read_all_rows()
        new_rows = [r for r in rows if r["employee_no"] != employee_no]
        if len(new_rows) == len(rows):
            return False
        self._write_all_rows(new_rows)
        return True

    def exists(self, employee_no: str) -> bool:
        return self.get_by_employee_no(employee_no) is not None

    # ---------- Internals ----------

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
            # Ensure header compatibility
            missing = [h for h in self.HEADER if h not in (r.fieldnames or [])]
            if missing:
                # If file exists but is missing columns, rebuild safely
                # (Keeps existing known columns; fills missing as empty)
                return self._migrate_and_read(r.fieldnames or [])
            return [dict(row) for row in r]

    def _migrate_and_read(self, existing_fields: List[str]) -> List[Dict[str, str]]:
        # Read existing rows with whatever columns exist
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            old_rows = [dict(row) for row in r]

        # Normalize rows to the new header
        normalized: List[Dict[str, str]] = []
        for row in old_rows:
            new_row = {h: row.get(h, "") for h in self.HEADER}
            # If older file had "embedding" column, map it to embedding_mean
            if not new_row["embedding_mean"] and row.get("embedding"):
                new_row["embedding_mean"] = row.get("embedding", "")
            normalized.append(new_row)

        # Write back with new header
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

    def _row_to_employee(self, row: Dict[str, str]) -> Employee:
        mean = self._json_to_vec(row.get("embedding_mean", ""))
        samples = self._json_to_vecs(row.get("embedding_samples", ""))

        return Employee(
            employee_no=row.get("employee_no", ""),
            full_name=row.get("full_name", ""),
            department=row.get("department", ""),
            embedding_mean=mean,
            embedding_samples=samples,
            created_at=row.get("created_at", ""),
            updated_at=row.get("updated_at", ""),
        )

    # ---------- Vector helpers (512-d embeddings) ----------

    @staticmethod
    def _to_vec512(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32).reshape(-1)
        if arr.shape[0] != 512:
            raise ValueError(f"Expected embedding size 512, got {arr.shape[0]}")
        return arr

    @staticmethod
    def _l2_normalize(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(v) + 1e-8
        return (v / norm).astype(np.float32)

    @staticmethod
    def _vec_to_json(v: np.ndarray) -> str:
        v = np.asarray(v, dtype=np.float32).reshape(-1)
        return json.dumps(v.tolist(), separators=(",", ":"))

    @staticmethod
    def _vecs_to_json(vecs: List[np.ndarray]) -> str:
        lst = [np.asarray(v, dtype=np.float32).reshape(-1).tolist() for v in vecs]
        return json.dumps(lst, separators=(",", ":"))

    @staticmethod
    def _json_to_vec(s: str) -> Optional[np.ndarray]:
        if not s:
            return None
        try:
            arr = np.array(json.loads(s), dtype=np.float32).reshape(-1)
            return arr
        except Exception:
            return None

    @staticmethod
    def _json_to_vecs(s: str) -> List[np.ndarray]:
        if not s:
            return []
        try:
            raw = json.loads(s)
            out: List[np.ndarray] = []
            for item in raw:
                out.append(np.array(item, dtype=np.float32).reshape(-1))
            return out
        except Exception:
            return []