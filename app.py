# app.py
from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from core.face_engine import FaceEngine
from services.employee_store_csv import EmployeeStoreCSV
from services.attendance_store_csv import AttendanceStoreCSV
from services.audit_store_csv import AuditStoreCSV

import threading
from fastapi.responses import StreamingResponse, JSONResponse
import cv2
import time

from services.camera_manager import CameraManager
from core.liveness import new_challenge

# -------------------- App Setup --------------------
app = FastAPI(title="AttendanceAI (Offline CSV)")
templates = Jinja2Templates(directory="templates")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

camera = CameraManager(0)

STATUS_LOCK = threading.Lock()
UI_STATUS = {
    "mode": "IDLE",           # IDLE / ENROLL / SCAN
    "message": "Ready",
    "recognized": False,
    "employee_no": "",
    "full_name": "",
    "best_score": 0.0,
} 

employee_store = EmployeeStoreCSV("data/employees.csv")
attendance_store = AttendanceStoreCSV("data/attendance.csv", cooldown_seconds=120)
audit_store = AuditStoreCSV("data/audit.csv", "data/snapshots")

face_engine = FaceEngine(det_size=(640, 640))

# -------------------- Helpers --------------------
def set_status(**kwargs):
    with STATUS_LOCK:
        UI_STATUS.update(kwargs)

def get_status():
    with STATUS_LOCK:
        return dict(UI_STATUS)
    
def employees_as_dicts():
    emps = employee_store.list_all()
    out = []
    for e in emps:
        out.append({
            "employee_no": e.employee_no,
            "full_name": e.full_name,
            "department": e.department,
            "embedding_mean": e.embedding_mean,
        })
    return out

def capture_enrollment_samples(seconds: float = 6.0, max_samples: int = 30):
    samples = []
    multi_face = 0
    no_face = 0
    total_frames = 0

    t0 = time.time()
    while time.time() - t0 < seconds and len(samples) < max_samples:
        frame = camera.get_frame()
        if frame is None:
            continue

        total_frames += 1
        emb, bbox, status, face_count = face_engine.get_embedding(frame)

        if emb is None:
            no_face += 1
            set_status(message="No face detected… move closer", recognized=False)
        else:
            if face_count > 1:
                multi_face += 1
                # we still proceed with primary face (closest)
                set_status(message=f"Multiple faces detected ({face_count}) — using closest face", recognized=False)
            else:
                set_status(message="Good face detected — capturing…", recognized=False)

            samples.append(emb)
            set_status(message=f"Capturing… {len(samples)}/{max_samples}", recognized=False)

        time.sleep(0.03)

    meta = {
        "samples": len(samples),
        "total_frames": total_frames,
        "no_face_frames": no_face,
        "multi_face_frames": multi_face,
    }
    return samples, meta

def draw_overlay(frame, status: dict):
    msg = status.get("message", "")
    mode = status.get("mode", "IDLE")
    recognized = status.get("recognized", False)

    # Try to draw face box (primary face)
    try:
        emb, bbox, st, face_count = face_engine.get_embedding(frame)
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"faces: {face_count}", (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "faces: 0", (15, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    except Exception:
        pass

    cv2.putText(frame, f"MODE: {mode}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    color = (0, 255, 0) if recognized else (0, 0, 255)
    cv2.putText(frame, msg, (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    if recognized:
        emp = status.get("employee_no", "")
        name = status.get("full_name", "")
        score = status.get("best_score", 0.0)
        cv2.putText(frame, f"{emp} {name} | score={score:.4f}", (15, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# -------------------- Routes --------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/enroll", response_class=HTMLResponse)
def enroll_page(request: Request):
    return templates.TemplateResponse("enroll.html", {"request": request, "result": None})

@app.post("/enroll", response_class=HTMLResponse)
def enroll_action(
    request: Request,
    employee_no: str = Form(...),
    full_name: str = Form(""),
    department: str = Form(""),
):
    employee_no = employee_no.strip()

    if not employee_no:
        return templates.TemplateResponse("enroll.html", {"request": request, "result": {"ok": False, "msg": "Employee number is required"}})

    if employee_store.exists(employee_no):
        return templates.TemplateResponse("enroll.html", {"request": request, "result": {"ok": False, "msg": f"Employee {employee_no} already exists"}})

    set_status(mode="ENROLL", message="Enrollment started… look at the camera", recognized=False, employee_no="", full_name="", best_score=0.0)

    try:
        samples, meta = capture_enrollment_samples(seconds=6.0, max_samples=30)
    except Exception as e:
        set_status(mode="ENROLL", message=f"Enrollment error ❌ {e}", recognized=False)
        return templates.TemplateResponse("enroll.html", {"request": request, "result": {"ok": False, "msg": str(e)}})

    if len(samples) < 8:
        audit_store.log_event("ENROLL_FAILED_LOW_SAMPLES", frame=None, employee_no=employee_no, confidence=0.0)
        set_status(mode="ENROLL", message=f"Enrollment failed ❌ low samples ({len(samples)})", recognized=False)
        return templates.TemplateResponse(
            "enroll.html",
            {"request": request, "result": {"ok": False, "msg": f"Not enough good face samples ({len(samples)}). Try again with better lighting.", "meta": meta}},
        )

    employee_store.add_employee(
        employee_no=employee_no,
        full_name=full_name,
        department=department,
        embedding_samples=samples,
        overwrite=False,
    )

    set_status(
        mode="IDLE",
        message=f"Enrolled ✅ {employee_no} ({full_name})",
        recognized=True,
        employee_no=employee_no,
        full_name=full_name,
        best_score=1.0
    )

    return templates.TemplateResponse(
        "enroll.html",
        {"request": request, "result": {"ok": True, "msg": f"Enrolled {employee_no} successfully!", "meta": meta}},
    )

@app.get("/scan", response_class=HTMLResponse)
def scan_page(request: Request):
    return templates.TemplateResponse("scan.html", {"request": request, "result": None})

@app.post("/scan", response_class=HTMLResponse)
def scan_action(request: Request):
    employees = employees_as_dicts()
    if not employees:
        return templates.TemplateResponse("scan.html", {"request": request, "result": {"ok": False, "msg": "No employees enrolled yet."}})

    challenge = new_challenge()
    set_status(mode="SCAN", message=challenge.prompt, recognized=False, employee_no="", full_name="", best_score=0.0)

    cx_values = []
    face_width_values = []
    liveness_ok = False

    votes = []
    best_scores = []
    frames = 0
    multi_face_frames = 0
    no_face_frames = 0

    t0 = time.time()
    while time.time() - t0 < 3.5:
        frame = camera.get_frame()
        if frame is None:
            continue

        frames += 1
        emb, bbox, status, face_count = face_engine.get_embedding(frame)

        if emb is None:
            no_face_frames += 1
            set_status(message="No face detected… move closer", recognized=False)
            time.sleep(0.03)
            continue

        # Liveness requires bbox
        if bbox is None:
            no_face_frames += 1
            set_status(message="No face box… move closer", recognized=False)
            time.sleep(0.03)
            continue

        # Multiple faces is OK now (we use closest face)
        if face_count > 1:
            multi_face_frames += 1
            set_status(message=f"Multiple faces ({face_count}) — using closest face", recognized=False)

        # Optional: ignore tiny face (background/poster)
        x1, y1, x2, y2 = bbox
        area = (x2 - x1) * (y2 - y1)
        h, w = frame.shape[:2]
        min_area = int((w * h) * 0.02)  # tune 0.02–0.05

        if area < min_area:
            set_status(message="Move closer for better accuracy", recognized=False)
            time.sleep(0.03)
            continue

        # ---- LIVENESS: MOVE (robust) ----
        # Use normalized movement based on face width (works at any distance)
        cx = (x1 + x2) // 2
        face_w = max(1, (x2 - x1))

        cx_values.append(cx)
        face_width_values.append(face_w)

        # after a few frames, check movement range
        if not liveness_ok and len(cx_values) >= 8:
            move_px = max(cx_values) - min(cx_values)
            avg_face_w = sum(face_width_values) / len(face_width_values)
            needed = avg_face_w * 0.10   # 10% of face width (tune 0.08–0.14)

            if move_px >= needed:
                liveness_ok = True
                set_status(message="Liveness passed ✅ Hold still…", recognized=False)
            else:
                set_status(message=f"{challenge.prompt} (move a bit more)", recognized=False)

        match, score = face_engine.match_best(emb, employees, threshold=0.45)
        best_scores.append(float(score))

        if match:
            votes.append(match["employee_no"])
            # only show "Matched" after liveness passes (less confusing)
            if liveness_ok:
                set_status(
                    message=f"Matched… {match['employee_no']} (score={score:.4f})",
                    recognized=False,
                    best_score=float(score)
                )
        else:
            if liveness_ok:
                set_status(
                    message=f"Unknown… best_score={score:.4f}",
                    recognized=False,
                    best_score=float(score)
                )

        time.sleep(0.03)

    meta = {
        "frames": frames,
        "votes": len(votes),
        "no_face_frames": no_face_frames,
        "multi_face_frames": multi_face_frames,
        "best_score": max(best_scores) if best_scores else 0.0,
    }

    frame_for_audit = camera.get_frame()

    # ---- Enforce liveness ----
    liveness_failed = not liveness_ok

    if not votes:
        audit_store.log_event("UNKNOWN_FACE", frame=frame_for_audit, employee_no="", confidence=float(meta["best_score"]))
        set_status(mode="SCAN", message="Not recognized ❌", recognized=False, best_score=float(meta["best_score"]))
        return templates.TemplateResponse("scan.html", {"request": request, "result": {"ok": False, "msg": "Not recognized. Try again.", "meta": meta}})

    from collections import Counter
    winner, count = Counter(votes).most_common(1)[0]
    vote_conf = count / max(1, frames)

    if vote_conf < 0.35:
        audit_store.log_event("LOW_CONFIDENCE", frame=frame_for_audit, employee_no=winner, confidence=float(meta["best_score"]))
        set_status(mode="SCAN", message=f"Low confidence ❌ (vote={vote_conf:.2f})", recognized=False, best_score=float(meta["best_score"]))
        return templates.TemplateResponse(
            "scan.html",
            {"request": request, "result": {"ok": False, "msg": "Low confidence. Try again closer to the camera.", "meta": {**meta, "vote_confidence": vote_conf, "winner": winner}}},
        )

    emp = next(e for e in employees if e["employee_no"] == winner)

    if liveness_failed:
        audit_store.log_event("LIVENESS_FAILED", frame=frame_for_audit, employee_no=winner, confidence=float(meta["best_score"]))
        set_status(mode="SCAN", message="Recognized, but liveness failed ❌ (attendance not recorded)", recognized=False, best_score=float(meta["best_score"]))
        return templates.TemplateResponse(
            "scan.html",
            {"request": request, "result": {"ok": False, "msg": "Recognized, but liveness failed. Please move your head naturally (not a photo).", "meta": {**meta, "winner": winner, "vote_confidence": vote_conf}}},
        )

    action, row = attendance_store.record_scan(winner, confidence=float(meta["best_score"]))

    set_status(
        mode="SCAN",
        message=f"Recognized ✅ {action}",
        recognized=True,
        employee_no=winner,
        full_name=emp.get("full_name", ""),
        best_score=float(meta["best_score"]),
    )

    return templates.TemplateResponse(
        "scan.html",
        {
            "request": request,
            "result": {
                "ok": True,
                "msg": f"{action} for {winner} {('- ' + emp.get('full_name','')) if emp.get('full_name') else ''}",
                "action": action,
                "employee_no": winner,
                "full_name": emp.get("full_name", ""),
                "department": emp.get("department", ""),
                "best_score": f"{float(meta['best_score']):.4f}",
                "vote_confidence": f"{vote_conf:.2f}",
                "row": row,
                "meta": {**meta, "vote_confidence": vote_conf},
            },
        },
    )

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    today_rows = attendance_store.list_by_date(__import__("datetime").date.today())
    employees = {e.employee_no: e for e in employee_store.list_all()}

    # enrich rows with names
    view = []
    for r in today_rows:
        emp = employees.get(r.employee_no)
        view.append({
            "employee_no": r.employee_no,
            "full_name": emp.full_name if emp else "",
            "department": emp.department if emp else "",
            "date": r.date,
            "check_in": r.check_in,
            "check_out": r.check_out,
            "status": r.status,
            "confidence": r.confidence,
        })

    stats = {
        "total": len(view),
        "late": sum(1 for x in view if x["status"] == "LATE"),
        "on_time": sum(1 for x in view if x["status"] == "ON_TIME"),
        "checked_out": sum(1 for x in view if x["check_out"]),
    }

    return templates.TemplateResponse("dashboard.html", {"request": request, "rows": view, "stats": stats})

@app.get("/audit", response_class=HTMLResponse)
def audit(request: Request):
    # simple CSV read (small file)
    audit_csv = Path("data/audit.csv")
    items = []
    if audit_csv.exists():
        import csv
        with audit_csv.open("r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            items = list(r)[-50:]  # last 50 events
            items.reverse()
    return templates.TemplateResponse("audit.html", {"request": request, "items": items})

@app.get("/video")
def video_feed():
    def gen():
        while True:
            frame = camera.get_frame()
            if frame is None:
                continue
            s = get_status()
            draw_overlay(frame, s)

            ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                continue
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/status")
def status():
    return JSONResponse(get_status())