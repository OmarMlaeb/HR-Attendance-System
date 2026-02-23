# core/face_engine.py
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import cv2
from insightface.app import FaceAnalysis


@dataclass
class RecognitionResult:
    employee_no: str
    full_name: str
    department: str
    best_score: float
    vote_confidence: float  # votes / frames_scanned


class FaceEngine:
    def __init__(self, det_size=(640, 640)):
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )
        self.app.prepare(ctx_id=0, det_size=det_size)

    def get_embedding(self, frame):
        faces = self.app.get(frame)
        if len(faces) == 0:
            return None, None, "No face", 0

        # pick closest face = largest bbox area
        def area(f):
            x1, y1, x2, y2 = f.bbox
            return float((x2 - x1) * (y2 - y1))

        primary = max(faces, key=area)
        emb = primary.embedding.astype(np.float32).reshape(-1)
        bbox = primary.bbox.astype(int)  # [x1,y1,x2,y2]
        return emb, bbox, "OK", len(faces)

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)

    def match_best(self, embedding: np.ndarray, employees: List[dict], threshold: float = 0.45):
        """
        employees: list of dicts with keys:
          employee_no, full_name, department, embedding_mean (np.ndarray)
        """
        best = None
        best_score = -1.0

        for emp in employees:
            mean = emp.get("embedding_mean")
            if mean is None:
                continue
            score = self.cosine_similarity(embedding, mean)
            if score > best_score:
                best_score = score
                best = emp

        if best is not None and best_score >= threshold:
            return best, best_score
        return None, best_score

    def scan_and_recognize(
        self,
        cap: cv2.VideoCapture,
        employees: List[dict],
        seconds: float = 2.5,
        threshold: float = 0.45,
        min_votes_ratio: float = 0.5,
    ) -> Tuple[Optional[RecognitionResult], dict]:
        """
        Scans for `seconds`, does per-frame match, majority-votes employee_no.
        Returns (RecognitionResult or None, meta dict).
        """
        t0 = time.time()
        votes: List[str] = []
        best_scores: List[float] = []
        frames = 0
        multi_face_frames = 0
        no_face_frames = 0

        while time.time() - t0 < seconds:
            ok, frame = cap.read()
            if not ok:
                continue

            frames += 1
            emb, status, face_count = self.get_embedding(frame)
            if emb is None:
                if face_count == 0:
                    no_face_frames += 1
                elif face_count > 1:
                    multi_face_frames += 1
                continue

            match, score = self.match_best(emb, employees, threshold=threshold)
            best_scores.append(float(score))
            if match:
                votes.append(match["employee_no"])

        meta = {
            "frames": frames,
            "votes": len(votes),
            "no_face_frames": no_face_frames,
            "multi_face_frames": multi_face_frames,
            "best_score": max(best_scores) if best_scores else 0.0,
        }

        if not votes:
            return None, meta

        counter = Counter(votes)
        winner, count = counter.most_common(1)[0]
        vote_conf = count / max(1, frames)

        if vote_conf < min_votes_ratio:
            return None, {**meta, "vote_confidence": vote_conf, "winner": winner}

        emp = next(e for e in employees if e["employee_no"] == winner)
        return RecognitionResult(
            employee_no=emp["employee_no"],
            full_name=emp.get("full_name", ""),
            department=emp.get("department", ""),
            best_score=float(meta["best_score"]),
            vote_confidence=float(vote_conf),
        ), {**meta, "vote_confidence": vote_conf, "winner": winner}