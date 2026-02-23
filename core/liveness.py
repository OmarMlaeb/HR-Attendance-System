# core/liveness.py
from __future__ import annotations
import random
from dataclasses import dataclass

@dataclass
class LivenessChallenge:
    code: str          # "MOVE" or "LEFT" or "RIGHT"
    prompt: str
    move_ratio: float  # required movement relative to face width (e.g., 0.12)

def new_challenge() -> LivenessChallenge:
    # For MVP, MOVE is the most robust and user-friendly
    return LivenessChallenge(
        code="MOVE",
        prompt="Liveness: Move your head (left/right) naturally",
        move_ratio=0.10,  # 12% of face width
    )

def bbox_center_and_width(bbox):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    w = max(1, (x2 - x1))
    return cx, w