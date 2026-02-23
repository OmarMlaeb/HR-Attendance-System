# services/camera_manager.py
from __future__ import annotations
import threading
import time
from typing import Optional, Tuple
import cv2

class CameraManager:
    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError("Camera not available")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self._lock = threading.Lock()
        self._frame = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
            time.sleep(0.01)  # ~100 FPS max, actual depends on camera

    def get_frame(self) -> Optional["cv2.Mat"]:
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def close(self):
        self._running = False
        try:
            self._thread.join(timeout=1.0)
        except Exception:
            pass
        self.cap.release()