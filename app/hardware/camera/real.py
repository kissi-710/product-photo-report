"""実機の USB カメラ(OpenCV の VideoCapture)。"""
from __future__ import annotations

import cv2
import numpy as np

from app.hardware.camera.interface import CameraInterface


class RealCamera(CameraInterface):
    def __init__(self, index: int = 0) -> None:
        self._index = index
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self._index)
        if not self._cap.isOpened():
            self._cap = None
            raise RuntimeError(f"カメラ {self._index} を開けませんでした")

    def read(self) -> np.ndarray:
        if self._cap is None:
            raise RuntimeError("カメラが開かれていません")
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("カメラからフレームを取得できませんでした")
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
