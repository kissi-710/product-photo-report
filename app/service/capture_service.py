"""撮影サービス。プレビュー用フレームの取得と撮影(保持)を受け持つ。

ウィンドウ表示やキー入力は呼び出し側(main.py / 将来の GUI)の役目。
"""
from __future__ import annotations

import numpy as np

from app.hardware.camera import CameraInterface, StubCamera


class CaptureService:
    def __init__(self, camera: CameraInterface, shots: int) -> None:
        self._camera = camera
        self.shots = shots
        self._images: list[np.ndarray] = []

    def start(self) -> None:
        self._images = []
        self._camera.open()

    def stop(self) -> None:
        self._camera.close()

    def preview(self) -> np.ndarray:
        """表示用の現在フレーム。"""
        return self._camera.read()

    def capture(self) -> np.ndarray:
        """1枚撮影して保持する。戻り値は保持した画像のコピー(呼び出し側が描き込んでも保持分は変わらない)。"""
        img = self._camera.read().copy()
        self._images.append(img)
        if isinstance(self._camera, StubCamera):
            self._camera.next()
        return img.copy()

    @property
    def count(self) -> int:
        return len(self._images)

    @property
    def done(self) -> bool:
        return len(self._images) >= self.shots

    def images(self) -> list[tuple[str, np.ndarray]]:
        """撮影した画像を (名前, 画像) のリストで返す。"""
        return [(f"shot{i + 1:02d}", img) for i, img in enumerate(self._images)]
