"""カメラが無いときに使うスタブ。フォルダ内の画像を順に1枚ずつ返す。

read() は同じ画像を返し続け、capture されるたびに next() で次の画像へ進む。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.hardware.camera.interface import CameraInterface
from app.utils.image_io import read_image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


class StubCamera(CameraInterface):
    def __init__(self, image_dir: Path) -> None:
        self._image_dir = Path(image_dir)
        self._images: list[np.ndarray] = []
        self._pos = 0

    def open(self) -> None:
        paths = sorted(p for p in self._image_dir.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise RuntimeError(f"スタブ用の画像がありません: {self._image_dir}")
        self._images = [read_image(p) for p in paths]
        self._pos = 0

    def read(self) -> np.ndarray:
        if not self._images:
            raise RuntimeError("スタブカメラが開かれていません")
        return self._images[self._pos].copy()

    def next(self) -> None:
        """次の画像に進む(最後まで行ったら先頭に戻る)。"""
        self._pos = (self._pos + 1) % len(self._images)

    def close(self) -> None:
        self._images = []
