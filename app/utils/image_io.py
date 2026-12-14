"""画像ファイルの読み書き。

cv2.imread / cv2.imwrite は Windows の日本語パスを扱えないことがあるため、
imdecode / imencode 経由で読み書きする。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"画像を読み込めません: {path}")
    return img


def write_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG エンコードに失敗: {path}")
    path.write_bytes(buf.tobytes())
