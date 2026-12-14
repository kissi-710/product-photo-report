"""テスト用の小さな合成画像と、角度の比較などの共通処理。"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEVEL0_DIR = ROOT / "asset" / "stub" / "level_0"

BLUE = (200, 120, 40)     # 背景の青(BGR)。tools/make_sample.py と同じ
GRAY = (170, 170, 175)    # 部品の灰色


def blue_background(size: tuple[int, int] = (320, 240)) -> np.ndarray:
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = BLUE
    return img


def part_image(angle: float, part: tuple[int, int] = (160, 50),
               center: tuple[float, float] = (160, 120),
               size: tuple[int, int] = (320, 240)) -> np.ndarray:
    """青背景に angle 度傾いた灰色の長方形を1つ描いた画像(OpenCV の角度。見た目で時計回りが正)。"""
    img = blue_background(size)
    box = np.intp(np.round(cv2.boxPoints((center, part, angle))))
    cv2.fillPoly(img, [box], GRAY)
    return img


def angle_diff(a: float, b: float) -> float:
    """長軸の向きの差の大きさ(180 度の違いは同じとみなす)。0〜90。"""
    d = math.fmod(a - b, 180.0)
    if d > 90:
        d -= 180
    elif d <= -90:
        d += 180
    return abs(d)


def level0_truth(path: Path) -> float:
    """level_0 のファイル名(sample_tilt_+15.png など)から正解の角度を取り出す。"""
    return float(path.stem.rsplit("_", 1)[1])


def level0_background(path: Path) -> np.ndarray:
    """level_0 の画像と同じ乱数で、部品を描く前の背景だけを作り直す(bgdiff 方式のテスト用)。

    tools/make_sample.py の make_sample() の背景部分と同じ手順。シードは SAMPLES の並び順。
    """
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import make_sample  # noqa: E402

    names = [s[0] for s in make_sample.SAMPLES]
    seed = names.index(path.stem)
    rng = np.random.default_rng(seed)
    W, H = 640, 480
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BLUE
    grad = np.linspace(-15, 15, W, dtype=np.float32)[None, :, None]
    noise = rng.normal(0, 3, (H, W, 1)).astype(np.float32)
    return np.clip(img.astype(np.float32) + grad + noise, 0, 255).astype(np.uint8)
