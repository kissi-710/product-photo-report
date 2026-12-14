"""カメラ無しで確認するためのサンプル画像を作る(青背景に傾いた物体)。

使い方: python tools/make_sample.py [出力フォルダ(既定: asset/stub/level_0)]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# (ファイル名, 傾き[度], 物体の幅, 物体の高さ)
SAMPLES = [
    ("sample_tilt_+15", 15, 360, 160),
    ("sample_tilt_-30", -30, 300, 120),
    ("sample_tilt_+70", 70, 340, 140),
    ("sample_tilt_0", 0, 320, 150),
]


def make_sample(angle: float, w: int, h: int, size=(640, 480), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W, H = size
    # 撮影ボックスの青背景(なだらかな明るさムラ+小さなノイズ)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (200, 120, 40)  # BGR で青
    grad = np.linspace(-15, 15, W, dtype=np.float32)[None, :, None]
    noise = rng.normal(0, 3, (H, W, 1)).astype(np.float32)
    img = np.clip(img.astype(np.float32) + grad + noise, 0, 255).astype(np.uint8)

    # 部品っぽい物体: 灰色の長方形+穴2つ+刻印線(OpenCV の角度は時計回りが正)
    center = (W / 2 + rng.integers(-40, 40), H / 2 + rng.integers(-30, 30))
    box = np.intp(cv2.boxPoints((center, (w, h), angle)))
    cv2.fillPoly(img, [box], (170, 170, 175))
    m = cv2.getRotationMatrix2D(center, -angle, 1.0)

    def pt(x, y):
        p = m @ np.array([center[0] + x, center[1] + y, 1.0])
        return int(p[0]), int(p[1])

    cv2.circle(img, pt(-w * 0.3, 0), int(h * 0.18), (60, 60, 60), -1)
    cv2.circle(img, pt(w * 0.3, 0), int(h * 0.18), (60, 60, 60), -1)
    cv2.line(img, pt(-w * 0.1, -h * 0.3), pt(w * 0.1, -h * 0.3), (90, 90, 90), 3)
    return img


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "asset/stub/level_0")
    out.mkdir(parents=True, exist_ok=True)
    for i, (name, angle, w, h) in enumerate(SAMPLES):
        img = make_sample(angle, w, h, seed=i)
        ok, buf = cv2.imencode(".png", img)
        (out / f"{name}.png").write_bytes(buf.tobytes())
        print(out / f"{name}.png")


if __name__ == "__main__":
    main()
