"""背景の色からの「色の距離」で部品を切り出す処理(Lab 色空間)。

HSV 方式は「青の範囲」を固定値で決めるので、ホワイトバランスや露出が変わると範囲から外れやすい。
ここでは背景の色をその場で測り(画像の外周、または部品を置く前に撮った背景画像)、
そこからの色の差が大きい画素を部品とみなす。しきい値は大津の方法で画像ごとに決める。

Lab: L が明るさ、a/b が色み。人の目の色の差に近い距離が取れる。
明るさの差(L)は影やライトのむらでも出るので、色み(a, b)より軽く扱えるよう重みを付ける。
"""
from __future__ import annotations

import cv2
import numpy as np


def to_lab(img: np.ndarray) -> np.ndarray:
    """BGR(uint8) → Lab(float32)。L は 0〜100、a/b はおよそ -128〜127。"""
    return cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def border_color(lab: np.ndarray, border_px: int) -> np.ndarray:
    """画像の外周 border_px 幅の画素の中央値を背景色とする(部品が画像の端に触れていない前提)。"""
    b = border_px
    h, w = lab.shape[:2]
    if b < 1 or 2 * b >= min(h, w):
        # b=0 だと lab[-0:] が画像全体になり、外周ではなく全体の中央値になってしまう
        raise ValueError(f"border_px は 1 以上・画像の短辺の半分未満にしてください: {b}")
    ring = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                           lab[b:-b, :b].reshape(-1, 3), lab[b:-b, -b:].reshape(-1, 3)])
    return np.median(ring, axis=0).astype(np.float32)


def distance(lab: np.ndarray, ref: np.ndarray, l_weight: float) -> np.ndarray:
    """各画素と ref(背景色1色、または同じ大きさの背景画像)との色の距離(float32)。"""
    d = lab - ref
    d[..., 0] *= l_weight
    return np.sqrt((d * d).sum(axis=2))


def threshold(dist: np.ndarray, min_threshold: float) -> tuple[np.ndarray, float]:
    """大津の方法で距離を2値化する。大津の値が min_threshold より小さいときは min_threshold を使う。

    戻り値: (部品の候補=255 の2値画像, 使ったしきい値)
    """
    d8 = np.clip(dist, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(float(otsu), float(min_threshold))
    return np.where(dist > t, 255, 0).astype(np.uint8), t


def to_view(dist: np.ndarray) -> np.ndarray:
    """デバッグ表示用に距離を 0〜255 に伸ばす。"""
    m = float(dist.max()) or 1.0
    return np.clip(dist * (255.0 / m), 0, 255).astype(np.uint8)
