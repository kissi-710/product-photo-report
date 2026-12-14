"""色で部品を切り出す処理(HSV で「背景の青ではない部分」をマスクにする)。

明るさ(グレースケール)の差に頼らないので、反射で輪郭の明るさが背景と同じでも、
色が青でなければ部品として残せる。
"""
from __future__ import annotations

import cv2
import numpy as np


def blur_bgr(img: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    """カラー画像のままガウスぼかしをかける(センサノイズで色が揺れるのを抑える)。"""
    return cv2.GaussianBlur(img, ksize, 0)


def to_hsv(img: np.ndarray) -> np.ndarray:
    """BGR → HSV。OpenCV の H は 0〜179(角度の半分)、S と V は 0〜255。"""
    return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)


def background_mask(hsv: np.ndarray, lower: tuple[int, int, int],
                    upper: tuple[int, int, int]) -> np.ndarray:
    """背景の青とみなす画素を 255 にした2値画像。"""
    return cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))


def part_mask(hsv: np.ndarray, lower: tuple[int, int, int],
              upper: tuple[int, int, int]) -> np.ndarray:
    """背景の青ではない画素(=部品の候補)を 255 にした2値画像。"""
    return cv2.bitwise_not(background_mask(hsv, lower, upper))


def opening(mask: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    """オープニング(収縮→膨張)で小さな点ノイズを消す。"""
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(ksize, np.uint8))


def closing(mask: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    """クロージング(膨張→収縮)で部品内部の小さな穴や切れ目を埋める。"""
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones(ksize, np.uint8))


def largest_blob(mask: np.ndarray) -> np.ndarray | None:
    """いちばん面積の大きい塊だけを残した2値画像を返す。塊が無ければ None。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:  # ラベル0は背景
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == idx, 255, 0).astype(np.uint8)


def blob_outline_points(blob: np.ndarray) -> np.ndarray | None:
    """塊の外側の輪郭の点群(minAreaRect に渡す用)。"""
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)
