"""前処理: グレースケール化・ぼかし・クロージング・エッジ検出。"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def gaussian_blur(gray: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    return cv2.GaussianBlur(gray, ksize, 0)


def closing(gray: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    """クロージング(膨張→収縮)で細かい隙間を埋める。"""
    kernel = np.ones(ksize, np.uint8)
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)


def canny(gray: np.ndarray, threshold1: int, threshold2: int) -> np.ndarray:
    """Canny でエッジを取得する(エッジ=255 の2値画像)。"""
    return cv2.Canny(gray, threshold1, threshold2)
