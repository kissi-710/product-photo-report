"""傾き検出と回転補正。"""
from __future__ import annotations

import math

import cv2
import numpy as np

# cv2.minAreaRect の戻り値: ((中心x, 中心y), (幅, 高さ), 角度)
RotatedRect = tuple[tuple[float, float], tuple[float, float], float]


def largest_contour_points(edges: np.ndarray) -> np.ndarray | None:
    """【無効化中】輪郭抽出して最大の輪郭の点群を返す。

    実習では上手くいかなかったため、設定 use_contours=False で使っていない。
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def all_edge_points(edges: np.ndarray) -> np.ndarray | None:
    """全エッジ点を返す。背景(青)にエッジの誤検出がない前提。"""
    return cv2.findNonZero(edges)


def min_area_rect(points: np.ndarray) -> RotatedRect:
    """点群を覆う最小の長方形。"""
    return cv2.minAreaRect(points)


def long_side_angle(rect: RotatedRect) -> float:
    """長方形の長辺が水平から何度傾いているかを返す(-90〜90度)。

    画像座標(y 下向き)で計算した値なので、そのまま rotate() に渡すと長辺が水平になる。
    """
    box = cv2.boxPoints(rect)
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    edge = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    angle = math.degrees(math.atan2(edge[1], edge[0]))
    # 辺の向き(180度の違い)は区別しないので -90〜90 に収める
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    return angle


def draw_rect(img: np.ndarray, rect: RotatedRect) -> np.ndarray:
    """デバッグ用に長方形を赤で描いた画像を返す。"""
    vis = img.copy()
    cv2.drawContours(vis, [np.intp(cv2.boxPoints(rect))], 0, (0, 0, 255), 2)
    return vis


def rotate(img: np.ndarray, angle: float, center: tuple[float, float]) -> np.ndarray:
    """center 中心に angle 度回転する。はみ出さないようキャンバスを広げ、余白は端の画素で埋める。"""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w = int(h * sin + w * cos + 0.5)
    new_h = int(h * cos + w * sin + 0.5)
    m[0, 2] += new_w / 2 - center[0]
    m[1, 2] += new_h / 2 - center[1]
    return cv2.warpAffine(img, m, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
