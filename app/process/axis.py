"""部品の長軸の角度を求める方法(minAreaRect 以外)と、決めた角度で部品を囲む長方形。

- pca  : 塊の面積全体のモーメント(主成分分析と同じ)から主軸を出す。輪郭の一部の出っ張り・欠けに引っ張られにくい。
- hough: 輪郭線から直線を Hough 変換で取り、長さで重みを付けて角度の多数決をする。長い直線の辺がある部品向き。

角度はすべて画像座標(y 下向き)で、長軸が水平から何度傾いているか(-90〜90 度)。
rotation.long_side_angle と同じ向きなので、そのまま rotation.rotate に渡せる。
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from app.process.rotation import RotatedRect


def _wrap90(a: float) -> float:
    """角度を -90 < a <= 90 に収める(180 度の違いは区別しない)。"""
    a = math.fmod(a, 180.0)
    if a > 90:
        a -= 180
    elif a <= -90:
        a += 180
    return a


def pca_angle(mask: np.ndarray) -> float | None:
    """2値画像(255=部品)の2次モーメントから主軸の角度を返す。画素が無ければ None。"""
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] == 0:
        return None
    theta = 0.5 * math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"])
    return _wrap90(math.degrees(theta))


def outline_image(shape: tuple[int, ...], points: np.ndarray) -> np.ndarray:
    """輪郭の点群を太さ1の線で描いた2値画像(Hough 用)。"""
    img = np.zeros(shape[:2], np.uint8)
    cv2.polylines(img, [points.reshape(-1, 1, 2).astype(np.int32)], True, 255, 1)
    return img


def hough_angle(edges: np.ndarray, threshold: int, min_length: int, max_gap: int,
                window_deg: float) -> tuple[float | None, np.ndarray | None]:
    """HoughLinesP で取った線分の角度を、長さを重みにして多数決する。

    1 度刻みのヒストグラムでいちばん多い向きを探し、その ±window_deg 内の線分で重み付き平均を取る。
    戻り値: (角度、線分の配列 N×4)。線分が無ければ (None, None)。
    """
    lines = cv2.HoughLinesP(edges, 1, math.pi / 180, threshold,
                            minLineLength=min_length, maxLineGap=max_gap)
    if lines is None or len(lines) == 0:  # 版によっては空の配列が返る
        return None, None
    seg = lines.reshape(-1, 4).astype(np.float64)
    dx, dy = seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]
    length = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx)) % 180.0          # 0〜180
    hist = np.zeros(180)
    np.add.at(hist, np.round(ang).astype(int) % 180, length)
    # 両隣も足して(0 度と 179 度はつながっている)ピークを探す
    smooth = hist + np.roll(hist, 1) + np.roll(hist, -1)
    peak = float(np.argmax(smooth))
    diff = (ang - peak + 90.0) % 180.0 - 90.0              # ピークからの差 -90〜90
    near = np.abs(diff) <= window_deg
    if not near.any():
        return None, None
    a = peak + float(np.sum(diff[near] * length[near]) / np.sum(length[near]))
    return _wrap90(a), lines.reshape(-1, 4)


def rect_at_angle(points: np.ndarray, angle: float) -> RotatedRect:
    """角度を angle に固定して点群を囲む長方形。中心はその長方形の中心。

    幅が angle の向きの長さ、高さがそれと直交する向きの長さ。angle の向きが短い方になることもあり、
    そのときも rotation.long_side_angle は長い方の辺の向きを返す(angle と 90 度違う値になる)。
    """
    p = points.reshape(-1, 2).astype(np.float64)
    t = math.radians(angle)
    c, s = math.cos(t), math.sin(t)
    u = p[:, 0] * c + p[:, 1] * s          # 長軸方向の座標
    v = -p[:, 0] * s + p[:, 1] * c         # 太さ方向の座標
    uc, vc = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
    cx, cy = uc * c - vc * s, uc * s + vc * c
    return ((float(cx), float(cy)), (float(u.max() - u.min()), float(v.max() - v.min())), float(angle))


def draw_lines(img: np.ndarray, lines: np.ndarray | None) -> np.ndarray:
    """デバッグ用に Hough の線分を黄色で描く。"""
    vis = img.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines:
            cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
    return vis
