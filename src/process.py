"""加工フェーズ: 撮影画像の傾きを検出して回転補正する。

各段階の画像はデバッグ用に PNG で保存する。
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

# --- 処理の有効/無効 -------------------------------------------------------
# ガウスぼかし: 実装済みだが現在は無効化中
USE_GAUSSIAN_BLUR = False
# 輪郭抽出: 上手くいかなかったため無効化中。代わりに全エッジ点で minAreaRect を作る
USE_CONTOURS = False

# --- パラメータ(推測値。実機に合わせて調整する) ----------------------------
GAUSSIAN_KSIZE = (5, 5)
CLOSING_KSIZE = (5, 5)
CANNY_THRESHOLD1 = 50
CANNY_THRESHOLD2 = 150


def _save(debug_dir: Path, name: str, step: str, img: np.ndarray) -> None:
    path = debug_dir / f"{name}_{step}.png"
    # cv2.imwrite は Windows の日本語パスに書けないことがあるため imencode 経由で保存する
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG エンコードに失敗: {path}")
    path.write_bytes(buf.tobytes())


def find_largest_contour_points(edges: np.ndarray) -> np.ndarray | None:
    """【無効化中】輪郭抽出して最大の輪郭の点群を返す。

    実習では上手くいかなかったため USE_CONTOURS=False で使っていない。
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def long_side_angle(rect) -> float:
    """minAreaRect の長辺が水平から何度傾いているかを返す(-90〜90度)。

    画像座標(y 下向き)で計算した値なので、そのまま
    cv2.getRotationMatrix2D に渡すと長辺が水平になる。
    """
    box = cv2.boxPoints(rect)
    # 隣り合う2辺のうち長い方を長辺とする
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


def rotate_image(img: np.ndarray, angle: float, center) -> np.ndarray:
    """画像を center 中心に angle 度回転する。はみ出さないようキャンバスを広げる。"""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w = int(h * sin + w * cos + 0.5)
    new_h = int(h * cos + w * sin + 0.5)
    m[0, 2] += new_w / 2 - center[0]
    m[1, 2] += new_h / 2 - center[1]
    # 余白は端の画素(青背景)で埋める
    return cv2.warpAffine(img, m, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)


def process_image(img: np.ndarray, name: str, debug_dir: Path) -> np.ndarray:
    """1枚の画像を回転補正して返す。各段階を debug_dir に PNG で保存する。"""
    debug_dir.mkdir(parents=True, exist_ok=True)

    # 0. デバッグ用に元画像を保存
    _save(debug_dir, name, "00_original", img)

    # 1. グレースケール化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _save(debug_dir, name, "01_gray", gray)

    # 2. ガウスぼかし(無効化中)
    if USE_GAUSSIAN_BLUR:
        gray = cv2.GaussianBlur(gray, GAUSSIAN_KSIZE, 0)
        _save(debug_dir, name, "02_blur", gray)

    # 3. クロージング(膨張→収縮)で細かい隙間を埋める
    kernel = np.ones(CLOSING_KSIZE, np.uint8)
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    _save(debug_dir, name, "03_closing", closed)

    # 4. Canny でエッジを取得(2値画像)
    edges = cv2.Canny(closed, CANNY_THRESHOLD1, CANNY_THRESHOLD2)
    _save(debug_dir, name, "04_canny", edges)

    # 5. 対象の点群を決める
    if USE_CONTOURS:
        # 輪郭抽出(無効化中)
        points = find_largest_contour_points(edges)
    else:
        # 背景(青)にエッジの誤検出がない前提で、全エッジ点を使う
        points = cv2.findNonZero(edges)
    if points is None:
        print(f"[{name}] エッジが見つからないため回転しません")
        return img

    # 6. 全エッジを覆う最小の長方形
    rect = cv2.minAreaRect(points)
    angle = long_side_angle(rect)
    vis = img.copy()
    cv2.drawContours(vis, [np.intp(cv2.boxPoints(rect))], 0, (0, 0, 255), 2)
    _save(debug_dir, name, "05_minarearect", vis)
    print(f"[{name}] 長方形 中心={tuple(round(v, 1) for v in rect[0])} "
          f"サイズ={tuple(round(v, 1) for v in rect[1])} 長辺の角度={angle:.2f}度")

    # 7. 長辺が水平になるよう、長方形の中心で回転
    rotated = rotate_image(img, angle, rect[0])
    _save(debug_dir, name, "06_rotated", rotated)
    return rotated
