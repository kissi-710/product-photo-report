"""撮影フェーズ: カメラ映像をウィンドウに表示し続け、スペースキーで撮影する。"""
from __future__ import annotations

import cv2
import numpy as np

WINDOW_NAME = "capture (SPACE: 撮影 / ESC: 中断)"
KEY_SPACE = 32
KEY_ESC = 27


def capture_images(camera_index: int = 0, shots: int = 2) -> list[np.ndarray]:
    """指定回数撮影するまでカメラ映像を表示し続け、撮影した画像のリストを返す。

    ESC を押すと、その時点までに撮影した分だけを返して終了する。
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"カメラ {camera_index} を開けませんでした")

    images: list[np.ndarray] = []
    try:
        while len(images) < shots:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("カメラからフレームを取得できませんでした")

            # 表示用に撮影枚数を重ねる(保存する画像には描かない)
            view = frame.copy()
            cv2.putText(view, f"{len(images)}/{shots}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow(WINDOW_NAME, view)

            key = cv2.waitKey(1) & 0xFF
            if key == KEY_SPACE:
                images.append(frame.copy())
                print(f"撮影 {len(images)}/{shots}")
            elif key == KEY_ESC:
                print("中断しました")
                break
    finally:
        cap.release()
        cv2.destroyWindow(WINDOW_NAME)

    return images
