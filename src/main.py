"""撮影→加工(回転補正)を実行する入口。

使い方:
  カメラで撮影して加工:  python src/main.py --camera 0 --shots 2
  画像ファイルを加工:    python src/main.py --images samples/*.png
"""
from __future__ import annotations

import argparse
import glob
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from process import process_image


def load_image(path: Path) -> np.ndarray:
    # cv2.imread は Windows の日本語パスを読めないことがあるため imdecode 経由で読む
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"画像を読み込めません: {path}")
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="撮影と回転補正")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int, help="カメラ番号(VideoCapture に渡す)")
    src.add_argument("--images", nargs="+", help="加工する画像ファイル(カメラ無しで確認する用)")
    parser.add_argument("--shots", type=int, default=2, help="撮影回数(既定: 2)")
    parser.add_argument("--out", default="output", help="出力フォルダ(既定: output)")
    args = parser.parse_args()

    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    debug_dir = run_dir / "debug"

    # --- 撮影フェーズ / 画像読み込み ---
    if args.camera is not None:
        from capture import capture_images
        images = capture_images(args.camera, args.shots)
        named = [(f"shot{i + 1:02d}", img) for i, img in enumerate(images)]
    else:
        paths = [Path(p) for pattern in args.images for p in (glob.glob(pattern) or [pattern])]
        named = [(p.stem, load_image(p)) for p in paths]

    if not named:
        print("加工する画像がありません")
        return

    # --- 加工フェーズ ---
    for name, img in named:
        rotated = process_image(img, name, debug_dir)
        ok, buf = cv2.imencode(".png", rotated)
        (run_dir / f"{name}_rotated.png").write_bytes(buf.tobytes())

    print(f"出力先: {run_dir}")


if __name__ == "__main__":
    main()
