"""コマンドラインの入口。処理はすべて service を通して呼ぶ。

使い方(作業フォルダで実行):
  カメラで撮影して加工:            python -m app.main --camera 0 --shots 2
  スタブカメラ(画像フォルダ)で撮影: python -m app.main --stub --shots 2
  画像ファイルを直接加工:          python -m app.main --images asset/stub/level_1/*.png
  色で切り出す方式で加工:          python -m app.main --images asset/stub/level_1/*.png --method hsv
  角度の求め方も変える:            python -m app.main --images asset/stub/level_1/*.png --method lab --angle pca
  背景画像との差で切り出す:        python -m app.main --images ... --method bgdiff --background 背景.png
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2

from app.config import AppConfig
from app.service import (
    CaptureService,
    create_capture_service,
    create_correction_service,
    new_run_dir,
)

WINDOW_NAME = "capture (SPACE: shoot / ESC: quit)"
KEY_SPACE = 32
KEY_ESC = 27


def run_capture_window(service: CaptureService) -> None:
    """カメラ映像を表示し続け、スペースで撮影する(CLI 用の画面部分)。"""
    service.start()
    try:
        while not service.done:
            view = service.preview().copy()
            cv2.putText(view, f"{service.count}/{service.shots}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow(WINDOW_NAME, view)
            key = cv2.waitKey(1) & 0xFF
            if key == KEY_SPACE:
                service.capture()
                print(f"撮影 {service.count}/{service.shots}")
            elif key == KEY_ESC:
                print("中断しました")
                break
    finally:
        service.stop()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="撮影と回転補正")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int, help="カメラ番号(実機カメラで撮影)")
    src.add_argument("--stub", type=Path, nargs="?", const=AppConfig().camera.stub_dir,
                     help="スタブカメラで撮影(カメラ無しで撮影の流れを確認)。画像フォルダ省略時は asset/stub/level_0")
    src.add_argument("--images", nargs="+", help="直接加工する画像ファイル")
    parser.add_argument("--shots", type=int, default=AppConfig.shots, help="撮影回数")
    parser.add_argument("--out", type=Path, help="出力フォルダ(既定: export)")
    parser.add_argument("--method", choices=["canny", "hsv", "lab", "bgdiff"],
                        default=AppConfig().process.method,
                        help="部品の探し方(canny: 明るさのエッジ / hsv: 色で青以外 / "
                             "lab: 外周の背景色からの色の差 / bgdiff: 背景画像との色の差)")
    parser.add_argument("--angle", choices=["minarearect", "pca", "hough"],
                        default=AppConfig().process.angle_method,
                        help="角度の求め方(minarearect: 最小の長方形 / pca: 主軸 / hough: 直線の多数決)")
    parser.add_argument("--background", type=Path,
                        help="bgdiff 方式で使う背景画像(部品を置く前に同じ条件で撮ったもの)")
    args = parser.parse_args()

    config = AppConfig(shots=args.shots)
    config.process.method = args.method
    config.process.angle_method = args.angle
    if args.background:
        config.process.bgdiff_image = args.background
    if args.out:
        config.output.root = args.out
    if args.camera is not None:
        config.camera.index = args.camera
    if args.stub is not None:
        config.camera.use_stub = True
        config.camera.stub_dir = args.stub

    correction = create_correction_service(config, new_run_dir(config))

    if args.images:
        paths = [Path(p) for pat in args.images for p in (glob.glob(pat) or [pat])]
        results = correction.correct_files(paths)
    else:
        capture = create_capture_service(config)
        run_capture_window(capture)
        results = correction.correct_all(capture.images())

    if not results:
        print("加工する画像がありません")
        return
    for r in results:
        angle = "エッジなし(回転せず)" if r.angle is None else f"{r.angle:.2f}度"
        print(f"[{r.name}] 長辺の角度={angle} -> {r.output_path}")
    print(f"出力先: {correction.run_dir}")


if __name__ == "__main__":
    main()
