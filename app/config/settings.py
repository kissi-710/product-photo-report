"""設定値をまとめる。パラメータは推測値なので実機に合わせて調整する。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CameraConfig:
    index: int = 0              # VideoCapture に渡すカメラ番号
    use_stub: bool = False      # True ならカメラの代わりにスタブ(画像ファイル)を使う
    stub_dir: Path = Path("asset/stub")  # スタブが読む画像フォルダ


@dataclass
class ProcessConfig:
    # 部品の探し方: "canny"(明るさの差でエッジを取り、全エッジを長方形で囲む。従来方式)
    #               "hsv"  (色で背景の青以外を切り出し、いちばん大きい塊を長方形で囲む)
    method: str = "canny"

    # --- canny 方式 ---
    use_gaussian_blur: bool = False   # ガウスぼかし: 実装済みだが無効化中
    use_contours: bool = False        # 輪郭抽出: 上手くいかず無効化中(全エッジ点を使う)
    gaussian_ksize: tuple[int, int] = (5, 5)
    closing_ksize: tuple[int, int] = (5, 5)
    canny_threshold1: int = 50
    canny_threshold2: int = 150

    # --- hsv 方式(値はすべて推測値。合成画像の背景 H≒105, S≒204 から決めた) ---
    hsv_use_blur: bool = True                       # 色の判定前にカラー画像をぼかす
    hsv_blur_ksize: tuple[int, int] = (5, 5)
    hsv_bg_lower: tuple[int, int, int] = (90, 80, 40)    # 背景の青とみなす HSV の下限(H は 0〜179)
    hsv_bg_upper: tuple[int, int, int] = (130, 255, 255)  # 背景の青とみなす HSV の上限
    hsv_open_ksize: tuple[int, int] = (5, 5)        # 小さな点ノイズを消す
    hsv_close_ksize: tuple[int, int] = (7, 7)       # 部品内の穴・切れ目を埋める


@dataclass
class OutputConfig:
    root: Path = Path("export")   # 実行ごとに root/<日時>/ を作る(debug/ もこの下)
    save_debug: bool = True       # 各段階の画像を debug/ に PNG で残す


@dataclass
class AppConfig:
    shots: int = 2   # 撮影回数
    camera: CameraConfig = field(default_factory=CameraConfig)
    process: ProcessConfig = field(default_factory=ProcessConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
