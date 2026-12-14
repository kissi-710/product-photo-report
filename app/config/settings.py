"""設定値をまとめる。パラメータは推測値なので実機に合わせて調整する。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CameraConfig:
    index: int = 0              # VideoCapture に渡すカメラ番号
    use_stub: bool = False      # True ならカメラの代わりにスタブ(画像ファイル)を使う
    stub_dir: Path = Path("asset/stub/level_0")  # スタブが読む画像フォルダ(難易度別: level_0〜2)


@dataclass
class ProcessConfig:
    # 部品の探し方: "canny" (明るさの差でエッジを取り、全エッジを長方形で囲む。従来方式)
    #               "hsv"   (色で背景の青以外を切り出し、いちばん大きい塊を使う)
    #               "lab"   (画像の外周で測った背景色からの色の距離 → 大津の2値化 → いちばん大きい塊)
    #               "bgdiff"(部品を置く前に撮った背景画像との色の差 → 大津の2値化 → いちばん大きい塊)
    method: str = "canny"

    # 角度の求め方: "minarearect"(点群を囲む最小の長方形の長辺。従来方式)
    #               "pca"        (塊の面積全体のモーメントから主軸を出す)
    #               "hough"      (輪郭線から Hough で直線を取り、長さで重み付けした角度の多数決)
    # pca / hough のときも、中心はその角度で部品を囲んだ長方形の中心を使う。
    angle_method: str = "minarearect"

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

    # --- lab / bgdiff 方式(値はすべて推測値。難しいテスト画像14枚で試して決めた) ---
    lab_use_blur: bool = True                 # 色の差を測る前にカラー画像をぼかす(センサノイズ対策)
    lab_blur_ksize: tuple[int, int] = (5, 5)
    lab_border_px: int = 10                   # lab: 画像の外周何 px を背景色の見本にするか
    lab_l_weight: float = 0.5                 # 明るさ(L)の差の重み。影・ライトのむらに反応しにくくする
    lab_min_threshold: float = 12.0           # 色の距離のしきい値の下限(大津の値が小さすぎるとき用)
    lab_open_ksize: tuple[int, int] = (5, 5)
    lab_close_ksize: tuple[int, int] = (7, 7)
    bgdiff_image: Path | None = None          # bgdiff: 部品を置く前に同じ条件で撮った背景画像

    # --- 角度 hough(値はすべて推測値) ---
    hough_threshold: int = 30                 # 直線とみなす投票数
    hough_min_length: int = 40                # これより短い線分は使わない[px]
    hough_max_gap: int = 5                    # 線分の途切れをつなぐ最大の隙間[px]
    hough_window_deg: float = 5.0             # いちばん多い向きの ±何度の線分で平均を取るか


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
