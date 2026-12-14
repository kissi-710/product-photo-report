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
    use_gaussian_blur: bool = False   # ガウスぼかし: 実装済みだが無効化中
    use_contours: bool = False        # 輪郭抽出: 上手くいかず無効化中(全エッジ点を使う)
    gaussian_ksize: tuple[int, int] = (5, 5)
    closing_ksize: tuple[int, int] = (5, 5)
    canny_threshold1: int = 50
    canny_threshold2: int = 150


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
