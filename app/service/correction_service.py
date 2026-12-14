"""補正サービス。process の各処理を順に呼び、各段階をデバッグ用 PNG で残す。

部品の探し方は ProcessConfig.method で切り替える。
- "canny": gray →[blur]→ Canny → クロージング → 全エッジ点(または最大輪郭)
- "hsv"  : [カラーのままblur]→ HSV → 青ではない部分のマスク → オープニング/クロージング → いちばん大きい塊の輪郭
どちらも最後は minAreaRect → 長辺の角度 → 回転。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import ProcessConfig
from app.process import color_mask, preprocess, rotation
from app.utils.image_io import read_image, write_png


@dataclass
class CorrectionResult:
    name: str
    image: np.ndarray        # 回転後の画像(エッジが無ければ元画像)
    angle: float | None      # 長辺の角度[度]。エッジが無ければ None
    output_path: Path
    rect: rotation.RotatedRect | None = None  # 検出した長方形 ((中心x, 中心y), (幅, 高さ), 角度)
    method: str = "canny"


class CorrectionService:
    def __init__(self, config: ProcessConfig, run_dir: Path, save_debug: bool = True) -> None:
        self._cfg = config
        self._run_dir = Path(run_dir)
        self._debug_dir = self._run_dir / "debug"
        self._save_debug = save_debug

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    def _debug(self, name: str, step: str, img: np.ndarray) -> None:
        if self._save_debug:
            write_png(self._debug_dir / f"{name}_{step}.png", img)

    def _points_canny(self, name: str, img: np.ndarray) -> np.ndarray | None:
        cfg = self._cfg
        gray = preprocess.to_gray(img)
        self._debug(name, "01_gray", gray)

        if cfg.use_gaussian_blur:
            gray = preprocess.gaussian_blur(gray, cfg.gaussian_ksize)
            self._debug(name, "02_blur", gray)

        edges = preprocess.canny(gray, cfg.canny_threshold1, cfg.canny_threshold2)
        self._debug(name, "03_canny", edges)

        # エッジ画像にクロージングをかけ、途切れたエッジをつなぐ
        edges = preprocess.closing(edges, cfg.closing_ksize)
        self._debug(name, "04_closing", edges)

        if cfg.use_contours:
            return rotation.largest_contour_points(edges)
        return rotation.all_edge_points(edges)

    def _points_hsv(self, name: str, img: np.ndarray) -> np.ndarray | None:
        cfg = self._cfg
        src = img
        if cfg.hsv_use_blur:
            src = color_mask.blur_bgr(img, cfg.hsv_blur_ksize)
            self._debug(name, "01_blur", src)

        hsv = color_mask.to_hsv(src)
        mask = color_mask.part_mask(hsv, cfg.hsv_bg_lower, cfg.hsv_bg_upper)
        self._debug(name, "02_notblue", mask)

        mask = color_mask.opening(mask, cfg.hsv_open_ksize)
        mask = color_mask.closing(mask, cfg.hsv_close_ksize)
        self._debug(name, "03_morph", mask)

        blob = color_mask.largest_blob(mask)
        if blob is None:
            return None
        self._debug(name, "04_largest", blob)
        return color_mask.blob_outline_points(blob)

    def correct(self, name: str, img: np.ndarray) -> CorrectionResult:
        cfg = self._cfg
        self._debug(name, "00_original", img)

        if cfg.method == "canny":
            points = self._points_canny(name, img)
        elif cfg.method == "hsv":
            points = self._points_hsv(name, img)
        else:
            raise ValueError(f"未知の method: {cfg.method!r}(canny / hsv)")

        angle = None
        rect = None
        result = img
        if points is not None:
            rect = rotation.min_area_rect(points)
            angle = rotation.long_side_angle(rect)
            self._debug(name, "05_minarearect", rotation.draw_rect(img, rect))
            result = rotation.rotate(img, angle, rect[0])
            self._debug(name, "06_rotated", result)

        out = self._run_dir / f"{name}_rotated.png"
        write_png(out, result)
        return CorrectionResult(name=name, image=result, angle=angle, output_path=out,
                                rect=rect, method=cfg.method)

    def correct_all(self, images: list[tuple[str, np.ndarray]]) -> list[CorrectionResult]:
        return [self.correct(name, img) for name, img in images]

    def correct_files(self, paths: list[Path]) -> list[CorrectionResult]:
        return self.correct_all([(Path(p).stem, read_image(Path(p))) for p in paths])
