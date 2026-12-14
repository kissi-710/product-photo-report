"""補正サービス。process の各処理を順に呼び、各段階をデバッグ用 PNG で残す。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import ProcessConfig
from app.process import preprocess, rotation
from app.utils.image_io import read_image, write_png


@dataclass
class CorrectionResult:
    name: str
    image: np.ndarray        # 回転後の画像(エッジが無ければ元画像)
    angle: float | None      # 長辺の角度[度]。エッジが無ければ None
    output_path: Path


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

    def correct(self, name: str, img: np.ndarray) -> CorrectionResult:
        cfg = self._cfg
        self._debug(name, "00_original", img)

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
            points = rotation.largest_contour_points(edges)
        else:
            points = rotation.all_edge_points(edges)

        angle = None
        result = img
        if points is not None:
            rect = rotation.min_area_rect(points)
            angle = rotation.long_side_angle(rect)
            self._debug(name, "05_minarearect", rotation.draw_rect(img, rect))
            result = rotation.rotate(img, angle, rect[0])
            self._debug(name, "06_rotated", result)

        out = self._run_dir / f"{name}_rotated.png"
        write_png(out, result)
        return CorrectionResult(name=name, image=result, angle=angle, output_path=out)

    def correct_all(self, images: list[tuple[str, np.ndarray]]) -> list[CorrectionResult]:
        return [self.correct(name, img) for name, img in images]

    def correct_files(self, paths: list[Path]) -> list[CorrectionResult]:
        return self.correct_all([(Path(p).stem, read_image(Path(p))) for p in paths])
