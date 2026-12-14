"""補正サービス。process の各処理を順に呼び、各段階をデバッグ用 PNG で残す。

部品の探し方は ProcessConfig.method で切り替える。
- "canny" : gray →[blur]→ Canny → クロージング → 全エッジ点(または最大輪郭)
- "hsv"   : [カラーのままblur]→ HSV → 青ではない部分のマスク → オープニング/クロージング → いちばん大きい塊の輪郭
- "lab"   : [blur]→ Lab → 外周の背景色からの色の距離 → 大津の2値化 → オープニング/クロージング → いちばん大きい塊
- "bgdiff": [blur]→ Lab → 背景画像(部品なし)との色の距離 → 大津の2値化 → 以下 lab と同じ
角度の求め方は ProcessConfig.angle_method で切り替える。
- "minarearect": 点群を囲む最小の長方形の長辺(従来)
- "pca"        : 塊(canny ではエッジ画像)のモーメントから主軸
- "hough"      : 輪郭線(canny ではエッジ画像)の直線を長さで重み付けして多数決
最後に長辺の角度 → 回転。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import ProcessConfig
from app.process import axis, color_distance, color_mask, preprocess, rotation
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
        self._background: np.ndarray | None = None
        if config.bgdiff_image is not None:
            self._background = read_image(Path(config.bgdiff_image))

    def set_background(self, img: np.ndarray) -> None:
        """bgdiff 方式で使う背景画像(部品を置く前に同じ条件で撮ったもの)を設定する。"""
        self._background = img

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    def _debug(self, name: str, step: str, img: np.ndarray) -> None:
        if self._save_debug:
            write_png(self._debug_dir / f"{name}_{step}.png", img)

    # _points_* は (minAreaRect などに渡す点群, 角度を出すのに使う2値画像) を返す。
    # 2値画像は canny ではエッジ画像、それ以外はいちばん大きい塊。

    def _points_canny(self, name: str, img: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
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
            return rotation.largest_contour_points(edges), edges
        return rotation.all_edge_points(edges), edges

    def _points_hsv(self, name: str, img: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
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

        return self._largest(name, mask)

    def _largest(self, name: str, mask: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        blob = color_mask.largest_blob(mask)
        if blob is None:
            return None, None
        self._debug(name, "04_largest", blob)
        return color_mask.blob_outline_points(blob), blob

    def _points_colordist(self, name: str, img: np.ndarray,
                          use_background: bool) -> tuple[np.ndarray | None, np.ndarray | None]:
        cfg = self._cfg
        src = img
        if cfg.lab_use_blur:
            src = color_mask.blur_bgr(img, cfg.lab_blur_ksize)
            self._debug(name, "01_blur", src)
        lab = color_distance.to_lab(src)

        if use_background:
            if self._background is None:
                raise ValueError("bgdiff 方式には背景画像が必要です(bgdiff_image または set_background)")
            bg = self._background
            if bg.shape != img.shape:
                raise ValueError(f"背景画像の大きさ {bg.shape} が撮影画像 {img.shape} と違います")
            if cfg.lab_use_blur:
                bg = color_mask.blur_bgr(bg, cfg.lab_blur_ksize)
            ref = color_distance.to_lab(bg)
        else:
            ref = color_distance.border_color(lab, cfg.lab_border_px)

        dist = color_distance.distance(lab, ref, cfg.lab_l_weight)
        self._debug(name, "02_distance", color_distance.to_view(dist))
        mask, _ = color_distance.threshold(dist, cfg.lab_min_threshold)
        self._debug(name, "02_threshold", mask)

        mask = color_mask.opening(mask, cfg.lab_open_ksize)
        mask = color_mask.closing(mask, cfg.lab_close_ksize)
        self._debug(name, "03_morph", mask)
        return self._largest(name, mask)

    def _rect(self, name: str, img: np.ndarray, points: np.ndarray,
              region: np.ndarray | None) -> rotation.RotatedRect:
        """角度の求め方に従って長方形を決める。pca / hough で角度が出せなければ minAreaRect に戻す。"""
        cfg = self._cfg
        angle = None
        if cfg.angle_method == "minarearect":
            pass
        elif cfg.angle_method == "pca":
            if region is not None:
                angle = axis.pca_angle(region)
        elif cfg.angle_method == "hough":
            # canny はエッジ画像そのもの、塊のときは塊の外側の輪郭線から直線を取る
            edges = region if cfg.method == "canny" else axis.outline_image(img.shape, points)
            angle, lines = axis.hough_angle(edges, cfg.hough_threshold, cfg.hough_min_length,
                                            cfg.hough_max_gap, cfg.hough_window_deg)
            if self._save_debug:
                self._debug(name, "05_hough", axis.draw_lines(img, lines))
        else:
            raise ValueError(f"未知の angle_method: {cfg.angle_method!r}(minarearect / pca / hough)")
        if angle is None:
            return rotation.min_area_rect(points)
        return axis.rect_at_angle(points, angle)

    def correct(self, name: str, img: np.ndarray) -> CorrectionResult:
        cfg = self._cfg
        self._debug(name, "00_original", img)

        if cfg.method == "canny":
            points, region = self._points_canny(name, img)
        elif cfg.method == "hsv":
            points, region = self._points_hsv(name, img)
        elif cfg.method == "lab":
            points, region = self._points_colordist(name, img, use_background=False)
        elif cfg.method == "bgdiff":
            points, region = self._points_colordist(name, img, use_background=True)
        else:
            raise ValueError(f"未知の method: {cfg.method!r}(canny / hsv / lab / bgdiff)")

        angle = None
        rect = None
        result = img
        if points is not None:
            rect = self._rect(name, img, points, region)
            angle = rotation.long_side_angle(rect)
            if self._save_debug:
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
