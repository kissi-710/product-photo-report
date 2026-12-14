"""補正処理(CorrectionService)で画像フォルダの角度と長方形の中心を検出し、正解との誤差を表にする。

使い方: python tools/eval_angle.py [画像フォルダ(既定: asset/stub/level_1。level_2 なら asset/stub/level_2)]
       [--method canny|hsv|lab|bgdiff]
       [--angle minarearect|pca|hough] [--blur]

- フォルダ内の ground_truth.csv(file, angle_deg)を正解の角度として使う。
- 正解の中心は、ground_truth.csv に center_x, center_y があればそれを使う(level_2)。
  無ければ tools/make_difficult_sample.py で同じ乱数シードから部品の形(マスク)を作り直し、
  その minAreaRect の中心とする(asset/stub/level_1 のときだけ。他のフォルダでは中心の誤差は出さない)。
- 検出は app の設定(ProcessConfig の既定値)で行う。--method、--angle、--blur(canny 方式のガウスぼかしを有効にする)だけ切り替えられる。処理は変更しない。
- --method bgdiff の背景画像は tools/make_background_ref.py で作り直したもの(asset/stub/level_1 と level_2 のときだけ使える)。
- 結果は export/eval/<日時>/ に保存する(各段階のデバッグ PNG、result.csv、一覧画像 overview.png)。
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from app.config import AppConfig  # noqa: E402
from app.service import CorrectionService, create_correction_service, new_run_dir  # noqa: E402
from app.utils.image_io import read_image, write_png  # noqa: E402


def angle_error(detected: float, truth: float) -> float:
    """長軸の向きの差(180 度の違いは同じとみなす)。-90 < 誤差 <= 90。"""
    d = math.fmod(detected - truth, 180.0)
    if d > 90:
        d -= 180
    elif d <= -90:
        d += 180
    return d


def true_centers() -> dict[str, tuple[float, float]]:
    """make_difficult_sample.py の各画像について、部品の形だけを作り直して minAreaRect の中心を返す。"""
    import make_difficult_sample as mds  # tools/ にある

    centers = {}
    for i, case in enumerate(mds.CASES):
        rng = np.random.default_rng(100 + i)  # make_image と同じシード・同じ順で中心を引く
        cx = mds.W / 2 + rng.uniform(-25, 25)
        cy = mds.H / 2 + rng.uniform(-15, 15)
        u, v = mds.part_coords(cx, cy, case.angle)
        bg = np.zeros((mds.H * mds.SS, mds.W * mds.SS, 3), np.float32)
        _, m = mds.render_nozzle(u, v, case, bg)
        m = mds.downsample(m)
        pts = cv2.findNonZero((m >= 0.5).astype(np.uint8))
        (rx, ry), _, _ = cv2.minAreaRect(pts)
        centers[mds.file_name(case)] = (rx, ry)
    return centers


def evaluate(folder: Path, service: CorrectionService,
             backgrounds: dict[str, np.ndarray] | None = None,
             transform: Callable[[np.ndarray], np.ndarray] | None = None) -> list[dict]:
    """フォルダの全画像を処理し、1枚ずつ誤差をまとめた dict のリストを返す。

    backgrounds: ファイル名 → 背景画像(bgdiff 方式用。処理の前に service.set_background する)
    transform  : 処理の前に画像(と背景画像)にかける変換(露出・色の変化を試す用。形は変えないこと)
    """
    with open(folder / "ground_truth.csv", encoding="utf-8-sig") as f:
        truth = list(csv.DictReader(f))
    if truth and truth[0].get("center_x"):
        centers = {t["file"]: (float(t["center_x"]), float(t["center_y"])) for t in truth}
    elif folder.resolve() == (ROOT / "asset/stub/level_1").resolve():
        centers = true_centers()
    else:
        centers = {}

    rows = []
    for t in truth:
        path = folder / t["file"]
        img = read_image(path)
        if backgrounds is not None:
            bg = backgrounds[t["file"]]
            service.set_background(transform(bg) if transform else bg)
        if transform is not None:
            img = transform(img)
        res = service.correct(path.stem, img)
        gt = float(t["angle_deg"])
        err = None if res.angle is None else angle_error(res.angle, gt)
        c_err = None
        tc = centers.get(t["file"])
        if res.rect is not None and tc is not None:
            c_err = math.hypot(res.rect[0][0] - tc[0], res.rect[0][1] - tc[1])
        rows.append({
            "file": t["file"],
            "name": path.stem,
            "truth_deg": gt,
            "detected_deg": None if res.angle is None else round(res.angle, 2),
            "error_deg": None if err is None else round(err, 2),
            "truth_center": None if tc is None else (round(tc[0], 1), round(tc[1], 1)),
            "detected_center": None if res.rect is None else (round(res.rect[0][0], 1), round(res.rect[0][1], 1)),
            "center_error_px": None if c_err is None else round(c_err, 1),
            "effects": t.get("effects", ""),
            "description": t.get("description", ""),
            "_rect": res.rect,  # 検出した長方形(CSV には書かない)
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    """"_" で始まる列(作業用)は書かない。"""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if not k.startswith("_")],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def print_table(rows: list[dict]) -> None:
    print("| 画像 | 正解[度] | 検出[度] | 誤差[度] | 中心のずれ[px] |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        det = "検出なし" if r["detected_deg"] is None else f"{r['detected_deg']:+.2f}"
        err = "-" if r["error_deg"] is None else f"{r['error_deg']:+.2f}"
        cen = "-" if r["center_error_px"] is None else f"{r['center_error_px']:.1f}"
        print(f"| {r['file']} | {r['truth_deg']:+.1f} | {det} | {err} | {cen} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="角度と中心の誤差を測る")
    parser.add_argument("folder", nargs="?", default="asset/stub/level_1")
    parser.add_argument("--method", choices=["canny", "hsv", "lab", "bgdiff"], default=AppConfig().process.method)
    parser.add_argument("--angle", choices=["minarearect", "pca", "hough"], default=AppConfig().process.angle_method)
    parser.add_argument("--blur", action="store_true", help="canny 方式でガウスぼかしを有効にする")
    args = parser.parse_args()

    config = AppConfig()
    config.process.method = args.method
    config.process.angle_method = args.angle
    if args.blur:
        config.process.use_gaussian_blur = True
    config.output.root = config.output.root / "eval"
    service = create_correction_service(config, new_run_dir(config))
    backgrounds = None
    if args.method == "bgdiff":
        from make_background_ref import background_images  # tools/ にある
        backgrounds = background_images(Path(args.folder).name)
    rows = evaluate(Path(args.folder), service, backgrounds)
    write_csv(service.run_dir / "result.csv", rows)

    # 一覧画像: minAreaRect を描いたデバッグ画像(無ければ元画像)
    tiles = []
    for r in rows:
        dbg = service.run_dir / "debug" / f"{r['name']}_05_minarearect.png"
        tile = cv2.resize(read_image(dbg if dbg.exists() else Path(args.folder) / r["file"]), (320, 240))
        label = (f"{r['name'][:18]} gt{r['truth_deg']:+.0f} err{r['error_deg']:+.1f}"
                 if r["error_deg"] is not None else f"{r['name'][:18]} none")
        cv2.rectangle(tile, (0, 0), (320, 18), (0, 0, 0), -1)
        cv2.putText(tile, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(tile)
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    write_png(service.run_dir / "overview.png", sheet)

    print(f"方式: {args.method} / 角度: {args.angle}" + (" + ガウスぼかし" if args.blur and args.method == "canny" else ""))
    print_table(rows)
    print(f"\n保存先: {service.run_dir}")


if __name__ == "__main__":
    main()
