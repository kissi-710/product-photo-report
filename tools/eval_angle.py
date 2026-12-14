"""今の補正処理(CorrectionService)で画像フォルダの角度を検出し、正解との誤差を表にする。

使い方: python tools/eval_angle.py [画像フォルダ(既定: asset/stub/level_1)。level_2 なら asset/stub/level_2]

- フォルダ内の ground_truth.csv(file, angle_deg)を正解として使う。
- 検出は app の設定(ProcessConfig の既定値)そのままで行う。処理は変更しない。
- 結果は export/eval_<日時>/ に保存する(各段階のデバッグ PNG、result.csv、一覧画像 overview.png)。
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import AppConfig  # noqa: E402
from app.service import create_correction_service, new_run_dir  # noqa: E402
from app.utils.image_io import read_image, write_png  # noqa: E402


def angle_error(detected: float, truth: float) -> float:
    """長軸の向きの差(180 度の違いは同じとみなす)。-90 < 誤差 <= 90。"""
    d = math.fmod(detected - truth, 180.0)
    if d > 90:
        d -= 180
    elif d <= -90:
        d += 180
    return d


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "asset/stub/level_1")
    with open(folder / "ground_truth.csv", encoding="utf-8-sig") as f:
        truth = list(csv.DictReader(f))

    config = AppConfig()
    config.output.root = config.output.root / "eval"
    service = create_correction_service(config, new_run_dir(config))

    rows = []
    tiles = []
    for t in truth:
        path = folder / t["file"]
        name = path.stem
        res = service.correct(name, read_image(path))
        gt = float(t["angle_deg"])
        err = None if res.angle is None else angle_error(res.angle, gt)
        rows.append({"file": t["file"], "truth_deg": gt,
                     "detected_deg": None if res.angle is None else round(res.angle, 2),
                     "error_deg": None if err is None else round(err, 2),
                     "effects": t.get("effects", "")})
        # 一覧画像用: minAreaRect を描いたデバッグ画像(無ければ元画像)
        dbg = service.run_dir / "debug" / f"{name}_05_minarearect.png"
        tile = read_image(dbg) if dbg.exists() else read_image(path)
        tile = cv2.resize(tile, (320, 240))
        label = f"{name[:18]} gt{gt:+.0f} err{err:+.1f}" if err is not None else f"{name[:18]} 検出なし"
        cv2.rectangle(tile, (0, 0), (320, 18), (0, 0, 0), -1)
        cv2.putText(tile, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(tile)

    with open(service.run_dir / "result.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    write_png(service.run_dir / "overview.png", sheet)

    print("| 画像 | 正解[度] | 検出[度] | 誤差[度] |")
    print("|---|---:|---:|---:|")
    for r in rows:
        det = "検出なし" if r["detected_deg"] is None else f"{r['detected_deg']:+.2f}"
        err = "-" if r["error_deg"] is None else f"{r['error_deg']:+.2f}"
        print(f"| {r['file']} | {r['truth_deg']:+.1f} | {det} | {err} |")
    print(f"\n保存先: {service.run_dir}")


if __name__ == "__main__":
    main()
