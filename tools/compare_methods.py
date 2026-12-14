"""3つの方式を同じ画像で動かし、途中画像・検出枠・誤差を並べた HTML を作る。

- canny      : 今のフロー(ぼかし無効 → Canny → クロージング → 全エッジ minAreaRect)
- canny_blur : canny にガウスぼかし(use_gaussian_blur=True)を入れたもの
- hsv        : 色で背景の青以外を切り出し、いちばん大きい塊 → minAreaRect

使い方: python tools/compare_methods.py [画像フォルダ(既定: asset/stub/difficult)]

- 出力: export/compare/<日時>/index.html(ブラウザで開くだけで見られる。画像は同じフォルダ内を相対パスで参照)
  - canny/, canny_blur/, hsv/ : 各方式のデバッグ PNG(service がそのまま保存したもの)と result.csv
  - frame/       : 検出枠(赤)・検出した中心(赤点)・正解の中心(緑の十字)を描いた画像
- 誤差の計算は tools/eval_angle.py と同じ(角度は長軸の向きの差、中心は minAreaRect の中心どうしの距離)。
- 処理の設定は ProcessConfig の既定値。VARIANTS に書いた項目だけ切り替える。
"""
from __future__ import annotations

import html
import sys
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from app.config import AppConfig  # noqa: E402
from app.service import create_correction_service  # noqa: E402
from app.utils.image_io import read_image, write_png  # noqa: E402
from eval_angle import evaluate, write_csv  # noqa: E402

# 比較する方式: 名前 → (見出し, ProcessConfig に上書きする値)
VARIANTS = {
    "canny": ("今のフロー(ぼかし無効 → Canny → クロージング → 全エッジ)", {"method": "canny", "use_gaussian_blur": False}),
    "canny_blur": ("今のフロー + ガウスぼかし有効", {"method": "canny", "use_gaussian_blur": True}),
    "hsv": ("HSV 方式(青以外 → 最大の塊)", {"method": "hsv"}),
}
METHODS = list(VARIANTS)
LABEL = {k: v[0] for k, v in VARIANTS.items()}
# HTML に並べる途中画像(デバッグ PNG の段階名, 見出し)
STEPS = {
    "canny": [("01_gray", "グレー"), ("03_canny", "Canny"), ("04_closing", "クロージング")],
    "canny_blur": [("02_blur", "ぼかし後"), ("03_canny", "Canny"), ("04_closing", "クロージング")],
    "hsv": [("02_notblue", "青ではない部分"), ("03_morph", "オープン/クローズ後"), ("04_largest", "最大の塊")],
}


def make_frame_image(src: Path, rect, row: dict, out: Path) -> None:
    vis = read_image(src)
    if rect is not None:
        cv2.drawContours(vis, [cv2.boxPoints(rect).astype(int)], 0, (0, 0, 255), 2)
        c = tuple(int(round(v)) for v in rect[0])
        cv2.circle(vis, c, 4, (0, 0, 255), -1)
    if row["truth_center"] is not None:
        t = tuple(int(round(v)) for v in row["truth_center"])
        cv2.drawMarker(vis, t, (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
    write_png(out, vis)


def fmt(v, spec: str, none: str = "-") -> str:
    return none if v is None else format(v, spec)


def summary(rows: list[dict]) -> dict:
    a = [abs(r["error_deg"]) for r in rows if r["error_deg"] is not None]
    c = [r["center_error_px"] for r in rows if r["center_error_px"] is not None]
    return {
        "n": len(rows), "found": len(a),
        "a_mean": sum(a) / len(a) if a else None, "a_max": max(a) if a else None,
        "a_over2": sum(1 for x in a if x > 2.0),
        "c_mean": sum(c) / len(c) if c else None, "c_max": max(c) if c else None,
    }


def err_class(v, warn: float, bad: float) -> str:
    if v is None:
        return "bad"
    v = abs(v)
    return "bad" if v > bad else "warn" if v > warn else "ok"


def build_html(folder: Path, results: dict[str, list[dict]], run: Path) -> str:
    e = html.escape
    out = ["<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>",
           "<title>方式比較: 今のフロー / ぼかし有効 / HSV</title><style>",
           "body{font-family:'Yu Gothic UI','Meiryo',sans-serif;margin:20px;background:#fafafa;color:#222}",
           "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px;text-align:right}",
           "th{background:#eee}td.l{text-align:left}",
           ".ok{background:#e6f4ea}.warn{background:#fff4ce}.bad{background:#fde2e1}",
           ".card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px;margin:18px 0}",
           ".row{display:flex;gap:6px;flex-wrap:wrap;align-items:flex-start;margin:6px 0}",
           "figure{margin:0;text-align:center;font-size:12px}figure img{width:240px;border:1px solid #ccc;cursor:zoom-in}",
           ".m{font-weight:bold;width:170px;font-size:13px}",
           "</style></head><body>",
           f"<h1>方式比較: 今のフロー / ぼかし有効 / HSV</h1><p>画像フォルダ: {e(str(folder))} / 作成: {datetime.now():%Y-%m-%d %H:%M}</p>",
           "<p>枠の画像: <span style='color:red'>赤</span>=検出した長方形と中心、<span style='color:green'>緑の十字</span>=正解の中心。"
           "角度の誤差は長軸の向きの差、中心のずれは長方形の中心どうしの距離。"
           "色: 角度 2度以下/中心 5px以下=緑、角度 5度以下/中心 15px以下=黄、それより大きい=赤(色分けの境目は目安として決めた値)。"
           "画像はクリックで原寸表示。</p>"]

    out.append("<h2>まとめ</h2><table><tr><th>方式</th><th>検出できた枚数</th><th>角度誤差 平均[度]</th>"
               "<th>角度誤差 最大[度]</th><th>2度を超えた枚数</th><th>中心のずれ 平均[px]</th><th>中心のずれ 最大[px]</th></tr>")
    for m in METHODS:
        s = summary(results[m])
        out.append(f"<tr><td class='l'>{e(LABEL[m])}</td><td>{s['found']}/{s['n']}</td>"
                   f"<td>{fmt(s['a_mean'], '.2f')}</td><td>{fmt(s['a_max'], '.2f')}</td><td>{s['a_over2']}</td>"
                   f"<td>{fmt(s['c_mean'], '.1f')}</td><td>{fmt(s['c_max'], '.1f')}</td></tr>")
    out.append("</table>")

    out.append("<h2>一覧</h2><table><tr><th>画像</th><th>正解[度]</th>")
    for m in METHODS:
        out.append(f"<th>{m} 検出[度]</th><th>{m} 誤差[度]</th><th>{m} 中心[px]</th>")
    out.append("<th>難しさ</th></tr>")
    base = results[METHODS[0]]
    for i, r0 in enumerate(base):
        out.append(f"<tr><td class='l'><a href='#{e(r0['name'])}'>{e(r0['file'])}</a></td><td>{r0['truth_deg']:+.1f}</td>")
        for m in METHODS:
            r = results[m][i]
            out.append(f"<td>{fmt(r['detected_deg'], '+.2f', '検出なし')}</td>"
                       f"<td class='{err_class(r['error_deg'], 2, 5)}'>{fmt(r['error_deg'], '+.2f')}</td>"
                       f"<td class='{err_class(r['center_error_px'], 5, 15)}'>{fmt(r['center_error_px'], '.1f')}</td>")
        out.append(f"<td class='l'>{e(r0['description'])}</td></tr>")
    out.append("</table>")

    def fig(path: str, cap: str) -> str:
        p = e(path)
        return f"<figure><a href='{p}' target='_blank'><img src='{p}' loading='lazy'></a><figcaption>{e(cap)}</figcaption></figure>"

    out.append("<h2>画像ごと</h2>")
    for i, r0 in enumerate(base):
        name = r0["name"]
        out.append(f"<div class='card' id='{e(name)}'><h3>{e(r0['file'])}</h3>"
                   f"<p>{e(r0['description'])} / 正解 {r0['truth_deg']:+.1f}度</p>")
        for m in METHODS:
            r = results[m][i]
            out.append(f"<div class='row'><div class='m'>{e(LABEL[m])}<br>"
                       f"<span class='{err_class(r['error_deg'], 2, 5)}'>角度 {fmt(r['error_deg'], '+.2f')}度</span><br>"
                       f"<span class='{err_class(r['center_error_px'], 5, 15)}'>中心 {fmt(r['center_error_px'], '.1f')}px</span></div>")
            for step, cap in STEPS[m]:
                p = run / m / "debug" / f"{name}_{step}.png"
                if p.exists():
                    out.append(fig(f"{m}/debug/{name}_{step}.png", cap))
            out.append(fig(f"frame/{m}_{name}.png", "検出枠"))
            out.append("</div>")
        out.append("</div>")
    out.append("</body></html>")
    return "\n".join(out)


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "asset/stub/difficult")
    config = AppConfig()
    run = config.output.root / "compare" / datetime.now().strftime("%Y%m%d_%H%M%S")

    results: dict[str, list[dict]] = {}
    for m in METHODS:
        cfg = AppConfig()
        for key, value in VARIANTS[m][1].items():
            setattr(cfg.process, key, value)
        service = create_correction_service(cfg, run / m)
        rows = evaluate(folder, service)
        write_csv(run / m / "result.csv", rows)
        for r in rows:
            make_frame_image(folder / r["file"], r["_rect"], r, run / "frame" / f"{m}_{r['name']}.png")
        results[m] = rows

    index = run / "index.html"
    index.write_text(build_html(folder, results, run), encoding="utf-8")
    for m in METHODS:
        s = summary(results[m])
        print(f"{m}: 角度誤差 平均{fmt(s['a_mean'], '.2f')} 最大{fmt(s['a_max'], '.2f')}度 / "
              f"中心 平均{fmt(s['c_mean'], '.1f')} 最大{fmt(s['c_max'], '.1f')}px")
    print(f"HTML: {index}")


if __name__ == "__main__":
    main()
