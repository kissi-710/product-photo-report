"""複数の方式を同じ画像で動かし、途中画像・検出枠・誤差を並べた HTML を作る。

方式は VARIANTS を参照(今のフロー・ぼかし有効・HSV・Lab 色距離・背景差分・HSV+PCA・HSV+Hough・背景差分+PCA)。

使い方: python tools/compare_methods.py [画像フォルダ ...(既定: asset/stub/level_1 asset/stub/level_2)] [--no-stress]

- 出力: export/compare/<日時>/index.html(ブラウザで開くだけで見られる。画像は同じフォルダ内を相対パスで参照)
  - <フォルダ名>/<方式>/ : 各方式のデバッグ PNG(service がそのまま保存したもの)と result.csv
  - <フォルダ名>/frame/  : 検出枠(赤)・検出した中心(赤点)・正解の中心(緑の十字)を描いた画像
- 誤差の計算は tools/eval_angle.py と同じ(角度は長軸の向きの差、中心は長方形の中心どうしの距離)。
- 処理の設定は ProcessConfig の既定値。VARIANTS に書いた項目だけ切り替える。
- bgdiff の背景画像は tools/make_background_ref.py で作り直したもの(level_1 / level_2 のみ)。
- 撮影条件の変化への強さ(STRESS): 画像と背景画像の両方に露出・色の変化をかけて同じ評価をする。
  【推測】変化の量は、カメラの自動露出・自動ホワイトバランスが動いたときを想定して決めた値。実機では未確認。
"""
from __future__ import annotations

import argparse
import html
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from app.config import AppConfig  # noqa: E402
from app.service import create_correction_service  # noqa: E402
from app.utils.image_io import read_image, write_png  # noqa: E402
from eval_angle import evaluate, write_csv  # noqa: E402
from make_background_ref import background_images  # noqa: E402

# 比較する方式: 名前 → (見出し, ProcessConfig に上書きする値)
VARIANTS = {
    "canny": ("今のフロー(ぼかし無効 → Canny → クロージング → 全エッジ)",
              {"method": "canny", "use_gaussian_blur": False}),
    "canny_blur": ("今のフロー + ガウスぼかし有効", {"method": "canny", "use_gaussian_blur": True}),
    "hsv": ("HSV(青以外 → 最大の塊 → 最小の長方形)", {"method": "hsv"}),
    "lab": ("新: Lab 色距離(外周の背景色との差 → 大津 → 最大の塊)", {"method": "lab"}),
    "bgdiff": ("新: 背景差分(部品なしの背景画像との色の差 → 大津 → 最大の塊)", {"method": "bgdiff"}),
    "hsv_pca": ("新: HSV + PCA 主軸(塊の面積全体の向き)", {"method": "hsv", "angle_method": "pca"}),
    "hsv_hough": ("新: HSV + Hough(輪郭の直線の多数決)", {"method": "hsv", "angle_method": "hough"}),
    "bgdiff_pca": ("新: 背景差分 + PCA 主軸", {"method": "bgdiff", "angle_method": "pca"}),
}
METHODS = list(VARIANTS)
LABEL = {k: v[0] for k, v in VARIANTS.items()}
# HTML に並べる途中画像(デバッグ PNG の段階名, 見出し)
_HSV = [("02_notblue", "青ではない部分"), ("04_largest", "最大の塊")]
_DIST = [("02_distance", "色の距離"), ("02_threshold", "大津で2値化"), ("04_largest", "最大の塊")]
STEPS = {
    "canny": [("01_gray", "グレー"), ("03_canny", "Canny"), ("04_closing", "クロージング")],
    "canny_blur": [("02_blur", "ぼかし後"), ("03_canny", "Canny"), ("04_closing", "クロージング")],
    "hsv": _HSV,
    "lab": _DIST,
    "bgdiff": _DIST,
    "hsv_pca": _HSV,
    "hsv_hough": _HSV + [("05_hough", "Hough の線分")],
    "bgdiff_pca": _DIST,
}


def _warm(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32) * np.array([0.8, 1.0, 1.2], np.float32)  # BGR: 青を下げ赤を上げる
    return np.clip(f, 0, 255).astype(np.uint8)


def _desat(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    return np.clip(0.5 * img.astype(np.float32) + 0.5 * gray, 0, 255).astype(np.uint8)


# 撮影条件の変化(名前 → (見出し, 画像の変換))。値はすべて推測値。
STRESS = {
    "dark": ("暗め(露出 -40%)", lambda im: (im.astype(np.float32) * 0.6).astype(np.uint8)),
    "bright": ("明るめ(露出 +30%、白飛びが増える)",
               lambda im: np.clip(im.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)),
    "warm": ("色温度ずれ(青 -20%、赤 +20%)", _warm),
    "desat": ("彩度が半分", _desat),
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


def build_html(sections: list[dict], run: Path) -> str:
    """sections: [{"folder": Path, "key": 出力フォルダ名, "results": {方式: rows}, "stress": {条件: {方式: rows}}}]"""
    e = html.escape
    out = ["<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>",
           "<title>姿勢補正の方式比較</title><style>",
           "body{font-family:'Yu Gothic UI','Meiryo',sans-serif;margin:20px;background:#fafafa;color:#222}",
           "table{border-collapse:collapse;margin:8px 0;font-size:13px}td,th{border:1px solid #ccc;padding:3px 6px;text-align:right}",
           "th{background:#eee}td.l{text-align:left}",
           ".ok{background:#e6f4ea}.warn{background:#fff4ce}.bad{background:#fde2e1}",
           ".card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px;margin:18px 0}",
           ".row{display:flex;gap:6px;flex-wrap:wrap;align-items:flex-start;margin:6px 0}",
           "figure{margin:0;text-align:center;font-size:12px}figure img{width:220px;border:1px solid #ccc;cursor:zoom-in}",
           ".m{font-weight:bold;width:190px;font-size:13px}",
           "nav a{margin-right:12px}",
           "</style></head><body>",
           f"<h1>姿勢補正の方式比較</h1><p>作成: {datetime.now():%Y-%m-%d %H:%M}</p>",
           "<nav>" + "".join(f"<a href='#sec-{e(sec['key'])}'>{e(str(sec['folder']))}</a>" for sec in sections) + "</nav>",
           "<p>枠の画像: <span style='color:red'>赤</span>=検出した長方形と中心、<span style='color:green'>緑の十字</span>=正解の中心。"
           "角度の誤差は長軸の向きの差、中心のずれは長方形の中心どうしの距離。"
           "色: 角度 2度以下/中心 5px以下=緑、角度 5度以下/中心 15px以下=黄、それより大きい=赤(色分けの境目は目安として決めた値)。"
           "画像はクリックで原寸表示。</p>",
           "<p>方式の説明:</p><ul>" + "".join(f"<li><b>{e(m)}</b>: {e(LABEL[m])}</li>" for m in METHODS) + "</ul>",
           "<p>背景差分(bgdiff)の背景画像は、テスト画像と同じ乱数で部品だけ描かずに作り直したもの(影・映り込み・部品に接したゴミは入らない)。"
           "実際は部品を置く前に同じ設定で1枚撮る運用が必要。</p>"]

    def fig(path: str, cap: str) -> str:
        p = e(path)
        return f"<figure><a href='{p}' target='_blank'><img src='{p}' loading='lazy'></a><figcaption>{e(cap)}</figcaption></figure>"

    for sec in sections:
        key, results = sec["key"], sec["results"]
        out.append(f"<h2 id='sec-{e(key)}'>{e(str(sec['folder']))}</h2>")
        out.append("<h3>まとめ</h3><table><tr><th>方式</th><th>検出</th><th>角度誤差 平均[度]</th>"
                   "<th>角度誤差 最大[度]</th><th>2度超え</th><th>中心 平均[px]</th><th>中心 最大[px]</th></tr>")
        for m in METHODS:
            st = summary(results[m])
            out.append(f"<tr><td class='l'><b>{e(m)}</b></td><td>{st['found']}/{st['n']}</td>"
                       f"<td class='{err_class(st['a_mean'], 2, 5)}'>{fmt(st['a_mean'], '.2f')}</td>"
                       f"<td class='{err_class(st['a_max'], 2, 5)}'>{fmt(st['a_max'], '.2f')}</td><td>{st['a_over2']}</td>"
                       f"<td>{fmt(st['c_mean'], '.1f')}</td><td>{fmt(st['c_max'], '.1f')}</td></tr>")
        out.append("</table>")

        if sec["stress"]:
            out.append("<h3>撮影条件を変えたとき(角度誤差 平均 / 最大 [度]、2度超えの枚数)</h3>"
                       "<p>画像と背景画像の両方に同じ変化をかけた。変化の量は推測値。</p>"
                       "<table><tr><th>方式</th><th>そのまま</th>"
                       + "".join(f"<th>{e(STRESS[c][0])}</th>" for c in sec["stress"]) + "</tr>")
            for m in METHODS:
                cells = []
                for rows in [results[m]] + [sec["stress"][c][m] for c in sec["stress"]]:
                    st = summary(rows)
                    miss = st["n"] - st["found"]
                    cells.append(f"<td class='{err_class(st['a_max'], 2, 5)}'>{fmt(st['a_mean'], '.2f')} / "
                                 f"{fmt(st['a_max'], '.1f')}({st['a_over2']}枚"
                                 + (f"、検出なし{miss}" if miss else "") + ")</td>")
                out.append(f"<tr><td class='l'><b>{e(m)}</b></td>{''.join(cells)}</tr>")
            out.append("</table>")

        out.append("<h3>一覧(角度誤差[度] / 中心のずれ[px])</h3><table><tr><th>画像</th><th>正解[度]</th>"
                   + "".join(f"<th>{e(m)}</th>" for m in METHODS) + "<th>難しさ</th></tr>")
        base = results[METHODS[0]]
        for i, r0 in enumerate(base):
            out.append(f"<tr><td class='l'><a href='#{e(key)}-{e(r0['name'])}'>{e(r0['file'])}</a></td>"
                       f"<td>{r0['truth_deg']:+.1f}</td>")
            for m in METHODS:
                r = results[m][i]
                out.append(f"<td class='{err_class(r['error_deg'], 2, 5)}'>{fmt(r['error_deg'], '+.2f', '検出なし')}"
                           f" / {fmt(r['center_error_px'], '.0f')}</td>")
            out.append(f"<td class='l'>{e(r0['description'])}</td></tr>")
        out.append("</table>")

        out.append("<h3>画像ごと</h3>")
        for i, r0 in enumerate(base):
            name = r0["name"]
            out.append(f"<div class='card' id='{e(key)}-{e(name)}'><h3>{e(r0['file'])}</h3>"
                       f"<p>{e(r0['description'])} / 正解 {r0['truth_deg']:+.1f}度</p>")
            for m in METHODS:
                r = results[m][i]
                out.append(f"<div class='row'><div class='m'>{e(m)}<br>"
                           f"<span class='{err_class(r['error_deg'], 2, 5)}'>角度 {fmt(r['error_deg'], '+.2f')}度</span><br>"
                           f"<span class='{err_class(r['center_error_px'], 5, 15)}'>中心 {fmt(r['center_error_px'], '.1f')}px</span></div>")
                for step, cap in STEPS[m]:
                    p = run / key / m / "debug" / f"{name}_{step}.png"
                    if p.exists():
                        out.append(fig(f"{key}/{m}/debug/{name}_{step}.png", cap))
                out.append(fig(f"{key}/frame/{m}_{name}.png", "検出枠"))
                out.append("</div>")
            out.append("</div>")
    out.append("</body></html>")
    return "\n".join(out)


def run_methods(folder: Path, out_dir: Path | None, backgrounds, transform=None) -> dict[str, list[dict]]:
    """全方式で folder を評価する。out_dir が None ならデバッグ PNG を保存しない(条件を変えた評価用)。"""
    results = {}
    for m in METHODS:
        cfg = AppConfig()
        for key, value in VARIANTS[m][1].items():
            setattr(cfg.process, key, value)
        if out_dir is None:
            cfg.output.save_debug = False
        run_dir = (out_dir / m) if out_dir else Path("export/compare/_tmp")
        service = create_correction_service(cfg, run_dir)
        bgs = backgrounds if cfg.process.method == "bgdiff" else None
        rows = evaluate(folder, service, bgs, transform)
        if out_dir is not None:
            write_csv(out_dir / m / "result.csv", rows)
            for r in rows:
                make_frame_image(folder / r["file"], r["_rect"], r, out_dir / "frame" / f"{m}_{r['name']}.png")
        results[m] = rows
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="姿勢補正の方式を比べる HTML を作る")
    parser.add_argument("folders", nargs="*", type=Path,
                        default=[Path("asset/stub/level_1"), Path("asset/stub/level_2")])
    parser.add_argument("--no-stress", action="store_true", help="撮影条件を変えた評価をしない")
    args = parser.parse_args()

    run = AppConfig().output.root / "compare" / datetime.now().strftime("%Y%m%d_%H%M%S")
    sections = []
    for folder in args.folders:
        key = folder.name
        backgrounds = background_images(key)
        results = run_methods(folder, run / key, backgrounds)
        stress = {}
        if not args.no_stress:
            for c, (_, fn) in STRESS.items():
                stress[c] = run_methods(folder, None, backgrounds, fn)
        sections.append({"folder": folder, "key": key, "results": results, "stress": stress})

        print(f"== {folder}")
        for m in METHODS:
            st = summary(results[m])
            line = (f"{m:11s}: 角度 平均{fmt(st['a_mean'], '.2f')} 最大{fmt(st['a_max'], '.2f')}度 "
                    f"2度超え{st['a_over2']} / 中心 平均{fmt(st['c_mean'], '.1f')} 最大{fmt(st['c_max'], '.1f')}px")
            for c in stress:
                s2 = summary(stress[c][m])
                line += f" | {c} {fmt(s2['a_mean'], '.2f')}/{fmt(s2['a_max'], '.1f')}({s2['a_over2']})"
            print(line)

    index = run / "index.html"
    index.write_text(build_html(sections, run), encoding="utf-8")
    print(f"HTML: {index}")


if __name__ == "__main__":
    main()
