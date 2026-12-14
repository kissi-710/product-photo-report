"""level_2: level_1 よりさらに難しいスタブ画像を作る(排気センサのノズル風・青背景・強いライト)。

使い方: python tools/make_level2_sample.py [出力フォルダ(既定: asset/stub/level_2)]

level_1(tools/make_difficult_sample.py)の部品の形と描き方をそのまま使い、次を足す。
- 部品の一部に青い背景が大きく映り込み、色も明るさも背景とほぼ同じになる(色で切り出す方式でも苦戦する)
- 部品の一部が画像の端(撮影ボックスの端)で切れる/撮影ボックスの壁が写り込む
- ホコリ・糸くずが部品に接している
- 照明のムラ(白っぽく飛んだ背景)とケラレ(四隅が暗い)
- ピントずれ+ノイズ+白飛び+JPEG 圧縮の重ね合わせ
- 境界になりやすい角度(0・±0.5・45・±89.5・90 度など)
- 青背景の一部が青白く反射する(彩度が落ちて白に近い面): 部品から離れている/接している/部品より広い/筋状

正解の角度の決め方は level_1 と同じ(画像座標・時計回りが正・-90 < 角度 <= 90)。
ground_truth.csv には角度に加えて、画像内に写っている部品の形の minAreaRect の中心(center_x, center_y)も残す。
乱数は画像ごとに固定シードなので、何度実行しても同じ画像になる。
"""
from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_difficult_sample as base  # noqa: E402  (部品の形・陰影・背景は level_1 と共通)

W, H, SS = base.W, base.H, base.SS


@dataclass
class Case2(base.Case):
    offset: tuple[float, float] = (0.0, 0.0)  # 部品の中心を画像中央からずらす量 px(端で切らせる)
    blue_reflect: float = 0.0       # 部品の下側(太さ方向の + 側)に青背景が映り込む強さ 0〜1
    blue_span: tuple[float, float] = (0.30, 1.0)  # 映り込む範囲(長さ方向の割合)
    lint_touch: int = 0             # 部品に接する糸くずの本数
    specks_touch: int = 0           # 部品の縁に接するホコリの数
    vignette: float = 0.0           # ケラレ(四隅が暗くなる強さ 0〜1)
    washout: float = 0.0            # 照明ムラで背景が白っぽく飛ぶ強さ 0〜1
    wall: str = ""                  # 撮影ボックスの壁が写り込む辺("top"/"bottom"/"left"/"right")
    noise: float = 3.0              # センサノイズ(σ、0〜255 の単位)
    jpeg: int = 0                   # JPEG 圧縮の品質(0 なら圧縮しない)
    # 背景の青白い反射(楕円)。(長さ方向の位置, 太さ方向の位置, 長半径, 短半径, 傾き[度], 強さ 0〜1, 縁のぼけ 0〜1)
    # 位置は部品の中心からの px で、部品の向きに沿って測る。傾きは画像に対する角度(画像座標)。
    sheens: tuple = ()


CASES = [
    Case2("e01_blue_reflect", 0, "部品の下半分に青背景が映り込み、色も明るさも背景とほぼ同じ",
          rim=(0.8, 1.0), blue_reflect=0.9, effects=["blue_reflect", "rim"]),
    Case2("e02_blue_reflect", 90, "青の映り込み・縦向き(保護管側が背景に溶ける)",
          rim=(1.0, 1.0), blue_reflect=0.95, blue_span=(0.55, 1.0), effects=["blue_reflect", "rim"]),
    Case2("e03_cut_frame", 45, "先端が画像の端で切れる", offset=(190, 120), effects=["cut"]),
    Case2("e04_box_wall", -89.5, "撮影ボックスの壁(明るい灰色)が上端に写り、部品の後ろ側が画像の外へ出る",
          offset=(0, -110), wall="top", effects=["wall", "cut"]),
    Case2("e05_lint_touch", -45, "糸くず3本とホコリ6個が部品に接している",
          lint_touch=3, specks_touch=6, effects=["lint_touch", "dust_touch"]),
    Case2("e06_uneven_light", 0.5, "照明ムラで背景の一部が白っぽく飛び、四隅が暗い(ケラレ)",
          hotspot=0.6, washout=0.8, vignette=0.85, light=1.8, effects=["washout", "vignette"]),
    Case2("e07_blur_noise_clip", 89.5, "ピントずれ+強いノイズ+白飛び+JPEG 圧縮",
          blur=3.0, noise=9, light=2.8, spec_pos=-0.8, bloom=0.9, jpeg=55,
          effects=["blur", "noise", "highlight", "bloom", "jpeg"]),
    Case2("e08_dark_shadow", 30, "濃い影が先端の先まで斜めに長く伸びる",
          shadow=0.85, shadow_offset=(70, 45), effects=["shadow"]),
    Case2("e09_mixed", 0, "全部入り・0度(青の映り込み・糸くず・ムラ・ケラレ・白飛び・ノイズ)",
          rim=(1.0, 1.0), blue_reflect=0.85, lint_touch=2, specks_touch=4, hotspot=0.5, washout=0.6,
          vignette=0.7, light=2.4, spec_pos=-0.75, bloom=0.6, noise=7, jpeg=60, shadow=0.5,
          effects=["blue_reflect", "rim", "lint_touch", "dust_touch", "washout", "vignette", "highlight", "bloom", "noise", "jpeg", "shadow"]),
    Case2("e10_mixed", 90, "全部入り・90度・下端で切れる",
          rim=(1.0, 0.9), blue_reflect=0.8, lint_touch=2, specks_touch=3, offset=(30, 120),
          vignette=0.7, washout=0.5, light=2.4, spec_pos=0.75, bloom=0.6, blur=1.5, noise=7, jpeg=60,
          effects=["blue_reflect", "rim", "lint_touch", "dust_touch", "cut", "vignette", "washout", "highlight", "bloom", "blur", "noise", "jpeg"]),
    Case2("e11_mixed", 45, "全部入り・45度・壁の写り込み",
          rim=(1.0, 1.0), blue_reflect=0.85, lint_touch=3, wall="right", reflection=0.4,
          vignette=0.6, washout=0.6, light=2.2, spec_pos=-0.7, bloom=0.5, blur=2.0, noise=6, jpeg=60,
          effects=["blue_reflect", "rim", "lint_touch", "wall", "reflection", "vignette", "washout", "highlight", "bloom", "blur", "noise", "jpeg"]),
    Case2("e12_mixed", -0.5, "全部入り・-0.5度・濃い影と映り込み",
          rim=(0.9, 1.0), blue_reflect=0.8, specks_touch=5, lint_touch=1, shadow=0.7, shadow_offset=(40, 35),
          reflection=0.4, vignette=0.6, light=2.4, spec_pos=0.7, bloom=0.6, depth_blur=4.0, noise=8, jpeg=55,
          effects=["blue_reflect", "rim", "dust_touch", "lint_touch", "shadow", "reflection", "vignette", "highlight", "bloom", "depth_blur", "noise", "jpeg"]),
    Case2("e13_sheen_apart", 20, "部品から離れた背景に青白い反射(縁がややはっきり)",
          sheens=((40, -150, 120, 45, 15, 0.85, 0.25),), effects=["sheen_apart"]),
    Case2("e14_sheen_touch", -70, "部品に接して青白い反射が沿っている(縁が背景と溶ける)",
          rim=(0.9, 0.9), sheens=((30, 58, 170, 32, -70, 0.9, 0.35),), effects=["sheen_touch", "rim"]),
    Case2("e15_sheen_large", 0, "部品より大きい青白い反射の上に部品が載っている",
          rim=(1.0, 1.0), light=1.6, sheens=((-20, 15, 300, 130, 8, 0.9, 0.5),), effects=["sheen_large", "rim"]),
    Case2("e16_sheen_stripes", 90, "蛍光灯のような青白い反射の筋が画面を横切る(部品と交差)",
          sheens=((-60, -40, 520, 22, 35, 0.8, 0.4), (90, 60, 520, 16, 35, 0.7, 0.4)),
          effects=["sheen_stripes"]),
    Case2("e17_sheen_mixed", 45, "全部入り・45度(広い反射+接した反射+縁の溶け込み+白飛び+ノイズ)",
          rim=(1.0, 1.0), light=2.4, spec_pos=-0.75, bloom=0.5, noise=7, jpeg=60, blur=1.2,
          sheens=((0, 20, 260, 110, 30, 0.8, 0.5), (-120, -70, 90, 26, 45, 0.9, 0.3)),
          effects=["sheen_large", "sheen_touch", "rim", "highlight", "bloom", "noise", "jpeg", "blur"]),
]


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def add_sheens(bg: np.ndarray, cx: float, cy: float, case: Case2) -> np.ndarray:
    """背景の一部を青白く(彩度を落として白に近く)する。bg はスーパーサンプリング後の 0〜1 の float。"""
    if not case.sheens:
        return bg
    ys, xs = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32) / SS
    t = math.radians(case.angle)
    sheen_color = np.array([1.0, 0.96, 0.90], np.float32)  # BGR で少し青みのある白
    for along, across, a, b, rot, strength, soft in case.sheens:
        px = cx + along * math.cos(t) - across * math.sin(t)
        py = cy + along * math.sin(t) + across * math.cos(t)
        r = math.radians(rot)
        dx, dy = xs - px, ys - py
        p = (dx * math.cos(r) + dy * math.sin(r)) / a
        q = (-dx * math.sin(r) + dy * math.cos(r)) / b
        d = np.sqrt(p * p + q * q)
        alpha = strength * smoothstep((1 - d) / max(soft, 1e-3))
        bg = bg * (1 - alpha[..., None]) + sheen_color * alpha[..., None]
    return bg


def blue_reflection(col: np.ndarray, u: np.ndarray, v: np.ndarray, bg: np.ndarray, case: Case2) -> np.ndarray:
    """部品の + 側(下側)に青背景が映り込む。中心付近から縁にかけて背景色に近づく。"""
    s = u / base.LENGTH + 0.5
    s0, s1 = case.blue_span
    span = smoothstep((s - s0) / 0.06) * smoothstep((s1 - s) / 0.06 + (s1 >= 1.0) * 1e3)
    side = smoothstep((v + 2) / 14)  # 中心より少し上から下側へ
    w = (case.blue_reflect * span * side)[..., None]
    return col * (1 - w) + bg * 0.97 * w


def add_box_wall(img: np.ndarray, side: str) -> np.ndarray:
    """撮影ボックスの壁(明るい灰色、少しグラデーション)を画像の1辺に描き、壁の不透明度を返す(画像は 0〜1 の float)。"""
    h, w = img.shape[:2]
    depth = 60
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = {"top": ys, "bottom": h - 1 - ys, "left": xs, "right": w - 1 - xs}[side]
    along = {"top": xs, "bottom": xs, "left": ys, "right": ys}[side] / max(w, h)
    edge = depth + 6 * np.sin(along * 7)  # 壁の境目は少し波打つ(布や板のたわみ)
    a = smoothstep((edge - dist) / 4)[..., None]
    wall = np.stack([0.78 + 0.1 * (dist / depth), 0.80 + 0.1 * (dist / depth), 0.80 + 0.1 * (dist / depth)], -1)
    img[:] = img * (1 - a) + wall * a
    return a[..., 0]


def boundary_points(mask: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return np.vstack([c.reshape(-1, 2) for c in cs]) if cs else np.zeros((0, 2), int)


def add_touching_dust(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator, case: Case2) -> None:
    """部品の縁から外へ伸びる糸くずと、縁に接するホコリを描く。"""
    pts = boundary_points(mask)
    if len(pts) == 0:
        return
    gx = cv2.Sobel(cv2.GaussianBlur(mask, (0, 0), 3), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(mask, (0, 0), 3), cv2.CV_32F, 0, 1)
    for _ in range(case.lint_touch):
        x0, y0 = pts[rng.integers(len(pts))]
        ang = math.atan2(-gy[y0, x0], -gx[y0, x0]) + rng.normal(0, 0.5)  # 外向き
        x, y = float(x0), float(y0)
        line = []
        for _ in range(int(rng.integers(25, 45))):
            line.append((x, y))
            ang += rng.normal(0, 0.22)
            x += 3 * math.cos(ang)
            y += 3 * math.sin(ang)
        c = 0.75 + 0.1 * rng.random()
        cv2.polylines(img, [np.array(line, np.int32)], False, (c, c, c + 0.02), 1, cv2.LINE_AA)
    for _ in range(case.specks_touch):
        x0, y0 = pts[rng.integers(len(pts))]
        r = int(rng.integers(2, 5))
        dark = rng.random() < 0.5
        cv2.circle(img, (int(x0), int(y0)), r, (0.15, 0.15, 0.18) if dark else (0.9, 0.9, 0.9), -1, cv2.LINE_AA)


def make_image(case: Case2, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """画像(uint8 BGR)と、画像内に写っている部品の形(0〜1)を返す。"""
    rng = np.random.default_rng(seed)
    cx = W / 2 + case.offset[0] + rng.uniform(-10, 10)
    cy = H / 2 + case.offset[1] + rng.uniform(-8, 8)
    bg = base.make_background(rng, case)
    if case.washout > 0:  # 照明ムラ: ライト直下の背景が白っぽく飛ぶ
        ys, xs = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32) / SS
        g = np.exp(-(((xs - W * 0.3) / 150) ** 2 + ((ys - H * 0.3) / 110) ** 2))
        bg = bg + (case.washout * g)[..., None] * (1.05 - bg)
    bg = add_sheens(bg, cx, cy, case)
    t = math.radians(case.angle)
    normal = np.array([-math.sin(t), math.cos(t)])

    if case.shadow > 0:
        dx, dy = case.shadow_offset
        u, v = base.part_coords(cx + dx, cy + dy, case.angle)
        _, m = base.render_nozzle(u, v, case, bg)
        m = cv2.GaussianBlur(m, (0, 0), 14 * SS)
        bg = bg * (1 - case.shadow * np.clip(m * 1.3, 0, 1))[..., None]

    if case.reflection > 0:
        off = 62
        u, v = base.part_coords(cx + normal[0] * off, cy + normal[1] * off, case.angle)
        col, m = base.render_nozzle(u, -v, case, bg)
        col = cv2.GaussianBlur(col, (0, 0), 3 * SS)
        m = cv2.GaussianBlur(m, (0, 0), 3 * SS)
        bg = bg * (1 - case.reflection * m[..., None]) + np.clip(col, 0, 1.2) * case.reflection * m[..., None]

    if case.glare > 0:
        ys, xs = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32) / SS
        gx, gy = cx - normal[0] * 55 + math.cos(t) * 60, cy - normal[1] * 55 + math.sin(t) * 60
        g = np.exp(-(((xs - gx) / 45) ** 2 + ((ys - gy) / 30) ** 2))
        bg = bg + case.glare * g[..., None] * np.array([1.0, 0.95, 0.9], np.float32)

    u, v = base.part_coords(cx, cy, case.angle)
    col, m = base.render_nozzle(u, v, case, bg)
    if case.blue_reflect > 0:
        col = blue_reflection(col, u, v, bg, case)
    img = bg * (1 - m[..., None]) + col * m[..., None]

    if case.bloom > 0:
        over = np.clip(img - 0.95, 0, None)
        img = img + case.bloom * cv2.GaussianBlur(over, (0, 0), 6 * SS) * 3

    img = base.downsample(img)
    mask = base.downsample(m)

    if case.lint_touch or case.specks_touch:
        add_touching_dust(img, mask, rng, case)
    if case.blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), case.blur)
    if case.depth_blur > 0:
        us = base.downsample(u)
        wgt = np.clip((us / base.LENGTH + 0.5 - 0.3) / 0.7, 0, 1)[..., None]
        img = img * (1 - wgt) + cv2.GaussianBlur(img, (0, 0), case.depth_blur) * wgt
    if case.wall:
        wall_a = add_box_wall(img, case.wall)
        mask = mask * (1 - wall_a)  # 壁に隠れた部分は「写っていない」扱い
    if case.vignette > 0:  # ケラレ: 中心からの距離で暗くする
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((xs - W / 2) / (W / 2)) ** 2 + ((ys - H / 2) / (H / 2)) ** 2
        img = img * (1 - case.vignette * np.clip(r2 / 2, 0, 1) ** 1.5)[..., None]

    img = img + rng.normal(0, case.noise / 255, img.shape).astype(np.float32)
    out = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    if case.jpeg:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, case.jpeg])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out, mask


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "asset/stub/level_2")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, case in enumerate(CASES):
        img, mask = make_image(case, seed=200 + i)
        name = base.file_name(case)
        ok, buf = cv2.imencode(".png", img)
        (out / name).write_bytes(buf.tobytes())
        pts = cv2.findNonZero((mask > 0.5).astype(np.uint8))
        (ccx, ccy), _, _ = cv2.minAreaRect(pts)
        rows.append({"file": name, "angle_deg": base.normalize_angle(case.angle),
                     "center_x": round(ccx, 1), "center_y": round(ccy, 1),
                     "effects": " ".join(case.effects), "description": case.desc})
        print(out / name)
    with open(out / "ground_truth.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "angle_deg", "center_x", "center_y", "effects", "description"])
        w.writeheader()
        w.writerows(rows)
    print(out / "ground_truth.csv")


if __name__ == "__main__":
    main()
