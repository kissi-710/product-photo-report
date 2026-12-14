"""角度検出が難しいスタブ画像を作る(排気センサのノズル風の細長い金属部品・青背景・強いライト)。

使い方: python tools/make_difficult_sample.py [出力フォルダ(既定: asset/stub/difficult)]

- 画像は 640x480、背景は tools/make_sample.py と同じ青。
- 正解の角度は「部品の長軸が水平から何度傾いているか」。画像座標(y 下向き)で測り、
  -90 < 角度 <= 90 に収めている(rotation.long_side_angle と同じ向き・範囲)。
- 正解は出力フォルダの ground_truth.csv と、ファイル名の末尾(例: _a+35)に残す。
- 乱数は画像ごとに固定シードなので、何度実行しても同じ画像になる。
"""
from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 480
SS = 2  # アンチエイリアス用のスーパーサンプリング倍率
BG_BGR = np.array([200, 120, 40], np.float32) / 255  # 青背景(BGR)
METAL_BGR = np.array([170, 172, 178], np.float32) / 255  # ステンレス風の灰色

# ノズルの形(長さ方向の割合 0〜1 で区切る)。(開始, 終了, 半径px, 種類)
# 後ろのスリーブ → 六角ナット → フランジ → ねじ → 段 → 穴あき保護管 → 先端の面取り
NOZZLE = [
    (0.00, 0.08, 24, "cyl"),
    (0.08, 0.28, 40, "hex"),
    (0.28, 0.32, 35, "cyl"),
    (0.32, 0.54, 30, "thread"),
    (0.54, 0.59, 25, "cyl"),
    (0.59, 0.96, 21, "tube"),
    (0.96, 1.00, 21, "tip"),
]
LENGTH = 400  # 部品の全長 px


@dataclass
class Case:
    name: str
    angle: float                       # 正解角度[度](画像座標、時計回りが正)
    desc: str                          # 何が難しいか
    rim: tuple[float, float] = (0.35, 0.35)  # 輪郭(上側, 下側)が背景色に溶ける強さ 0〜1
    rim_span: tuple[float, float] = (0.0, 1.0)  # 溶け込みが起きる範囲(長さ方向の割合)
    light: float = 1.0                 # ライトの強さ(大きいほどハイライトが白飛び)
    spec_pos: float = -0.35            # ハイライトの位置(-1〜1、端に近いほど輪郭に寄る)
    bloom: float = 0.0                 # 白飛び部分のにじみ(背景側にも広がる)
    blur: float = 0.0                  # 全体のピンボケ(ガウスのσ px)
    depth_blur: float = 0.0            # 片側だけのボケ(先端側ほどボケる、σ px)
    shadow: float = 0.0                # 影の濃さ 0〜1
    shadow_offset: tuple[float, float] = (25.0, 30.0)
    reflection: float = 0.0            # 背景(床)への映り込みの濃さ 0〜1
    glare: float = 0.0                 # 背景に出るライトの反射(明るいもや)の強さ
    dust: bool = False                 # 背景のホコリ・糸くず
    hotspot: float = 0.25              # 背景中央の明るさムラ(強いライト)
    effects: list[str] = field(default_factory=list)


CASES = [
    Case("d01_clean", 20, "比較用(素直な画像)", effects=["clean"]),
    Case("d02_rim_one_side", 0, "片側の輪郭が背景と同じ明るさ(金属の縁に青背景が映り込む)",
         rim=(1.0, 0.3), rim_span=(0.30, 1.0), effects=["rim"]),
    Case("d03_rim_both", 90, "両側の輪郭が背景と同じ明るさ・縦向き",
         rim=(1.0, 0.9), effects=["rim"]),
    Case("d04_highlight_clip", 35, "強いハイライトが白飛びし輪郭まで広がって途切れる",
         light=2.6, spec_pos=-0.8, bloom=0.8, effects=["highlight", "bloom"]),
    Case("d05_rim_and_highlight", -1, "片側は背景に溶け、反対側は白飛びで輪郭が途切れる",
         rim=(0.3, 1.0), light=2.6, spec_pos=-0.8, bloom=0.8, effects=["rim", "highlight", "bloom"]),
    Case("d06_defocus", -60, "全体がピンボケで境界がぼやける", blur=4.0, effects=["blur"]),
    Case("d07_depth_blur", 89, "先端側だけボケる(被写界深度)・ほぼ縦", depth_blur=6.0,
         rim=(0.7, 0.7), effects=["depth_blur", "rim"]),
    Case("d08_shadow", -15, "影が背景側に長く伸びる", shadow=0.6, shadow_offset=(30, 40),
         effects=["shadow"]),
    Case("d09_reflection", 1, "背景(床)に部品が映り込む", reflection=0.5, effects=["reflection"]),
    Case("d10_glare", 60, "部品の横の背景にライトの反射(明るいもや)が出る", glare=0.9,
         light=1.8, effects=["glare", "highlight"]),
    Case("d11_dust", 45, "背景にホコリ・糸くずがある", dust=True, effects=["dust"]),
    Case("d12_mixed", -88, "全部入り(縁の溶け込み・白飛び・影・映り込み・ボケ)・ほぼ縦",
         rim=(1.0, 0.8), light=2.4, spec_pos=-0.75, bloom=0.6, blur=1.5, shadow=0.45,
         reflection=0.35, glare=0.5, effects=["rim", "highlight", "bloom", "blur", "shadow", "reflection", "glare"]),
    Case("d13_mixed", 2, "全部入り・ほぼ水平",
         rim=(0.9, 1.0), light=2.4, spec_pos=0.75, bloom=0.6, depth_blur=4.0, shadow=0.5,
         reflection=0.4, glare=0.6, dust=True,
         effects=["rim", "highlight", "bloom", "depth_blur", "shadow", "reflection", "glare", "dust"]),
    Case("d14_mixed", -55, "全部入り・斜め",
         rim=(1.0, 1.0), light=2.2, spec_pos=-0.7, bloom=0.5, blur=2.0, shadow=0.5,
         reflection=0.4, effects=["rim", "highlight", "bloom", "blur", "shadow", "reflection"]),
]


def normalize_angle(a: float) -> float:
    """-90 < a <= 90 に収める(長軸の向きは 180 度の違いを区別しない)。"""
    a = math.fmod(a, 180.0)
    if a > 90:
        a -= 180
    elif a <= -90:
        a += 180
    return a


def part_coords(cx: float, cy: float, angle: float):
    """スーパーサンプリングした各画素の、部品座標 (u: 長さ方向, v: 太さ方向) を返す。"""
    ys, xs = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32)
    xs = (xs + 0.5) / SS - cx
    ys = (ys + 0.5) / SS - cy
    t = math.radians(angle)
    u = xs * math.cos(t) + ys * math.sin(t)
    v = -xs * math.sin(t) + ys * math.cos(t)
    return u, v


def render_nozzle(u: np.ndarray, v: np.ndarray, case: Case, bg: np.ndarray):
    """ノズルを描いた色(BGR, 0〜1以上もあり)と不透明度マスクを返す。"""
    s = u / LENGTH + 0.5  # 0〜1(後ろ→先端)
    radius = np.zeros_like(u)
    kind = np.full(u.shape, -1, np.int8)
    for i, (a, b, r, k) in enumerate(NOZZLE):
        sel = (s >= a) & (s < b)
        if k == "thread":
            rr = r + 1.5 * np.sin(2 * np.pi * u / 5.0)   # ねじ山で輪郭がギザギザ
        elif k == "tip":
            rr = r - (s - a) / (b - a) * 7               # 先端の面取り
        else:
            rr = np.full_like(u, r)
        radius = np.where(sel, rr, radius)
        kind = np.where(sel, i, kind)
    mask = (kind >= 0) & (np.abs(v) < radius)
    n = np.clip(v / np.maximum(radius, 1), -1, 1)       # 太さ方向の位置 -1(上側)〜1(下側)

    # 円柱の陰影(上から照らす)+ハイライト
    facing = np.sqrt(np.clip(1 - n ** 2, 0, 1))
    diffuse = 0.30 + 0.55 * facing * (0.75 - 0.25 * n)
    spec_w = 0.12
    spec = case.light * 0.9 * np.exp(-((n - case.spec_pos) / spec_w) ** 2)
    spec2 = case.light * 0.25 * np.exp(-((n + case.spec_pos * 0.3) / 0.25) ** 2)

    for i, (_, _, _, k) in enumerate(NOZZLE):
        sel = kind == i
        if k == "hex":       # 六角ナットは面ごとに明るさが段になる
            face = np.where(n < -0.5, 0.55, np.where(n < 0.5, 0.95, 0.40))
            diffuse = np.where(sel, face, diffuse)
        elif k == "thread":  # ねじ山の明暗
            diffuse = np.where(sel, diffuse * (0.70 + 0.30 * np.sin(2 * np.pi * u / 5.0)), diffuse)
        elif k == "tube":    # 保護管の穴(暗い楕円)
            pitch = LENGTH * 0.37 / 4
            uu = (u + LENGTH / 2 - LENGTH * 0.59) % pitch - pitch / 2
            hole = (uu / 7) ** 2 + (n / 0.45) ** 2 < 1
            diffuse = np.where(sel & hole, 0.08, diffuse)
            spec = np.where(sel & hole, 0, spec)

    color = METAL_BGR * diffuse[..., None] + (spec + spec2)[..., None] * np.array([1.0, 1.0, 1.0], np.float32)

    # 縁(フレネル反射)に背景の青が映り込む。rim=1 なら縁は背景とほぼ同じ色になる
    a = np.clip((np.abs(n) - 0.35) / 0.6, 0, 1)
    edge_w = a * a * (3 - 2 * a)                         # 縁に近いほど 1(なめらかに)
    rim_k = np.where(n < 0, case.rim[0], case.rim[1])
    s0, s1 = case.rim_span
    span = np.clip((s - s0) / 0.05, 0, 1) * np.clip((s1 - s) / 0.05 + (s1 >= 1.0) * 1e3, 0, 1)
    w = (edge_w * rim_k * span)[..., None]
    color = color * (1 - w) + bg * w
    return color, mask.astype(np.float32)


def downsample(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def make_background(rng: np.random.Generator, case: Case) -> np.ndarray:
    ys, xs = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32) / SS
    bg = np.broadcast_to(BG_BGR, (H * SS, W * SS, 3)).copy()
    grad = (xs / W - 0.5) * 0.12
    hot = case.hotspot * np.exp(-(((xs - W * 0.45) / 260) ** 2 + ((ys - H * 0.4) / 200) ** 2))
    return bg * (1 + grad + hot)[..., None]


def add_dust(img: np.ndarray, rng: np.random.Generator, mask: np.ndarray) -> None:
    """部品から離れた背景にホコリ(点)と糸くず(細い曲線)を描く。"""
    far = cv2.dilate((mask > 0.01).astype(np.uint8), np.ones((60, 60), np.uint8)) == 0
    ys, xs = np.nonzero(far)
    for _ in range(6):
        i = rng.integers(len(xs))
        r = int(rng.integers(2, 5))
        c = (0.85, 0.85, 0.85) if rng.random() < 0.6 else (0.2, 0.2, 0.25)
        cv2.circle(img, (int(xs[i]), int(ys[i])), r, c, -1, cv2.LINE_AA)
    i = rng.integers(len(xs))
    x0, y0 = float(xs[i]), float(ys[i])
    pts = []
    ang = rng.uniform(0, 2 * np.pi)
    for _ in range(25):
        pts.append((x0, y0))
        ang += rng.normal(0, 0.25)
        x0 += 3 * math.cos(ang)
        y0 += 3 * math.sin(ang)
    cv2.polylines(img, [np.array(pts, np.int32)], False, (0.8, 0.8, 0.82), 1, cv2.LINE_AA)


def make_image(case: Case, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cx = W / 2 + rng.uniform(-25, 25)
    cy = H / 2 + rng.uniform(-15, 15)
    bg = make_background(rng, case)
    t = math.radians(case.angle)
    normal = np.array([-math.sin(t), math.cos(t)])  # 部品の太さ方向(画像座標)

    # 影: 部品の形をずらしてぼかし、背景を暗くする
    if case.shadow > 0:
        dx, dy = case.shadow_offset
        u, v = part_coords(cx + dx, cy + dy, case.angle)
        _, m = render_nozzle(u, v, case, bg)
        m = cv2.GaussianBlur(m, (0, 0), 14 * SS)
        bg = bg * (1 - case.shadow * m)[..., None]

    # 床への映り込み: 部品を太さ方向に鏡映した像を、薄くぼかして背景に重ねる
    if case.reflection > 0:
        off = 62  # 部品の下側の縁に接するくらいにずらす
        u, v = part_coords(cx + normal[0] * off, cy + normal[1] * off, case.angle)
        col, m = render_nozzle(u, -v, case, bg)
        col = cv2.GaussianBlur(col, (0, 0), 3 * SS)
        m = cv2.GaussianBlur(m, (0, 0), 3 * SS)
        a = (case.reflection * m)[..., None]
        bg = bg * (1 - a) + np.clip(col, 0, 1.2) * a

    # 背景のライト反射(部品の横に出る明るいもや)
    if case.glare > 0:
        ys, xs = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32) / SS
        gx, gy = cx - normal[0] * 55 + math.cos(t) * 60, cy - normal[1] * 55 + math.sin(t) * 60
        g = np.exp(-(((xs - gx) / 45) ** 2 + ((ys - gy) / 30) ** 2))
        bg = bg + case.glare * g[..., None] * np.array([1.0, 0.95, 0.9], np.float32)

    u, v = part_coords(cx, cy, case.angle)
    col, m = render_nozzle(u, v, case, bg)
    img = bg * (1 - m[..., None]) + col * m[..., None]
    mask = m

    # 白飛びのにじみ(ブルーム): 1 を超えた明るさをぼかして周囲(背景側も)に足す
    if case.bloom > 0:
        over = np.clip(img - 0.95, 0, None)
        img = img + case.bloom * cv2.GaussianBlur(over, (0, 0), 6 * SS) * 3

    img = downsample(img)
    mask = downsample(mask)

    if case.blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), case.blur)
    if case.depth_blur > 0:
        # 先端側(u が大きい側)ほど強くボケる
        u_small, _ = part_coords(cx, cy, case.angle)
        u_small = downsample(u_small)
        wgt = np.clip((u_small / LENGTH + 0.5 - 0.3) / 0.7, 0, 1)[..., None]
        img = img * (1 - wgt) + cv2.GaussianBlur(img, (0, 0), case.depth_blur) * wgt

    if case.dust:
        add_dust(img, rng, mask)

    img = img + rng.normal(0, 3 / 255, img.shape).astype(np.float32)  # センサノイズ
    return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


def file_name(case: Case) -> str:
    a = normalize_angle(case.angle)
    return f"{case.name}_a{a:+g}.png"


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "asset/stub/difficult")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, case in enumerate(CASES):
        img = make_image(case, seed=100 + i)
        name = file_name(case)
        ok, buf = cv2.imencode(".png", img)
        (out / name).write_bytes(buf.tobytes())
        rows.append({"file": name, "angle_deg": normalize_angle(case.angle),
                     "effects": " ".join(case.effects), "description": case.desc})
        print(out / name)
    with open(out / "ground_truth.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "angle_deg", "effects", "description"])
        w.writeheader()
        w.writerows(rows)
    print(out / "ground_truth.csv")


if __name__ == "__main__":
    main()
