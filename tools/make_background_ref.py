"""bgdiff 方式の評価用に、難しいテスト画像(level_1: tools/make_difficult_sample.py、
level_2: tools/make_level2_sample.py)の「部品を置く前の背景画像」を作る。

実際の運用では、部品を置く前に同じカメラ設定・同じ照明で背景だけを1枚撮る想定。
それをまねて、各テスト画像と同じ乱数シードで背景を作り直す。

- 入る: 背景の色むら・ライトのむら(hotspot)、背景のライト反射(glare)、全体のボケ(blur)、
  離れたホコリ・糸くず(level_1、同じ位置)、センサノイズ(別の乱数)。
  level_2 ではさらに照明ムラ(washout)、青白い反射(sheen)、撮影ボックスの壁、ケラレ、JPEG 圧縮。
- 入らない: 部品が原因で出るもの(影、床への映り込み、白飛びのにじみ、先端のボケ、部品の青の映り込み)、
  部品に接した糸くず・ホコリ(level_2。部品と一緒に持ち込まれたとみなす)。
- 【推測】glare の位置はテスト画像の作り方の都合で部品の位置から決まっているが、実際にはライトと背景で決まるので背景画像にも出るとみなした。
- 【推測】ホコリは背景を撮ってから部品を置くまでに動かない、という一番うまくいく場合。実際には動くことがある。

使い方: python tools/make_background_ref.py 出力フォルダ [level_1|level_2]  (既定は保存せず、他のツールから background_images() を呼ぶ)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_difficult_sample as mds  # noqa: E402


def background_image(case: "mds.Case", seed: int) -> np.ndarray:
    """make_image と同じ順で乱数を引き、部品だけ描かない背景画像を返す(BGR uint8)。"""
    rng = np.random.default_rng(seed)
    cx = mds.W / 2 + rng.uniform(-25, 25)
    cy = mds.H / 2 + rng.uniform(-15, 15)
    bg = mds.make_background(rng, case)
    t = math.radians(case.angle)
    normal = np.array([-math.sin(t), math.cos(t)])

    if case.glare > 0:
        ys, xs = np.mgrid[0:mds.H * mds.SS, 0:mds.W * mds.SS].astype(np.float32) / mds.SS
        gx, gy = cx - normal[0] * 55 + math.cos(t) * 60, cy - normal[1] * 55 + math.sin(t) * 60
        g = np.exp(-(((xs - gx) / 45) ** 2 + ((ys - gy) / 30) ** 2))
        bg = bg + case.glare * g[..., None] * np.array([1.0, 0.95, 0.9], np.float32)

    # ホコリの位置を同じにするため、部品の形(マスク)だけは作る
    u, v = mds.part_coords(cx, cy, case.angle)
    _, m = mds.render_nozzle(u, v, case, bg)
    img = mds.downsample(bg)
    mask = mds.downsample(m)
    if case.blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), case.blur)
    if case.dust:
        mds.add_dust(img, rng, mask)

    noise_rng = np.random.default_rng(seed + 10_000)  # ノイズは撮るたびに違うので別の乱数
    img = img + noise_rng.normal(0, 3 / 255, img.shape).astype(np.float32)
    return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


def background_image_level2(case, seed: int) -> np.ndarray:
    """make_level2_sample.make_image と同じ順で乱数を引き、部品だけ描かない背景画像を返す。"""
    import make_level2_sample as l2

    W, H, SS = l2.W, l2.H, l2.SS
    rng = np.random.default_rng(seed)
    cx = W / 2 + case.offset[0] + rng.uniform(-10, 10)
    cy = H / 2 + case.offset[1] + rng.uniform(-8, 8)
    bg = mds.make_background(rng, case)
    if case.washout > 0:
        ys, xs = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32) / SS
        g = np.exp(-(((xs - W * 0.3) / 150) ** 2 + ((ys - H * 0.3) / 110) ** 2))
        bg = bg + (case.washout * g)[..., None] * (1.05 - bg)
    bg = l2.add_sheens(bg, cx, cy, case)
    t = math.radians(case.angle)
    normal = np.array([-math.sin(t), math.cos(t)])
    if case.glare > 0:
        ys, xs = np.mgrid[0:H * SS, 0:W * SS].astype(np.float32) / SS
        gx, gy = cx - normal[0] * 55 + math.cos(t) * 60, cy - normal[1] * 55 + math.sin(t) * 60
        g = np.exp(-(((xs - gx) / 45) ** 2 + ((ys - gy) / 30) ** 2))
        bg = bg + case.glare * g[..., None] * np.array([1.0, 0.95, 0.9], np.float32)

    img = mds.downsample(bg)
    if case.blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), case.blur)
    if case.wall:
        l2.add_box_wall(img, case.wall)
    if case.vignette > 0:
        ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
        r2 = ((xs - W / 2) / (W / 2)) ** 2 + ((ys - H / 2) / (H / 2)) ** 2
        img = img * (1 - case.vignette * np.clip(r2 / 2, 0, 1) ** 1.5)[..., None]
    noise_rng = np.random.default_rng(seed + 10_000)
    img = img + noise_rng.normal(0, case.noise / 255, img.shape).astype(np.float32)
    out = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    if case.jpeg:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, case.jpeg])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return out


def background_images(level: str = "level_1") -> dict[str, np.ndarray]:
    """テスト画像のファイル名 → 背景画像。level は "level_1" か "level_2"。"""
    if level == "level_1":
        return {mds.file_name(c): background_image(c, 100 + i) for i, c in enumerate(mds.CASES)}
    if level == "level_2":
        import make_level2_sample as l2
        return {mds.file_name(c): background_image_level2(c, 200 + i) for i, c in enumerate(l2.CASES)}
    raise ValueError(f"背景画像を作れるのは level_1 / level_2 だけです: {level}")


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, img in background_images(sys.argv[2] if len(sys.argv) > 2 else "level_1").items():
        ok, buf = cv2.imencode(".png", img)
        (out / f"bg_{name}").write_bytes(buf.tobytes())
        print(out / f"bg_{name}")


if __name__ == "__main__":
    main()
