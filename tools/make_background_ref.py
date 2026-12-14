"""bgdiff 方式の評価用に、難しいテスト画像(tools/make_difficult_sample.py)の「部品を置く前の背景画像」を作る。

実際の運用では、部品を置く前に同じカメラ設定・同じ照明で背景だけを1枚撮る想定。
それをまねて、各テスト画像と同じ乱数シードで背景を作り直す。

- 入る: 背景の色むら・ライトのむら(hotspot)、背景のライト反射(glare)、全体のボケ(blur)、ホコリ・糸くず(同じ位置)、センサノイズ(別の乱数)
- 入らない: 部品が原因で出るもの(影、床への映り込み、白飛びのにじみ、先端のボケ)
- 【推測】glare の位置はテスト画像の作り方の都合で部品の位置から決まっているが、実際にはライトと背景で決まるので背景画像にも出るとみなした。
- 【推測】ホコリは背景を撮ってから部品を置くまでに動かない、という一番うまくいく場合。実際には動くことがある。

使い方: python tools/make_background_ref.py [出力フォルダ]  (既定は保存せず、他のツールから background_images() を呼ぶ)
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


def background_images() -> dict[str, np.ndarray]:
    """テスト画像のファイル名 → 背景画像。"""
    return {mds.file_name(c): background_image(c, 100 + i) for i, c in enumerate(mds.CASES)}


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, img in background_images().items():
        ok, buf = cv2.imencode(".png", img)
        (out / f"bg_{name}").write_bytes(buf.tobytes())
        print(out / f"bg_{name}")


if __name__ == "__main__":
    main()
