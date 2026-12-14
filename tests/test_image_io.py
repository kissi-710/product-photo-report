"""utils/image_io.py(日本語パス対応の読み書き)のテスト。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.utils.image_io import read_image, write_png


class ImageIoTest(unittest.TestCase):
    def test_roundtrip_japanese_path(self):
        img = np.random.default_rng(0).integers(0, 255, (8, 10, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "日本語フォルダ" / "画像.png"     # 親フォルダも作られる
            write_png(path, img)
            self.assertTrue(np.array_equal(read_image(path), img))

    def test_read_broken_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "broken.png"
            p.write_bytes(b"not an image")
            with self.assertRaises(RuntimeError):
                read_image(p)


if __name__ == "__main__":
    unittest.main()
