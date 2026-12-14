"""process/preprocess.py(グレー化・ぼかし・Canny・クロージング)のテスト。"""
import unittest

import numpy as np

from app.process import preprocess
from tests.helpers import blue_background, part_image


class PreprocessTest(unittest.TestCase):
    def test_to_gray_shape(self):
        gray = preprocess.to_gray(part_image(0))
        self.assertEqual(gray.shape, (240, 320))
        self.assertEqual(gray.dtype, np.uint8)

    def test_gaussian_blur_keeps_shape_and_smooths(self):
        gray = np.zeros((50, 50), np.uint8)
        gray[25, 25] = 255
        out = preprocess.gaussian_blur(gray, (5, 5))
        self.assertEqual(out.shape, gray.shape)
        self.assertLess(out[25, 25], 255)       # 1点が周りに広がる
        self.assertGreater(out[25, 26], 0)

    def test_canny_finds_part_outline_only(self):
        edges = preprocess.canny(preprocess.to_gray(part_image(0)), 50, 150)
        self.assertGreater(np.count_nonzero(edges), 0)
        self.assertTrue(set(np.unique(edges)) <= {0, 255})
        # 一様な背景だけならエッジは出ない
        empty = preprocess.canny(preprocess.to_gray(blue_background()), 50, 150)
        self.assertEqual(np.count_nonzero(empty), 0)

    def test_closing_fills_small_gap(self):
        img = np.zeros((20, 40), np.uint8)
        img[10, 5:18] = 255
        img[10, 21:35] = 255                    # 3px の切れ目
        out = preprocess.closing(img, (5, 5))
        self.assertTrue(np.all(out[10, 5:35] == 255))


if __name__ == "__main__":
    unittest.main()
