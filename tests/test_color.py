"""process/color_mask.py(HSV)と process/color_distance.py(Lab)のテスト。"""
import unittest

import numpy as np

from app.process import color_distance, color_mask
from tests.helpers import BLUE, GRAY, blue_background, part_image


class ColorMaskTest(unittest.TestCase):
    LOWER, UPPER = (90, 80, 40), (130, 255, 255)

    def test_part_mask_is_not_blue(self):
        img = part_image(0)
        mask = color_mask.part_mask(color_mask.to_hsv(img), self.LOWER, self.UPPER)
        self.assertEqual(mask[120, 160], 255)    # 部品の中心
        self.assertEqual(mask[5, 5], 0)          # 背景の青
        bg = color_mask.background_mask(color_mask.to_hsv(img), self.LOWER, self.UPPER)
        self.assertTrue(np.array_equal(bg, 255 - mask))

    def test_blur_bgr_keeps_shape(self):
        img = part_image(10)
        self.assertEqual(color_mask.blur_bgr(img, (5, 5)).shape, img.shape)

    def test_opening_removes_dots_closing_fills_holes(self):
        m = np.zeros((40, 40), np.uint8)
        m[10:30, 10:30] = 255
        m[20, 20] = 0            # 穴
        m[2, 2] = 255            # 点ノイズ
        opened = color_mask.opening(m, (3, 3))
        self.assertEqual(opened[2, 2], 0)
        closed = color_mask.closing(m, (3, 3))
        self.assertEqual(closed[20, 20], 255)

    def test_largest_blob(self):
        m = np.zeros((50, 50), np.uint8)
        m[2:6, 2:6] = 255
        m[20:40, 10:45] = 255
        blob = color_mask.largest_blob(m)
        self.assertEqual(blob[3, 3], 0)
        self.assertEqual(blob[30, 30], 255)
        self.assertIsNone(color_mask.largest_blob(np.zeros((10, 10), np.uint8)))

    def test_blob_outline_points(self):
        m = np.zeros((50, 50), np.uint8)
        m[20:40, 10:45] = 255
        pts = color_mask.blob_outline_points(m).reshape(-1, 2)
        self.assertEqual((pts[:, 0].min(), pts[:, 0].max()), (10, 44))
        self.assertEqual((pts[:, 1].min(), pts[:, 1].max()), (20, 39))
        self.assertIsNone(color_mask.blob_outline_points(np.zeros((10, 10), np.uint8)))


class ColorDistanceTest(unittest.TestCase):
    def test_to_lab_range(self):
        lab = color_distance.to_lab(part_image(0))
        self.assertEqual(lab.dtype, np.float32)
        self.assertGreaterEqual(lab[..., 0].min(), 0)
        self.assertLessEqual(lab[..., 0].max(), 100.01)

    def test_border_color_is_background(self):
        img = part_image(0)
        ref = color_distance.border_color(color_distance.to_lab(img), 10)
        bg = color_distance.to_lab(blue_background((1, 1)))[0, 0]
        self.assertTrue(np.allclose(ref, bg, atol=0.5))

    def test_border_color_rejects_bad_width(self):
        lab = color_distance.to_lab(part_image(0))
        with self.assertRaises(ValueError):
            color_distance.border_color(lab, 0)
        with self.assertRaises(ValueError):
            color_distance.border_color(lab, 200)

    def test_distance_and_l_weight(self):
        dark = np.zeros((1, 1, 3), np.uint8)
        light = np.full((1, 1, 3), 255, np.uint8)
        a, b = color_distance.to_lab(dark), color_distance.to_lab(light)[0, 0]
        full = color_distance.distance(a.copy(), b, 1.0)[0, 0]
        half = color_distance.distance(a.copy(), b, 0.5)[0, 0]
        self.assertAlmostEqual(full, 100, delta=1)   # 黒と白は L の差だけ
        self.assertAlmostEqual(half, full / 2, delta=0.5)
        # 背景画像(同じ大きさ)との距離も取れる
        img = part_image(0)
        d = color_distance.distance(color_distance.to_lab(img),
                                    color_distance.to_lab(blue_background()), 0.5)
        self.assertEqual(d[5, 5], 0)
        self.assertGreater(d[120, 160], 10)

    def test_threshold(self):
        dist = np.zeros((20, 20), np.float32)
        dist[5:15, 5:15] = 60
        mask, t = color_distance.threshold(dist, 12.0)
        self.assertGreaterEqual(t, 12.0)
        self.assertEqual(np.count_nonzero(mask), 100)
        # 差がほとんど無いときは下限のしきい値が効いて何も残らない
        mask, t = color_distance.threshold(np.full((20, 20), 3, np.float32), 12.0)
        self.assertEqual(t, 12.0)
        self.assertEqual(np.count_nonzero(mask), 0)

    def test_to_view(self):
        v = color_distance.to_view(np.array([[0, 5, 10]], np.float32))
        self.assertEqual(v.tolist(), [[0, 127, 255]])
        self.assertEqual(color_distance.to_view(np.zeros((2, 2), np.float32)).max(), 0)


if __name__ == "__main__":
    unittest.main()
