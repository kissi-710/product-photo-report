"""process/rotation.py(点群・minAreaRect・角度・回転)のテスト。"""
import unittest

import cv2
import numpy as np

from app.process import rotation
from tests.helpers import angle_diff


def box_points(angle, size=(120, 30), center=(100.0, 80.0)):
    return cv2.boxPoints((center, size, angle)).astype(np.float32)


class EdgePointsTest(unittest.TestCase):
    def test_all_edge_points(self):
        img = np.zeros((10, 10), np.uint8)
        img[2, 3] = 255
        img[5, 7] = 255
        pts = rotation.all_edge_points(img)
        self.assertEqual(sorted(map(tuple, pts.reshape(-1, 2))), [(3, 2), (7, 5)])

    def test_all_edge_points_empty(self):
        self.assertIsNone(rotation.all_edge_points(np.zeros((10, 10), np.uint8)))

    def test_largest_contour_points(self):
        img = np.zeros((60, 60), np.uint8)
        cv2.rectangle(img, (5, 5), (10, 10), 255, -1)
        cv2.rectangle(img, (20, 20), (50, 40), 255, -1)
        pts = rotation.largest_contour_points(img).reshape(-1, 2)
        self.assertGreaterEqual(pts[:, 0].min(), 20)
        self.assertIsNone(rotation.largest_contour_points(np.zeros((10, 10), np.uint8)))


class AngleTest(unittest.TestCase):
    def test_long_side_angle_known_values(self):
        for a in [0, 15, -30, 45, 70, -89, 89]:
            with self.subTest(angle=a):
                rect = rotation.min_area_rect(box_points(a))
                got = rotation.long_side_angle(rect)
                self.assertLess(angle_diff(got, a), 0.5)
                self.assertGreater(got, -90)
                self.assertLessEqual(got, 90)

    def test_vertical_is_90(self):
        rect = rotation.min_area_rect(box_points(90))
        self.assertAlmostEqual(rotation.long_side_angle(rect), 90.0, places=3)

    def test_draw_rect_does_not_modify_input(self):
        img = np.zeros((160, 200, 3), np.uint8)
        vis = rotation.draw_rect(img, rotation.min_area_rect(box_points(20)))
        self.assertEqual(np.count_nonzero(img), 0)
        self.assertGreater(np.count_nonzero(vis[..., 2]), 0)   # 赤で描かれている


class RotateTest(unittest.TestCase):
    def test_zero_angle_keeps_image(self):
        img = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
        out = rotation.rotate(img, 0, (30, 20))
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.array_equal(out, img))

    def test_rotated_part_becomes_horizontal(self):
        img = np.zeros((200, 260), np.uint8)
        cv2.fillPoly(img, [np.intp(box_points(30, (150, 30), (130, 100)))], 255)
        rect = rotation.min_area_rect(cv2.findNonZero(img))
        angle = rotation.long_side_angle(rect)
        out = rotation.rotate(img, angle, rect[0])
        after = rotation.long_side_angle(rotation.min_area_rect(cv2.findNonZero(out)))
        self.assertLess(angle_diff(after, 0), 1.0)
        # 部品の中心が出力画像の中心に来る
        (cx, cy), _, _ = rotation.min_area_rect(cv2.findNonZero(out))
        self.assertAlmostEqual(cx, out.shape[1] / 2, delta=2)
        self.assertAlmostEqual(cy, out.shape[0] / 2, delta=2)

    def test_off_center_rotation_keeps_whole_image(self):
        """回転の中心が画像の中心から外れていても、元画像の四隅が切れない(バグ修正の確認)。"""
        img = np.zeros((100, 200, 3), np.uint8)
        img[:4, :4] = (0, 0, 255)        # 左上に赤
        img[-4:, -4:] = (0, 255, 0)      # 右下に緑
        for center in [(150, 50), (20, 80), (100, 50)]:
            for angle in [30, -60, 90]:
                with self.subTest(center=center, angle=angle):
                    out = rotation.rotate(img, angle, center)
                    red = np.count_nonzero((out[..., 2] == 255) & (out[..., 1] == 0))
                    green = np.count_nonzero((out[..., 1] == 255) & (out[..., 2] == 0))
                    self.assertGreater(red, 0)
                    self.assertGreater(green, 0)


if __name__ == "__main__":
    unittest.main()
