"""process/axis.py(PCA・Hough・角度を固定した長方形)のテスト。"""
import unittest

import cv2
import numpy as np

from app.process import axis, rotation
from tests.helpers import angle_diff


def filled(angle, size=(160, 40), center=(150, 120), shape=(240, 300)):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.intp(np.round(cv2.boxPoints((center, size, angle))))], 255)
    return m


class WrapTest(unittest.TestCase):
    def test_wrap90(self):
        for a, want in [(0, 0), (90, 90), (-90, 90), (100, -80), (-100, 80), (270, 90), (181, 1)]:
            self.assertAlmostEqual(axis._wrap90(a), want)


class PcaTest(unittest.TestCase):
    def test_pca_angle(self):
        for a in [0, 20, -35, 60, 89]:
            with self.subTest(angle=a):
                self.assertLess(angle_diff(axis.pca_angle(filled(a)), a), 1.0)

    def test_pca_empty(self):
        self.assertIsNone(axis.pca_angle(np.zeros((10, 10), np.uint8)))


class HoughTest(unittest.TestCase):
    def test_hough_angle_on_outline(self):
        for a in [0, 25, -50, 80]:
            with self.subTest(angle=a):
                pts = cv2.findContours(filled(a), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
                edges = axis.outline_image((240, 300), pts)
                got, lines = axis.hough_angle(edges, 30, 40, 5, 5.0)
                self.assertIsNotNone(got)
                self.assertEqual(lines.shape[1], 4)
                self.assertLess(angle_diff(got, a), 1.5)

    def test_hough_no_lines(self):
        got, lines = axis.hough_angle(np.zeros((50, 50), np.uint8), 30, 40, 5, 5.0)
        self.assertIsNone(got)
        self.assertIsNone(lines)

    def test_outline_image(self):
        pts = np.array([[10, 10], [40, 10], [40, 30], [10, 30]], np.int32)
        img = axis.outline_image((50, 60, 3), pts)
        self.assertEqual(img.shape, (50, 60))
        self.assertEqual(img[10, 25], 255)
        self.assertEqual(img[20, 25], 0)    # 中は塗らない

    def test_draw_lines(self):
        img = np.zeros((20, 20, 3), np.uint8)
        vis = axis.draw_lines(img, np.array([[0, 0, 19, 19]]))
        self.assertGreater(np.count_nonzero(vis), 0)
        self.assertEqual(np.count_nonzero(img), 0)
        self.assertTrue(np.array_equal(axis.draw_lines(img, None), img))


class RectAtAngleTest(unittest.TestCase):
    def test_matches_min_area_rect(self):
        pts = cv2.boxPoints(((100, 80), (120, 20), 25)).astype(np.float32)
        (cx, cy), (w, h), a = axis.rect_at_angle(pts, 25)
        self.assertAlmostEqual(cx, 100, delta=0.01)
        self.assertAlmostEqual(cy, 80, delta=0.01)
        self.assertAlmostEqual(w, 120, delta=0.01)
        self.assertAlmostEqual(h, 20, delta=0.01)
        self.assertEqual(a, 25)
        self.assertLess(angle_diff(rotation.long_side_angle(((cx, cy), (w, h), a)), 25), 0.01)

    def test_short_axis_angle_gives_long_side(self):
        """短い方の向きを渡しても、long_side_angle は長い辺の向きを返す。"""
        pts = cv2.boxPoints(((100, 80), (120, 20), 25)).astype(np.float32)
        rect = axis.rect_at_angle(pts, 25 - 90)
        self.assertLess(angle_diff(rotation.long_side_angle(rect), 25), 0.01)


if __name__ == "__main__":
    unittest.main()
