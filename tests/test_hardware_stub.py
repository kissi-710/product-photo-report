"""hardware/camera のテスト(スタブカメラ)。

実機カメラ(RealCamera)の撮影はカメラが必要なので自動テストの対象外。
開く前に read() するとエラーになることだけ確かめる。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.hardware.camera import CameraInterface, RealCamera, StubCamera
from app.utils.image_io import write_png
from tests.helpers import LEVEL0_DIR


class StubCameraTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        for i, name in enumerate(["b.png", "a.png", "c.JPG"]):
            write_png(self.dir / name, np.full((4, 6, 3), i * 10, np.uint8))  # 中身は PNG でも読める
        (self.dir / "note.txt").write_text("x")
        (self.dir / "sub").mkdir()
        write_png(self.dir / "sub" / "z.png", np.full((4, 6, 3), 99, np.uint8))

    def tearDown(self):
        self._tmp.cleanup()

    def test_is_camera_interface(self):
        self.assertIsInstance(StubCamera(self.dir), CameraInterface)

    def test_reads_in_name_order_and_wraps(self):
        cam = StubCamera(self.dir)
        cam.open()
        seen = []
        for _ in range(4):
            seen.append(int(cam.read()[0, 0, 0]))
            cam.next()
        # a.png(10) → b.png(0) → c.JPG(20) → 先頭へ。サブフォルダと txt は読まない
        self.assertEqual(seen, [10, 0, 20, 10])
        cam.close()

    def test_read_returns_copy_and_same_until_next(self):
        with StubCamera(self.dir) as cam:
            a = cam.read()
            a[:] = 255
            self.assertEqual(int(cam.read()[0, 0, 0]), 10)

    def test_read_before_open_and_after_close(self):
        cam = StubCamera(self.dir)
        with self.assertRaises(RuntimeError):
            cam.read()
        cam.open()
        cam.close()
        with self.assertRaises(RuntimeError):
            cam.read()

    def test_empty_or_missing_dir(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                StubCamera(Path(d)).open()
        with self.assertRaises(RuntimeError):
            StubCamera(self.dir / "nothing").open()

    def test_level0(self):
        with StubCamera(LEVEL0_DIR) as cam:
            self.assertEqual(cam.read().shape, (480, 640, 3))


class RealCameraTest(unittest.TestCase):
    """実機カメラが必要な open() / 撮影は対象外。"""

    def test_read_without_open_raises(self):
        with self.assertRaises(RuntimeError):
            RealCamera(0).read()

    def test_close_without_open_is_safe(self):
        RealCamera(0).close()


if __name__ == "__main__":
    unittest.main()
