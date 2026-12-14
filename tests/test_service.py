"""service 層のテスト。スタブカメラと合成画像を使い、実機カメラは使わない。"""
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.config import AppConfig, ProcessConfig
from app.hardware.camera import CameraInterface, RealCamera, StubCamera
from app.service import (
    CaptureService,
    CorrectionService,
    create_capture_service,
    create_correction_service,
    new_run_dir,
)
from app.utils.image_io import write_png
from tests.helpers import LEVEL0_DIR, angle_diff, blue_background, part_image

METHODS = ["canny", "hsv", "lab", "bgdiff"]
ANGLE_METHODS = ["minarearect", "pca", "hough"]


class FakeCamera(CameraInterface):
    """スタブではない CameraInterface(CaptureService が next() を呼ばないことの確認用)。"""

    def __init__(self):
        self.opened = False
        self.frame = 0

    def open(self):
        self.opened = True

    def read(self):
        self.frame += 1
        return np.full((4, 4, 3), self.frame, np.uint8)

    def close(self):
        self.opened = False


class TmpDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class CaptureServiceTest(TmpDirTest):
    def test_stub_flow(self):
        svc = CaptureService(StubCamera(LEVEL0_DIR), shots=2)
        svc.start()
        self.assertEqual(svc.count, 0)
        self.assertFalse(svc.done)
        self.assertEqual(svc.preview().shape, (480, 640, 3))
        first = svc.capture()
        second = svc.capture()
        svc.stop()
        self.assertTrue(svc.done)
        self.assertEqual(svc.count, 2)
        self.assertFalse(np.array_equal(first, second))     # スタブは撮影ごとに次の画像へ進む
        names = [n for n, _ in svc.images()]
        self.assertEqual(names, ["shot01", "shot02"])

    def test_start_resets(self):
        svc = CaptureService(StubCamera(LEVEL0_DIR), shots=1)
        svc.start()
        svc.capture()
        svc.stop()
        svc.start()
        self.assertEqual(svc.count, 0)
        svc.stop()

    def test_other_camera(self):
        cam = FakeCamera()
        svc = CaptureService(cam, shots=1)
        svc.start()
        self.assertTrue(cam.opened)
        img = svc.capture()
        img[:] = 0                                          # 保持した画像はコピー
        self.assertEqual(int(svc.images()[0][1][0, 0, 0]), 1)
        svc.stop()
        self.assertFalse(cam.opened)


class FactoryTest(TmpDirTest):
    def test_create_capture_service(self):
        cfg = AppConfig(shots=3)
        cfg.camera.use_stub = True
        cfg.camera.stub_dir = LEVEL0_DIR
        svc = create_capture_service(cfg)
        self.assertIsInstance(svc._camera, StubCamera)
        self.assertEqual(svc.shots, 3)
        cfg.camera.use_stub = False
        self.assertIsInstance(create_capture_service(cfg)._camera, RealCamera)  # 開かないのでカメラ不要

    def test_new_run_dir_and_correction_service(self):
        cfg = AppConfig()
        cfg.output.root = self.tmp
        run_dir = new_run_dir(cfg)
        self.assertEqual(run_dir.parent, self.tmp)
        self.assertRegex(run_dir.name, r"^\d{8}_\d{6}$")
        svc = create_correction_service(cfg, run_dir)
        self.assertEqual(svc.run_dir, run_dir)


class CorrectionServiceTest(TmpDirTest):
    def make(self, **kw):
        cfg = ProcessConfig(**kw)
        return CorrectionService(cfg, self.tmp / "run", save_debug=True)

    def test_all_method_combinations(self):
        """部品の探し方 4 通り × 角度の求め方 3 通りで、合成画像の角度が出る。"""
        for angle in [0, 25, -40, 75]:
            img = part_image(angle)
            for m in METHODS:
                for a in ANGLE_METHODS:
                    with self.subTest(angle=angle, method=m, angle_method=a):
                        svc = self.make(method=m, angle_method=a)
                        if m == "bgdiff":
                            svc.set_background(blue_background())
                        r = svc.correct(f"{m}_{a}_{angle}", img)
                        self.assertEqual(r.method, m)
                        self.assertIsNotNone(r.angle)
                        self.assertLess(angle_diff(r.angle, angle), 1.5)
                        (cx, cy), _, _ = r.rect
                        self.assertAlmostEqual(cx, 160, delta=3)
                        self.assertAlmostEqual(cy, 120, delta=3)
                        self.assertTrue(r.output_path.exists())

    def test_debug_files(self):
        expected = {
            "canny": ["00_original", "01_gray", "03_canny", "04_closing", "05_minarearect", "06_rotated"],
            "hsv": ["00_original", "01_blur", "02_notblue", "03_morph", "04_largest", "05_minarearect", "06_rotated"],
            "lab": ["00_original", "01_blur", "02_distance", "02_threshold", "03_morph", "04_largest",
                    "05_minarearect", "06_rotated"],
        }
        for m, steps in expected.items():
            with self.subTest(method=m):
                self.make(method=m).correct(m, part_image(20))
                got = sorted(p.stem[len(m) + 1:] for p in (self.tmp / "run" / "debug").glob(f"{m}_*.png"))
                self.assertEqual(got, sorted(steps))
        self.make(angle_method="hough").correct("h", part_image(20))
        self.assertTrue((self.tmp / "run" / "debug" / "h_05_hough.png").exists())
        self.make(use_gaussian_blur=True).correct("b", part_image(20))
        self.assertTrue((self.tmp / "run" / "debug" / "b_02_blur.png").exists())

    def test_no_debug(self):
        svc = CorrectionService(ProcessConfig(angle_method="hough"), self.tmp / "run", save_debug=False)
        r = svc.correct("x", part_image(10))
        self.assertTrue(r.output_path.exists())
        self.assertFalse((self.tmp / "run" / "debug").exists())

    def test_use_contours(self):
        r = self.make(use_contours=True).correct("c", part_image(30))
        self.assertLess(angle_diff(r.angle, 30), 1.5)

    def test_no_part_returns_original(self):
        for m in ["canny", "hsv", "lab"]:
            with self.subTest(method=m):
                img = blue_background()
                r = self.make(method=m).correct(m, img)
                self.assertIsNone(r.angle)
                self.assertIsNone(r.rect)
                self.assertTrue(np.array_equal(r.image, img))
                self.assertTrue(r.output_path.exists())

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            self.make(method="xxx").correct("x", part_image(0))
        with self.assertRaises(ValueError):
            self.make(angle_method="xxx").correct("x", part_image(0))

    def test_bgdiff_needs_background(self):
        with self.assertRaises(ValueError):
            self.make(method="bgdiff").correct("x", part_image(0))
        svc = self.make(method="bgdiff")
        svc.set_background(blue_background((100, 100)))
        with self.assertRaises(ValueError):                 # 大きさが違う
            svc.correct("x", part_image(0))

    def test_bgdiff_image_from_config(self):
        bg_path = self.tmp / "bg.png"
        write_png(bg_path, blue_background())
        svc = self.make(method="bgdiff", bgdiff_image=bg_path)
        r = svc.correct("x", part_image(35))
        self.assertLess(angle_diff(r.angle, 35), 1.5)

    def test_correct_files_and_all(self):
        paths = []
        for a in [10, -20]:
            p = self.tmp / "in" / f"img_{a}.png"
            write_png(p, part_image(a))
            paths.append(p)
        results = self.make().correct_files(paths)
        self.assertEqual([r.name for r in results], ["img_10", "img_-20"])
        self.assertEqual(results[0].output_path, self.tmp / "run" / "img_10_rotated.png")
        results = self.make().correct_all([("a", part_image(5)), ("b", part_image(-5))])
        self.assertEqual(len(results), 2)

    def test_stub_capture_then_correct(self):
        """スタブカメラで撮影 → 補正 の流れ(main.py の撮影モードの画面以外の部分)。"""
        cfg = AppConfig(shots=4)
        cfg.camera.use_stub = True
        cfg.camera.stub_dir = LEVEL0_DIR
        cfg.output.root = self.tmp
        cap = create_capture_service(cfg)
        cap.start()
        while not cap.done:
            cap.capture()
        cap.stop()
        results = create_correction_service(cfg, new_run_dir(cfg)).correct_all(cap.images())
        truths = sorted(float(re.search(r"([+-]?\d+)$", p.stem).group(1))
                        for p in LEVEL0_DIR.glob("*.png"))
        self.assertEqual(len(results), 4)
        got = sorted(r.angle for r in results)
        for g, t in zip(got, truths):
            self.assertLess(angle_diff(g, t), 0.5)


if __name__ == "__main__":
    unittest.main()
