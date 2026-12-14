"""asset/stub/level_0(動作確認用のきれいな合成画像4枚)で、全方式の角度検出を確かめる。

level_0 は実写よりずっときれいなので、ここで通っても精度の保証にはならない(精度は level_1/2 と実写で評価する)。
"""
import tempfile
import unittest
from pathlib import Path

from app.config import ProcessConfig
from app.service import CorrectionService
from app.utils.image_io import read_image
from tests.helpers import LEVEL0_DIR, angle_diff, level0_background, level0_truth

METHODS = ["canny", "hsv", "lab", "bgdiff"]
ANGLE_METHODS = ["minarearect", "pca", "hough"]
TOLERANCE_DEG = 1.0


class Level0Test(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.paths = sorted(LEVEL0_DIR.glob("*.png"))

    def tearDown(self):
        self._tmp.cleanup()

    def test_images_exist(self):
        self.assertEqual(len(self.paths), 4)

    def test_default_flow(self):
        """既定(canny + minarearect、ぼかし無効)= 元実装の再現。"""
        svc = CorrectionService(ProcessConfig(), Path(self._tmp.name), save_debug=False)
        for p in self.paths:
            with self.subTest(image=p.name):
                r = svc.correct(p.stem, read_image(p))
                self.assertLess(angle_diff(r.angle, level0_truth(p)), 0.5)

    def test_all_methods(self):
        for p in self.paths:
            img = read_image(p)
            for m in METHODS:
                for a in ANGLE_METHODS:
                    with self.subTest(image=p.name, method=m, angle_method=a):
                        svc = CorrectionService(ProcessConfig(method=m, angle_method=a),
                                                Path(self._tmp.name), save_debug=False)
                        if m == "bgdiff":
                            svc.set_background(level0_background(p))
                        r = svc.correct(p.stem, img)
                        self.assertIsNotNone(r.angle)
                        self.assertLess(angle_diff(r.angle, level0_truth(p)), TOLERANCE_DEG)


if __name__ == "__main__":
    unittest.main()
