"""app/main.py の --images モード(画面を使わない)のテスト。--camera と --stub はウィンドウ表示とキー入力が要るので対象外。"""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import main as app_main
from tests.helpers import LEVEL0_DIR


class MainImagesTest(unittest.TestCase):
    def run_main(self, *args):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["app.main", *args]), contextlib.redirect_stdout(out):
            app_main.main()
        return out.getvalue()

    def test_images_with_glob(self):
        with tempfile.TemporaryDirectory() as d:
            text = self.run_main("--images", str(LEVEL0_DIR / "*.png"), "--out", d,
                                 "--method", "hsv", "--angle", "pca")
            self.assertEqual(text.count("長辺の角度="), 4)
            rotated = list(Path(d).glob("*/*_rotated.png"))
            self.assertEqual(len(rotated), 4)

    def test_requires_source(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main()


if __name__ == "__main__":
    unittest.main()
