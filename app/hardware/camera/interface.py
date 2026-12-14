"""カメラのインターフェース。実機(real)とスタブ(stub)はこれを実装する。"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class CameraInterface(ABC):
    @abstractmethod
    def open(self) -> None:
        """カメラを使える状態にする。"""

    @abstractmethod
    def read(self) -> np.ndarray:
        """現在のフレームを1枚返す(BGR)。"""

    @abstractmethod
    def close(self) -> None:
        """カメラを解放する。"""

    def __enter__(self) -> "CameraInterface":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
