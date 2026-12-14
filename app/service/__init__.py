"""サービス層。main.py(将来は GUI の route など)はここだけを呼ぶ。

hardware / process を直接触らせないための中継で、画面や入力方法には依存しない。
"""
from app.service.capture_service import CaptureService
from app.service.correction_service import CorrectionResult, CorrectionService
from app.service.factory import create_capture_service, create_correction_service, new_run_dir

__all__ = [
    "CaptureService",
    "CorrectionResult",
    "CorrectionService",
    "create_capture_service",
    "create_correction_service",
    "new_run_dir",
]
