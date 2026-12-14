"""設定からサービスを組み立てる。呼び出し側は hardware の実装を知らなくてよい。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.config import AppConfig
from app.hardware.camera import CameraInterface, RealCamera, StubCamera
from app.service.capture_service import CaptureService
from app.service.correction_service import CorrectionService


def new_run_dir(config: AppConfig) -> Path:
    return config.output.root / datetime.now().strftime("%Y%m%d_%H%M%S")


def create_capture_service(config: AppConfig) -> CaptureService:
    cam: CameraInterface
    if config.camera.use_stub:
        cam = StubCamera(config.camera.stub_dir)
    else:
        cam = RealCamera(config.camera.index)
    return CaptureService(cam, config.shots)


def create_correction_service(config: AppConfig, run_dir: Path) -> CorrectionService:
    return CorrectionService(config.process, run_dir, config.output.save_debug)
