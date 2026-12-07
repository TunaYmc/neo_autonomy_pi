"""Unit tests for Raspberry Pi 4B optimizations, NCNN auto-export, headless/service mode, and LAN security."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

from config import AppConfig
from engine.detector import configure_cpu_threads, ensure_ncnn_model, is_valid_ncnn_dir
from server.security import build_security_headers, is_allowed_host, is_allowed_origin


class TestPiDetector(unittest.TestCase):
    def test_configure_cpu_threads_sets_env_and_torch(self) -> None:
        calls: list[int] = []
        fake_torch = types.SimpleNamespace(set_num_threads=lambda n: calls.append(int(n)))
        threads = configure_cpu_threads(4, torch_module=fake_torch)
        self.assertEqual(threads, 4)
        self.assertEqual(calls, [4])
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "4")

    def test_ensure_ncnn_model_auto_exports_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pt_file = root / "yolov8n.pt"
            pt_file.write_bytes(b"pt-bytes")
            export_calls: list[tuple[str, int]] = []

            class _FakeExportYOLO:
                def __init__(self, path: str) -> None:
                    self.path = path

                def export(self, format: str = "ncnn", imgsz: int = 320) -> str:  # noqa: A002
                    export_calls.append((format, imgsz))
                    out_dir = root / "yolov8n_ncnn_model"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "model.ncnn.param").write_text("7767517\n", encoding="utf-8")
                    (out_dir / "model.ncnn.bin").write_bytes(b"\x00\x01")
                    return str(out_dir)

            with patch("engine.detector.gc.collect") as mock_gc:
                resolved = ensure_ncnn_model(
                    str(pt_file),
                    use_ncnn=True,
                    imgsz=320,
                    models_dir=None,
                    auto_export=True,
                    yolo_cls=_FakeExportYOLO,
                )
            self.assertEqual(export_calls, [("ncnn", 320)])
            self.assertTrue(is_valid_ncnn_dir(Path(resolved)))
            self.assertGreaterEqual(mock_gc.call_count, 1)


class TestPiDualSenseFallback(unittest.TestCase):
    def test_dualsense_guard_graceful_without_pygame_or_evdev(self) -> None:
        import core.dualsense_guard as dg_mod

        orig_pg = dg_mod.pygame
        orig_ev = dg_mod.evdev
        dg_mod.pygame = None
        dg_mod.evdev = None
        try:
            guard = dg_mod.DualSenseGuard()
            self.assertFalse(guard.is_connected())
            self.assertEqual(guard.poll(), (0.0, 0.0, 0.0, 0.0, False))
            guard.stop()
        finally:
            dg_mod.pygame = orig_pg
            dg_mod.evdev = orig_ev


class TestPiLanSecurityAndHeadless(unittest.TestCase):
    def test_lan_host_origin_and_csp(self) -> None:
        self.assertFalse(is_allowed_host("192.168.1.50:8000", 8000, allow_lan=False))
        self.assertTrue(is_allowed_host("192.168.1.50:8000", 8000, allow_lan=True))
        self.assertFalse(is_allowed_host("192.168.1.50:9999", 8000, allow_lan=True))

        self.assertFalse(is_allowed_origin("http://192.168.1.50:8000", 8000, allow_lan=False))
        self.assertTrue(is_allowed_origin("http://192.168.1.50:8000", 8000, allow_lan=True))

        hdrs = build_security_headers(8000, allow_lan=True)
        self.assertIn("ws: wss:", hdrs["Content-Security-Policy"])

    def test_is_headless_env_linux(self) -> None:
        import web_main

        with patch.object(sys, "platform", "linux"):
            with patch.dict(os.environ, {}, clear=True):
                self.assertTrue(web_main.is_headless_env())
            with patch.dict(os.environ, {"DISPLAY": ":0"}, clear=True):
                self.assertFalse(web_main.is_headless_env())
            with patch.dict(os.environ, {"WAYLAND_DISPLAY": "wayland-0"}, clear=True):
                self.assertFalse(web_main.is_headless_env())


class TestPiStaleFrameDrop(unittest.TestCase):
    def test_inference_worker_drops_stale_frame(self) -> None:
        from core.desktop_workers import InferenceWorker

        calls: list[np.ndarray] = []

        class _FakeTracker:
            config = AppConfig(inference_stale_timeout_sec=0.05)
            models_ready = True

            def update(self, frame: np.ndarray, frame_ts: float = 0.0):
                calls.append(frame)
                return types.SimpleNamespace(
                    detections=[], locked_target=None, target_lost=False, missing_duration_sec=0.0
                )

        worker = InferenceWorker(_FakeTracker())  # type: ignore[arg-type]
        worker.start()
        try:
            stale_frame = np.zeros((32, 32, 3), dtype=np.uint8)
            worker.submit_frame(stale_frame, frame_ts=time.monotonic() - 1.0)
            time.sleep(0.08)
            self.assertEqual(len(calls), 0)
            self.assertGreaterEqual(worker._dropped_stale_frames, 1)
        finally:
            worker.stop()


if __name__ == "__main__":
    unittest.main()
