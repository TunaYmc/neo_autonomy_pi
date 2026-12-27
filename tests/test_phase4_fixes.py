"""Phase 4 regression tests: server security/CSRF/MJPEG cap, preview encoder safety, uploads bomb/pruning."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from server.app import MAX_VIDEO_CLIENTS, create_app
from server.security import is_allowed_host, is_allowed_origin, is_same_origin_request
from server.uploads import (
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_FILES,
    _prune_uploads_dir,
    validate_media_file,
)
from server.video import PreviewEncoder


class Phase4SecurityTests(unittest.TestCase):
    def test_malformed_and_standard_ports(self) -> None:
        self.assertFalse(is_allowed_origin("http://192.168.1.10:notaport", 8000, allow_lan=True))
        self.assertFalse(is_allowed_host("192.168.1.10:notaport", 8000, allow_lan=True))
        self.assertTrue(is_allowed_origin("http://192.168.1.10", 80, allow_lan=True))
        self.assertTrue(is_allowed_origin("https://192.168.1.10", 443, allow_lan=True))
        self.assertTrue(is_allowed_host("192.168.1.10", 80, allow_lan=True))
        self.assertTrue(is_same_origin_request("http://192.168.1.10:8000", "192.168.1.10:8000", 8000, allow_lan=True))
        self.assertFalse(is_same_origin_request("http://evil.example:8000", "192.168.1.10:8000", 8000, allow_lan=True))

    def test_post_csrf_and_video_client_cap(self) -> None:
        from starlette.testclient import TestClient

        engine = mock.MagicMock()
        engine.config = mock.MagicMock()
        engine.auto_calibrate_from_frame.return_value = {"ok": False, "message": "test"}
        engine.get_latest_raw_frame.return_value = (None, 0, 0.0)
        app = create_app(engine, port=8000, session_token="tok123", allow_lan=True)
        client = TestClient(app)
        client.get("/?token=tok123", headers={"host": "127.0.0.1:8000"}, follow_redirects=False)

        # Cross-origin POST must be rejected with 403
        for ep in ("/api/shutdown", "/api/calibrate/auto", "/api/demo/upload?filename=a.png"):
            resp = client.post(
                ep,
                headers={"host": "127.0.0.1:8000", "origin": "http://evil.example:8000"},
                content=b"123",
            )
            self.assertEqual(resp.status_code, 403, ep)

        # MJPEG client cap enforced with 429
        with mock.patch("server.video.PreviewEncoder.get_stats", return_value={"clients": MAX_VIDEO_CLIENTS}):
            resp_vid = client.get("/video", headers={"host": "127.0.0.1:8000"})
            self.assertEqual(resp_vid.status_code, 429)


class Phase4VideoAndUploadsTests(unittest.TestCase):
    def test_preview_encoder_survives_frame_getter_exception(self) -> None:
        calls = {"n": 0}

        def flaky_getter():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient frame error")
            enc._stop_event.set()
            return (None, 0, 0.0)

        enc = PreviewEncoder(flaky_getter, target_fps=60.0)
        enc.add_client()
        enc._run_loop()
        self.assertGreaterEqual(calls["n"], 2)

    def test_validate_media_file_rejects_decompression_bomb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "huge.png"
            p.write_bytes(b"fake")
            huge = np.empty((1, 1, 3), dtype=np.uint8)
            huge_shape = mock.MagicMock()
            huge_shape.size = 100
            huge_shape.shape = (8000, 8000, 3)  # 64 MP > 40 MP limit
            self.assertGreater(8000 * 8000, MAX_IMAGE_PIXELS)
            with mock.patch("server.uploads.cv2.imread", return_value=huge_shape):
                self.assertFalse(validate_media_file(p))
            with mock.patch("server.uploads.cv2.imread", return_value=huge):
                self.assertTrue(validate_media_file(p))

    def test_prune_uploads_dir_caps_file_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            udir = Path(tmp)
            for i in range(MAX_UPLOAD_FILES + 3):
                f = udir / f"demo_{i:02d}.png"
                f.write_bytes(b"x" * 10)
            _prune_uploads_dir(udir)
            remaining = list(udir.glob("demo_*"))
            self.assertEqual(len(remaining), MAX_UPLOAD_FILES)


if __name__ == "__main__":
    unittest.main()
