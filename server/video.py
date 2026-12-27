"""Dedicated preview JPEG encoder thread for /video MJPEG streaming."""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

import numpy as np


class PreviewEncoder:
    """Encodes latest raw frame (~640px, 15-20 FPS, q=70) only when clients exist."""

    def __init__(
        self,
        frame_getter,
        *,
        target_width: int = 640,
        target_fps: float = 45.0,
        jpeg_quality: int = 70,
    ) -> None:
        self._frame_getter = frame_getter
        self._target_width = max(160, int(target_width))
        self._interval = 1.0 / max(1.0, min(60.0, float(target_fps)))
        self._quality = max(20, min(95, int(jpeg_quality)))

        self._lock = threading.Lock()
        self._clients = 0
        self._latest_jpeg: Optional[bytes] = None
        self._latest_seq: int = 0
        self._last_src_seq: int = -1
        self._encode_ms: float = 0.0
        self._fps_smooth: float = 0.0
        self._prev_ts: float = 0.0

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="PreviewEncoderThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def add_client(self) -> None:
        with self._lock:
            self._clients += 1
        self._wake_event.set()

    def remove_client(self) -> None:
        with self._lock:
            self._clients = max(0, self._clients - 1)

    def get_latest_jpeg(self) -> Tuple[Optional[bytes], int]:
        with self._lock:
            return (self._latest_jpeg, self._latest_seq)

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "clients": self._clients,
                "preview_fps": round(self._fps_smooth, 1),
                "encode_ms": round(self._encode_ms, 2),
            }

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                has_clients = self._clients > 0
            if not has_clients:
                self._wake_event.wait(timeout=0.2)
                self._wake_event.clear()
                continue

            t0 = time.perf_counter()
            try:
                frame, src_seq, _ts = self._frame_getter()
                if frame is not None and src_seq != self._last_src_seq and cv2 is not None:
                    self._last_src_seq = src_seq
                    fh, fw = frame.shape[:2]
                    if fw > self._target_width:
                        scale = self._target_width / float(fw)
                        nh = max(2, int(round(fh * scale)))
                        resized = cv2.resize(frame, (self._target_width, nh), interpolation=cv2.INTER_LINEAR)
                    else:
                        resized = frame
                    ok, enc = cv2.imencode(
                        ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality]
                    )
                    if ok:
                        jpg = enc.tobytes()
                        now = time.monotonic()
                        enc_ms = (time.perf_counter() - t0) * 1000.0
                        with self._lock:
                            self._latest_jpeg = jpg
                            self._latest_seq += 1
                            self._encode_ms = enc_ms
                            if self._prev_ts > 0.0:
                                dt = max(1e-3, now - self._prev_ts)
                                inst = 1.0 / dt
                                self._fps_smooth = (
                                    inst if self._fps_smooth == 0.0 else (0.8 * self._fps_smooth + 0.2 * inst)
                                )
                            self._prev_ts = now
            except Exception as exc:
                print(f"[PREVIEW-ERR] {exc}")

            elapsed = time.perf_counter() - t0
            wait_s = self._interval - elapsed
            if wait_s > 0.002:
                self._stop_event.wait(wait_s)
