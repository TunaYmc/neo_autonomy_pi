"""FrameSource abstraction, WindowCaptureSource, DemoVideoSource, and DirectStreamSource (PyAV)."""

from __future__ import annotations

from collections import deque
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Optional, Protocol, Tuple

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

import numpy as np

from core.adb_bridge import ADBBridge, _win_no_window_flags
from core.desktop_workers import CaptureWorker
from core.scrcpy_manager import ScrcpyManager


class FrameSource(Protocol):
    """Protocol for live or demo video frame sources."""

    @property
    def is_demo_mode(self) -> bool: ...

    @property
    def is_running(self) -> bool: ...

    @property
    def last_frame_is_stale(self) -> bool: ...

    @property
    def last_fresh_frame_ts(self) -> float: ...

    @property
    def dropped_frames(self) -> int: ...

    def start(self) -> bool: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]: ...


class WindowCaptureSource:
    """Wraps ScrcpyManager + CaptureWorker for live window/screen capture."""

    def __init__(self, scrcpy: ScrcpyManager, capture_worker: CaptureWorker) -> None:
        self._scrcpy = scrcpy
        self._worker = capture_worker

    @property
    def is_demo_mode(self) -> bool:
        return self._scrcpy.is_demo_mode

    @property
    def is_running(self) -> bool:
        return self._scrcpy.is_running

    @property
    def last_frame_is_stale(self) -> bool:
        return self._scrcpy.last_frame_is_stale

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._scrcpy.last_fresh_frame_ts

    @property
    def dropped_frames(self) -> int:
        return self._scrcpy.dropped_frames

    def start(self) -> bool:
        self._worker.start()
        return self._scrcpy.start_live_scrcpy()

    def stop(self) -> None:
        self._scrcpy.stop_live_scrcpy()

    def close(self) -> None:
        self._worker.stop()
        self._scrcpy.close()

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]:
        return self._worker.get_latest_frame_with_ts()


class DemoVideoSource:
    """Wraps ScrcpyManager demo media reader for uploaded video/image files."""

    def __init__(self, scrcpy: ScrcpyManager) -> None:
        self._scrcpy = scrcpy

    @property
    def is_demo_mode(self) -> bool:
        return self._scrcpy.is_demo_mode

    @property
    def is_running(self) -> bool:
        return self._scrcpy.is_demo_mode

    @property
    def last_frame_is_stale(self) -> bool:
        return self._scrcpy.last_frame_is_stale

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._scrcpy.last_fresh_frame_ts

    @property
    def dropped_frames(self) -> int:
        return self._scrcpy.dropped_frames

    def start_file(self, file_path: str) -> bool:
        return self._scrcpy.start_demo_video(file_path)

    def start(self) -> bool:
        return self._scrcpy.is_demo_mode

    def stop(self) -> None:
        self._scrcpy.stop_demo_video()

    def close(self) -> None:
        self._scrcpy.stop_demo_video()

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]:
        ok, frame = self._scrcpy.read_frame()
        return (ok, frame, time.monotonic())


class DirectStreamSource:
    """Direct scrcpy-server H.264 TCP stream decoded in-memory via PyAV (no scrcpy window)."""

    def __init__(
        self,
        *,
        max_size: int = 1280,
        bitrate: str = "4M",
        max_fps: int = 60,
        device_serial: Optional[str] = None,
        av_module: Optional[Any] = None,
        stale_timeout_sec: float = 0.5,
    ) -> None:
        self._max_size = int(max_size)
        self._bitrate = str(bitrate)
        self._max_fps = int(max_fps)
        self._stale_timeout_sec = max(0.001, float(stale_timeout_sec))
        self._device_serial = device_serial
        self._av = av_module

        self._lock = threading.Lock()
        self._transport_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._proc_output_tail: deque[str] = deque(maxlen=20)
        self._sock: Optional[socket.socket] = None
        self._fwd_port: Optional[int] = None

        self._running = False
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_ts: float = 0.0
        self._last_fresh_frame_ts: float = 0.0
        self._last_frame_is_stale: bool = False
        self._dropped_frames: int = 0
        self.decoded_frames: int = 0
        self._last_sig: Optional[np.ndarray] = None
        self._last_sig_ts: float = 0.0
        self._first_frame_event = threading.Event()
        self.last_error: str = ""
        self.diagnostic_event = None
        self._skip_codec_options: bool = False

    @property
    def is_demo_mode(self) -> bool:
        return False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_frame_is_stale(self) -> bool:
        threshold = self._stale_timeout_sec
        if self._skip_codec_options and self._running and self._sock is not None:
            threshold = max(threshold, 1.5)
        if self._last_fresh_frame_ts > 0.0 and (time.monotonic() - self._last_fresh_frame_ts) > threshold:
            return True
        return self._last_frame_is_stale

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._last_fresh_frame_ts

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def _get_av(self) -> Any:
        if self._av is not None:
            return self._av
        import av  # type: ignore

        self._av = av
        return av

    @staticmethod
    def _parse_bitrate_bps(bitrate: str) -> int:
        s = str(bitrate).strip().upper()
        try:
            if s.endswith("M"):
                return int(float(s[:-1]) * 1_000_000)
            if s.endswith("K"):
                return int(float(s[:-1]) * 1_000)
            return int(float(s))
        except ValueError:
            return 4_000_000

    @staticmethod
    def strip_scrcpy_header(sync_buf: bytearray) -> Optional[bytes]:
        """Strip optional 12-byte scrcpy codec meta and sync to first Annex-B NAL start code."""
        if len(sync_buf) < 12:
            return None
        for tag in (b"h264", b"h265", b"av01"):
            h_idx = sync_buf.find(tag)
            if 0 <= h_idx <= 4:
                if len(sync_buf) < h_idx + 12:
                    return None
                del sync_buf[: h_idx + 12]
                break
        idx = sync_buf.find(b"\x00\x00\x00\x01")
        if idx < 0:
            if len(sync_buf) > 65536:
                del sync_buf[:-4]
            return None
        payload = bytes(sync_buf[idx:])
        sync_buf.clear()
        return payload

    def _open_scrcpy_socket(self) -> Optional[socket.socket]:
        adb_exe = shutil.which("adb")
        found = ADBBridge._find_scrcpy_server_and_version()
        if adb_exe is None or found is None:
            self.last_error = "adb veya scrcpy-server bulunamadı."
            return None

        server_path, version = found
        adb_prefix = [adb_exe, "-s", self._device_serial] if self._device_serial else [adb_exe]
        push_res = subprocess.run(
            [*adb_prefix, "push", server_path, "/data/local/tmp/scrcpy-video-server.jar"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
            creationflags=_win_no_window_flags(),
        )
        if push_res.returncode != 0:
            self.last_error = f"scrcpy-server push başarısız: {push_res.stderr.strip()}"
            return None
        if self._stop_event.is_set():
            return None

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tmp_s:
            tmp_s.bind(("127.0.0.1", 0))
            port = int(tmp_s.getsockname()[1])

        scid = f"{random.randint(1, 0x7FFFFFFF):08x}"
        fwd_res = subprocess.run(
            [*adb_prefix, "forward", f"tcp:{port}", f"localabstract:scrcpy_{scid}"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            creationflags=_win_no_window_flags(),
        )
        if fwd_res.returncode != 0:
            self.last_error = f"adb forward başarısız: {fwd_res.stderr.strip()}"
            return None
        with self._transport_lock:
            self._fwd_port = port
        if self._stop_event.is_set():
            self._cleanup_transport()
            return None

        bps = self._parse_bitrate_bps(self._bitrate)
        base_cmd = [
            *adb_prefix,
            "shell",
            "CLASSPATH=/data/local/tmp/scrcpy-video-server.jar",
            "app_process",
            "/",
            "com.genymobile.scrcpy.Server",
            version,
            f"scid={scid}",
            "log_level=warn",
            "video=true",
            "audio=false",
            "control=false",
            "video_codec=h264",
            f"max_size={self._max_size}",
            f"max_fps={self._max_fps}",
            f"video_bit_rate={bps}",
            "tunnel_forward=true",
            "send_device_meta=false",
            "send_frame_meta=false",
            "send_dummy_byte=true",
            "cleanup=false",
        ]
        attempts = (
            [base_cmd]
            if self._skip_codec_options
            else [
                [*base_cmd, "video_codec_options=i-frame-interval=2,repeat-previous-frame-after=200000"],
                base_cmd,
            ]
        )
        for idx, cmd in enumerate(attempts):
            if self._stop_event.is_set():
                return None
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=_win_no_window_flags(),
            )
            with self._transport_lock:
                self._proc_output_tail.clear()
                self._proc = proc
            out_stream = getattr(proc, "stdout", None) or getattr(proc, "stderr", None)
            if out_stream is not None:
                threading.Thread(
                    target=self._drain_proc_output,
                    args=(out_stream,),
                    name="DirectStreamLogDrain",
                    daemon=True,
                ).start()
            if self._stop_event.is_set():
                self._cleanup_transport()
                return None

            deadline = time.monotonic() + 6.0
            early_exit = False
            while time.monotonic() < deadline and not self._stop_event.is_set():
                if proc.poll() is not None:
                    err = self._read_proc_stderr()
                    self.last_error = f"scrcpy-server erken kapandı: {err}"
                    early_exit = True
                    break
                try:
                    cand = socket.create_connection(("127.0.0.1", port), timeout=0.5)
                    dummy = cand.recv(1)
                    if len(dummy) == 1:
                        cand.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        cand.settimeout(0.5)
                        if self._stop_event.is_set():
                            cand.close()
                            self._cleanup_transport()
                            return None
                        with self._transport_lock:
                            self._sock = cand
                        return cand
                    cand.close()
                except OSError:
                    time.sleep(0.05)

            if early_exit and idx == 0 and not self._skip_codec_options and not self._stop_event.is_set():
                print("[FRAME-SRC] video_codec_options ile başlatılamadı; varsayılan kodlayıcı ayarlarıyla yeniden deneniyor.")
                self._skip_codec_options = True
                with self._transport_lock:
                    self._proc = None
                continue
            if not early_exit:
                self.last_error = "scrcpy-server video soketi zaman aşımına uğradı."
            break

        return None

    def _drain_proc_output(self, stream: Any) -> None:
        """Continuously drain scrcpy-server stdout/stderr pipe to prevent 64 KB deadlock."""
        try:
            for raw_line in iter(stream.readline, b""):
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, (bytes, bytearray)) else str(raw_line).strip()
                if line:
                    with self._transport_lock:
                        self._proc_output_tail.append(line)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _read_proc_stderr(self) -> str:
        with self._transport_lock:
            proc = self._proc
            tail = "\n".join(self._proc_output_tail).strip()
        if tail:
            return tail
        if proc is None:
            return ""
        try:
            proc.wait(timeout=0.3)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except Exception:
                pass
        with self._transport_lock:
            tail = "\n".join(self._proc_output_tail).strip()
        if tail:
            return tail
        stream = getattr(proc, "stdout", None) or getattr(proc, "stderr", None)
        if stream is None:
            return ""
        try:
            raw = stream.read()
            if isinstance(raw, (bytes, bytearray)):
                return raw.decode("utf-8", errors="replace").strip()
            return str(raw).strip()
        except Exception:
            return ""

    def _cleanup_transport(self) -> None:
        with self._transport_lock:
            sock = self._sock
            fwd_port = self._fwd_port
            proc = self._proc
            self._sock = None
            self._fwd_port = None
            self._proc = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if fwd_port is not None:
            adb_exe = shutil.which("adb")
            if adb_exe is not None:
                adb_prefix = [adb_exe, "-s", self._device_serial] if self._device_serial else [adb_exe]
                try:
                    subprocess.run(
                        [*adb_prefix, "forward", "--remove", f"tcp:{fwd_port}"],
                        capture_output=True,
                        timeout=1.5,
                        check=False,
                        creationflags=_win_no_window_flags(),
                    )
                except Exception:
                    pass
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
            for s_name in ("stdout", "stderr"):
                st = getattr(proc, s_name, None)
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass

    def _create_codec(self) -> Any:
        av = self._get_av()
        codec = av.codec.CodecContext.create("h264", "r")
        try:
            # Slice-level threading speeds up decode without frame-reordering latency
            codec.thread_type = "SLICE"
            codec.thread_count = 2
        except Exception:
            try:
                codec.thread_count = 1
            except Exception:
                pass
        try:
            low_delay = getattr(av.codec.context.Flags, "LOW_DELAY", 0)
            if low_delay:
                codec.flags |= low_delay
        except Exception:
            pass
        return codec

    def _record_decoded_frame(self, bgr: np.ndarray) -> None:
        now = time.monotonic()
        # A newly decoded H.264 frame means the live stream is active even on a static scene.
        self._last_frame_is_stale = False
        self._last_fresh_frame_ts = now
        self.last_error = ""
        with self._lock:
            self._latest_frame = bgr
            self._latest_frame_ts = now
        self._first_frame_event.set()

    def feed_h264_bytes(self, codec: Any, data: bytes) -> int:
        """Parse and decode Annex-B H.264 bytes into latest BGR frame; returns decoded count."""
        decoded = 0
        last_frame = None
        for pkt in codec.parse(data):
            for frame in codec.decode(pkt):
                last_frame = frame
                decoded += 1
        self.decoded_frames += decoded
        if last_frame is not None:
            bgr = last_frame.to_ndarray(format="bgr24")
            if bgr is not None and bgr.size > 0:
                self._record_decoded_frame(bgr)
        return decoded

    def _decode_loop(self, initial_sock: socket.socket) -> None:
        sock: Optional[socket.socket] = initial_sock
        while not self._stop_event.is_set():
            if sock is None:
                try:
                    sock = self._open_scrcpy_socket()
                except (OSError, subprocess.SubprocessError) as exc:
                    self.last_error = f"Video bağlantısı kurulamadı: {exc}"
                    sock = None
                if sock is None:
                    self._cleanup_transport()
                    self._stop_event.wait(2.0)
                    continue
                if self.diagnostic_event is not None:
                    self.diagnostic_event("video_reconnected")
            try:
                codec = self._create_codec()
            except Exception as exc:
                self.last_error = f"PyAV H.264 codec hatası: {exc}"
                break

            synced = False
            stream_started = time.monotonic()
            sync_buf = bytearray()
            while not self._stop_event.is_set():
                try:
                    data = sock.recv(16384)
                    if not data:
                        err_txt = self._read_proc_stderr() if not synced else ""
                        if err_txt:
                            self.last_error = f"Video bağlantısı kapandı: {err_txt}"
                            print(f"[FRAME-SRC-ERR] {self.last_error}", file=sys.stderr)
                        else:
                            self.last_error = "Video bağlantısı kapandı."
                        if not synced and not self._skip_codec_options:
                            self._skip_codec_options = True
                        self._dropped_frames += 1
                        break
                    if not synced:
                        sync_buf.extend(data)
                        payload = self.strip_scrcpy_header(sync_buf)
                        if payload is None:
                            continue
                        synced = True
                        self.feed_h264_bytes(codec, payload)
                    else:
                        self.feed_h264_bytes(codec, data)
                except (TimeoutError, socket.timeout):
                    # Only decoded frames establish freshness, not a live process.
                    if time.monotonic() - max(stream_started, self._last_fresh_frame_ts) > 3.0:
                        self.last_error = "Video karesi alınamadı; bağlantı yeniden deneniyor."
                        break
                    continue
                except OSError as exc:
                    self.last_error = f"Video bağlantısı hatası: {exc}"
                    self._dropped_frames += 1
                    break
                except Exception as exc:
                    self.last_error = f"Video çözümleme hatası: {exc}"
                    self._dropped_frames += 1
                    break
            self._last_frame_is_stale = True
            if self.diagnostic_event is not None and not self._stop_event.is_set():
                self.diagnostic_event("video_disconnected", reason=self.last_error[:400])
            self._cleanup_transport()
            sock = None
            self._stop_event.wait(2.0)
        self._cleanup_transport()
        self._running = False

    def start(self) -> bool:
        if self._running:
            return True
        try:
            self._get_av()
        except Exception as exc:
            self.last_error = f"PyAV (av) import hatası: {exc}"
            return False

        self._stop_event.clear()
        self._first_frame_event.clear()
        try:
            sock = self._open_scrcpy_socket()
        except (OSError, subprocess.SubprocessError) as exc:
            self.last_error = f"Video bağlantısı kurulamadı: {exc}"
            sock = None
        if sock is None:
            print(f"[FRAME-SRC-ERR] Doğrudan video akışı başlatılamadı: {self.last_error}", file=sys.stderr)
            self._cleanup_transport()
            return False

        self._running = True
        self._thread = threading.Thread(
            target=self._decode_loop,
            args=(sock,),
            name="DirectStreamThread",
            daemon=True,
        )
        self._thread.start()
        print(f"[FRAME-SRC] Doğrudan H.264 akışı (PyAV) başlatıldı (max_size={self._max_size})")
        return True

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        self._cleanup_transport()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        with self._lock:
            self._latest_frame = None
            self._latest_frame_ts = 0.0

    def close(self) -> None:
        self.stop()

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]:
        with self._lock:
            if self._latest_frame is None:
                return (False, None, 0.0)
            return (True, self._latest_frame, self._latest_frame_ts)


class AutoFallbackFrameSource:
    """Uses primary FrameSource (e.g. DirectStreamSource); falls back to WindowCaptureSource on start failure."""

    def __init__(
        self,
        primary: FrameSource,
        fallback: FrameSource,
        on_fallback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._active: FrameSource = primary
        self._on_fallback = on_fallback
        self.using_fallback: bool = False

    @property
    def is_demo_mode(self) -> bool:
        return self._active.is_demo_mode

    @property
    def is_running(self) -> bool:
        return self._active.is_running

    @property
    def last_frame_is_stale(self) -> bool:
        return self._active.last_frame_is_stale

    @property
    def last_fresh_frame_ts(self) -> float:
        return self._active.last_fresh_frame_ts

    @property
    def dropped_frames(self) -> int:
        return self._active.dropped_frames

    def start(self) -> bool:
        if self._primary.start():
            self._active = self._primary
            self.using_fallback = False
            return True
        reason = getattr(self._primary, "last_error", "bilinmeyen hata")
        msg = f"Doğrudan akış açılamadı ({reason}); pencere yakalama yedeğine geçildi."
        print(f"[FRAME-SRC] {msg}")
        if self._on_fallback is not None:
            self._on_fallback(msg)
        self._active = self._fallback
        self.using_fallback = True
        return self._fallback.start()

    def stop(self) -> None:
        self._active.stop()

    def close(self) -> None:
        self._primary.close()
        self._fallback.close()

    def get_latest_frame_with_ts(self) -> Tuple[bool, Optional[np.ndarray], float]:
        return self._active.get_latest_frame_with_ts()
