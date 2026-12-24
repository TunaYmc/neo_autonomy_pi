"""Web UI entry point: starts FlightEngine on main thread, uvicorn in background, Chrome --app."""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from typing import Optional
import webbrowser

import uvicorn

from config import AppConfig
from engine.ai_log import AiLog
from engine.flight_engine import FlightEngine
from engine.frame_source import AutoFallbackFrameSource, DirectStreamSource, WindowCaptureSource
from engine.process_lock import acquire_process_lock, release_process_lock
from server.app import create_app
from server.security import generate_session_token

_ACTIVE_ENGINE: Optional[FlightEngine] = None
_LOCK_PATH: Optional[Path] = None


def _enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)  # type: ignore[attr-defined]
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def is_headless_env() -> bool:
    """Return True on Linux when neither X11 (DISPLAY) nor Wayland (WAYLAND_DISPLAY) is active."""
    if not sys.platform.startswith("linux"):
        return False
    return not bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _detect_lan_ip() -> str:
    """Best-effort detection of the device's primary LAN IPv4 address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return str(ip)
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return str(ip)
    except OSError:
        pass
    return "127.0.0.1"


def _find_chrome_or_edge() -> Optional[str]:
    if sys.platform == "win32":
        candidates = []
        for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env_var)
            if base:
                candidates.extend(
                    [
                        os.path.join(base, "Google", "Chrome", "Application", "chrome.exe"),
                        os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe"),
                    ]
                )
        try:
            import winreg  # type: ignore

            for exe_name in ("chrome.exe", "msedge.exe"):
                for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                    try:
                        with winreg.OpenKey(
                            hive,
                            rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}",
                        ) as k:
                            val, _ = winreg.QueryValueEx(k, "")
                            if val:
                                candidates.append(val)
                    except OSError:
                        pass
        except Exception:
            pass
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    if sys.platform == "darwin":
        for p in (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ):
            if os.path.isfile(p):
                return p
        return None

    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _wait_for_health(port: int, timeout_sec: float = 15.0) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.05)
    return False


def _launch_browser(url: str, profile_dir: Path, mode: str = "default") -> None:
    if mode == "app":
        exe = _find_chrome_or_edge()
        if exe:
            profile_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                exe,
                f"--app={url}",
                f"--user-data-dir={profile_dir}",
                "--window-size=1380,820",
                "--no-first-run",
                "--disable-features=Translate",
            ]
            try:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except OSError as exc:
                print(f"[WEB] Tarayıcı başlatılamadı ({exc}), sistem varsayılan tarayıcısına düşülüyor.")
        else:
            print("[WEB] UYARI: Chrome/Edge bulunamadı — sistem varsayılan tarayıcısı açılıyor.")
    webbrowser.open(url, new=2)


def _global_excepthook(exc_type, exc_value, exc_tb) -> None:  # noqa: ANN001
    if _ACTIVE_ENGINE is not None:
        try:
            _ACTIVE_ENGINE.request_emergency_stop()
        except Exception:
            pass
    sys.stderr.write("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))


def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
    if _ACTIVE_ENGINE is not None:
        try:
            _ACTIVE_ENGINE.request_emergency_stop()
        except Exception:
            pass
    tname = args.thread.name if args.thread is not None else "unknown"
    err_text = "".join(
        traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
    )
    sys.stderr.write(f"[WEB-THREAD-ERR] {tname}: {err_text}\n")


def _signal_handler(_signum, _frame) -> None:  # noqa: ANN001
    if _ACTIVE_ENGINE is not None:
        try:
            _ACTIVE_ENGINE.request_emergency_stop()
            _ACTIVE_ENGINE._shutdown_requested = True
            _ACTIVE_ENGINE._stop_event.set()
        except Exception:
            pass


def _configure_pi_stream_defaults(cfg: AppConfig, headless: bool) -> None:
    """Apply headless defaults and optional explicit process environment overrides."""
    for name, attr, headless_default, minimum in (
        ("NEO_SCRCPY_MAX_SIZE", "scrcpy_max_size", 960, 160),
        ("NEO_SCRCPY_MAX_FPS", "scrcpy_max_fps", 30, 1),
        ("NEO_NCNN_THREADS", "ncnn_threads", 3, 1),
    ):
        raw = os.environ.get(name)
        if headless:
            setattr(cfg, attr, headless_default)
        if raw:
            try:
                setattr(cfg, attr, max(minimum, int(raw)))
            except ValueError:
                pass


def main(argv: Optional[list[str]] = None) -> int:
    global _ACTIVE_ENGINE, _LOCK_PATH
    parser = argparse.ArgumentParser(description="Neo Autonomy Web Kontrol Arayüzü")
    parser.add_argument(
        "--source",
        choices=("direct", "window"),
        default="direct",
        help="Video akış kaynağı: direct (PyAV H.264) veya window (pencere yakalama)",
    )
    parser.add_argument(
        "--browser",
        choices=("default", "app"),
        default="default",
        help="Tarayıcı açılış modu: default (sistem varsayılan tarayıcısı) veya app (Chrome/Edge uygulama penceresi)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Tarayıcıyı otomatik açma; yalnızca URL'yi yazdır.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Ekransız (headless) mod: tarayıcı açmaz, pencere yakalamaya düşmez (DISPLAY yoksa otomatiktir).",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Dinlenecek IP adresi (varsayılan: 0.0.0.0 — LAN erişimi açık).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Dinlenecek port (varsayılan: 8000; 0 verilirse boş port seçilir).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Sabit oturum tokenı (veya NEO_WEB_TOKEN env); verilmezse rastgele üretilir.",
    )
    parser.add_argument(
        "--service",
        "--persistent",
        dest="service",
        action="store_true",
        help="Kalıcı servis modu: sekme kapandığında anında HOVER'a geçer ancak sunucuyu açık tutar.",
    )
    cli_args = parser.parse_args(argv)

    headless_active = bool(cli_args.headless or is_headless_env())
    no_browser = bool(cli_args.no_browser or headless_active)
    bind_host = str(cli_args.host or "0.0.0.0")
    allow_lan = bind_host not in ("127.0.0.1", "localhost", "::1")

    print(
        "[WEB] Neo Autonomy Pi / Web Kontrol Arayüzü başlatılıyor "
        f"(headless={headless_active}, service={bool(cli_args.service)}, host={bind_host})."
    )
    root_dir = Path(__file__).resolve().parent
    try:
        _LOCK_PATH = acquire_process_lock(root_dir)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    sys.excepthook = _global_excepthook
    threading.excepthook = _thread_excepthook
    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _signal_handler)
    _enable_windows_dpi_awareness()

    port = int(cli_args.port) if int(cli_args.port) > 0 else _find_free_port(bind_host)
    token = (cli_args.token or os.environ.get("NEO_WEB_TOKEN") or "").strip() or generate_session_token()
    cfg = AppConfig()
    _configure_pi_stream_defaults(cfg, headless_active)
    env_imgsz = os.environ.get("NEO_INFERENCE_IMGSZ")
    if env_imgsz:
        try:
            cfg.inference_imgsz = max(160, int(env_imgsz))
            cfg.yolo_imgsz = cfg.inference_imgsz
        except ValueError:
            pass
    if cli_args.source == "direct":
        engine = FlightEngine(cfg, load_models_async=True, start_workers=True)
        direct_src = DirectStreamSource(
            max_size=cfg.scrcpy_max_size,
            bitrate=cfg.scrcpy_bitrate,
            max_fps=cfg.scrcpy_max_fps,
            device_serial=cfg.adb_device_serial,
            stale_timeout_sec=cfg.frame_freeze_timeout_sec,
        )
        if headless_active:
            engine.frame_source = direct_src
        else:
            win_src = WindowCaptureSource(engine.scrcpy, engine.capture_worker)
            engine.frame_source = AutoFallbackFrameSource(direct_src, win_src)
    else:
        engine = FlightEngine(cfg, load_models_async=True, start_workers=True)
    _ACTIVE_ENGINE = engine
    ai_log = AiLog(root_dir, engine)
    try:
        ai_log.start()
    except (OSError, RuntimeError):
        print("[AI-LOG] Tanı kaydı başlatılamadı; uçuş kontrolü devam ediyor.", file=sys.stderr)
        ai_log = None
    if ai_log is not None:
        engine.ai_log = ai_log
        if cli_args.source == "direct":
            direct_src.diagnostic_event = ai_log.emit
        engine.add_event_listener(ai_log.on_event)

    def _request_engine_shutdown() -> None:
        print("[WEB] Birincil tarayıcı sekmesi kapandı (2.5 sn içinde yeniden bağlanılmadı); güvenli kapanış başlatılıyor.")
        try:
            engine.adb.release_touch(emergency=True)
        except Exception:
            pass
        engine._shutdown_requested = True
        engine._stop_event.set()

    app = create_app(
        engine,
        port=port,
        session_token=token,
        controller_shutdown_grace_sec=0.0 if cli_args.service else 2.5,
        on_server_shutdown_requested=None if cli_args.service else _request_engine_shutdown,
        allow_lan=allow_lan,
    )
    uv_config = uvicorn.Config(
        app, host=bind_host, port=port, log_level="warning", access_log=False
    )
    server = uvicorn.Server(uv_config)
    srv_thread = threading.Thread(
        target=server.run, name="UvicornServerThread", daemon=True
    )
    srv_thread.start()

    try:
        if not _wait_for_health(port, timeout_sec=15.0):
            print(
                f"[WEB-ERR] Sunucu 127.0.0.1:{port} üzerinde 15 sn içinde hazır olmadı.",
                file=sys.stderr,
            )
            return 1

        lan_ip = _detect_lan_ip() if allow_lan else bind_host
        local_url = f"http://127.0.0.1:{port}/?token={token}"
        launch_url = f"http://{lan_ip}:{port}/?token={token}"
        if not no_browser:
            _launch_browser(local_url, root_dir / ".web_profile", mode=cli_args.browser)
        access_path = root_dir / ".neo_access_url"
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(access_path, flags, 0o600)
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as access_file:
                access_file.write(launch_url + "\n")
        except OSError as exc:
            print(f"[WEB-ERR] Erişim dosyası yazılamadı: {exc}", file=sys.stderr)
        print(f"[WEB] Arayüz hazır (LAN):   {launch_url}")
        if allow_lan:
            print(f"[WEB] Yerel erişim:        {local_url}")
        if cli_args.service:
            print("[WEB] Kalıcı servis modu aktif: sekme kapanınca takip durdurulur ve joystick bırakma denenir.")
        else:
            print("[WEB] (Sekme bağlantısı kesilirse takip durdurulur ve joystick bırakma denenir.)")

        # Main thread runs DualSense + control loop (SDL2 requirement)
        engine.run_loop()
        return 0
    finally:
        notify_shutdown = getattr(app.state, "notify_server_shutdown", None)
        if callable(notify_shutdown):
            notify_shutdown()
            time.sleep(0.15)
        server.should_exit = True
        engine.shutdown()
        if ai_log is not None:
            ai_log.stop()
        srv_thread.join(timeout=2.0)
        release_process_lock(_LOCK_PATH)


if __name__ == "__main__":
    sys.exit(main())
