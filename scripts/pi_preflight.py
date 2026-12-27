#!/usr/bin/env python3
"""Headless Raspberry Pi 4B pre-flight check CLI (stdlib + optional evdev)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import grp
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Callable, List, Optional, Tuple

try:
    import evdev  # type: ignore
except ImportError:  # pragma: no cover
    evdev = None  # type: ignore


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # "OK" | "WARN" | "FAIL"
    detail: str


def _run_cmd(cmd: List[str], timeout: float = 3.0) -> Tuple[int, str]:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return (res.returncode, (res.stdout or "") + (res.stderr or ""))
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
        return (127, str(exc))


def check_user_groups() -> CheckResult:
    if os.name != "posix":
        return CheckResult("User Groups", "WARN", "POSIX dışı ortam; grup kontrolü atlandı.")
    try:
        gids = set(os.getgroups())
        gids.add(os.getgid())
        names = {grp.getgrgid(g).gr_name for g in gids if g >= 0}
    except Exception as exc:
        return CheckResult("User Groups", "WARN", f"Gruplar okunamadı: {exc}")
    missing = [g for g in ("input", "plugdev") if g not in names]
    if not missing:
        return CheckResult("User Groups", "OK", "input ve plugdev grupları mevcut.")
    return CheckResult(
        "User Groups",
        "WARN",
        f"Eksik gruplar: {', '.join(missing)} (sudo usermod -aG {','.join(missing)} $USER).",
    )


def check_adb_and_device(runner: Callable[[List[str]], Tuple[int, str]] = _run_cmd) -> CheckResult:
    if shutil.which("adb") is None:
        return CheckResult("ADB & Device", "FAIL", "adb bulunamadı (sudo apt install adb).")
    rc, out = runner(["adb", "devices"])
    if rc != 0:
        return CheckResult("ADB & Device", "WARN", f"adb devices başarısız: {out.strip()}")
    states: List[Tuple[str, str]] = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2:
            states.append((parts[0], parts[1]))
    if not states:
        return CheckResult("ADB & Device", "WARN", "Bağlı Android cihaz yok (none).")
    serial, state = states[0]
    if state == "unauthorized":
        return CheckResult("ADB & Device", "FAIL", f"{serial}: unauthorized (telefonda USB onayı verin).")
    if state != "device":
        return CheckResult("ADB & Device", "WARN", f"{serial}: {state}.")

    extras: List[str] = []
    b_rc, b_out = runner(["adb", "-s", serial, "shell", "dumpsys", "battery"])
    if b_rc == 0:
        m = re.search(r"level:\s*(\d+)", b_out)
        if m:
            extras.append(f"pil={m.group(1)}%")
    p_rc, p_out = runner(["adb", "-s", serial, "shell", "dumpsys", "power"])
    if p_rc == 0:
        locked = (
            "mWakefulness=Asleep" in p_out
            or "mWakefulness=Dozing" in p_out
            or "Display Power: state=OFF" in p_out
            or "isInteractive=false" in p_out
        )
        extras.append("ekran=KAPALI/KİLİTLİ" if locked else "ekran=AÇIK")
    suffix = f" ({', '.join(extras)})" if extras else ""
    return CheckResult("ADB & Device", "OK", f"{serial}: device{suffix}")


def parse_scrcpy_major_minor(version_output: str) -> Optional[Tuple[int, int]]:
    first = (version_output or "").splitlines()[0] if version_output else ""
    m = re.search(r"scrcpy\s+(\d+)\.(\d+)", first)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def check_scrcpy_version(runner: Callable[[List[str]], Tuple[int, str]] = _run_cmd) -> CheckResult:
    if shutil.which("scrcpy") is None:
        return CheckResult("scrcpy Version", "FAIL", "scrcpy bulunamadı (Android 15+ için 3.1+ kurun).")
    rc, out = runner(["scrcpy", "--version"])
    ver = parse_scrcpy_major_minor(out)
    if rc != 0 or ver is None:
        return CheckResult("scrcpy Version", "FAIL", f"scrcpy sürümü okunamadı: {out.strip()}")
    major, minor = ver
    if (major, minor) < (2, 1):
        return CheckResult("scrcpy Version", "FAIL", f"scrcpy {major}.{minor} çok eski (>= 2.1 gerekli).")
    if (major, minor) < (3, 1):
        return CheckResult(
            "scrcpy Version",
            "WARN",
            f"scrcpy {major}.{minor} (Android 15+ için 3.1+ önerilir).",
        )
    return CheckResult("scrcpy Version", "OK", f"scrcpy {major}.{minor} hazır.")


def _parse_ncnn_imgsz(meta_path: Path) -> Optional[int]:
    if not meta_path.is_file():
        return None
    try:
        txt = meta_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    m = re.search(r"imgsz\s*:\s*(?:\[\s*|-\s*)?(\d+)", txt)
    return int(m.group(1)) if m else None


def check_models(root_dir: Path, expected_imgsz: int = 320) -> CheckResult:
    models_dir = root_dir / "models"
    if not models_dir.is_dir():
        return CheckResult("Models & NCNN", "FAIL", f"models/ klasörü yok: {models_dir}")
    pts = sorted(models_dir.glob("*.pt"))
    ncnn_dirs = [
        d for d in sorted(models_dir.glob("*_ncnn_model"))
        if d.is_dir() and any(d.glob("*.param")) and any(d.glob("*.bin"))
    ]
    if not pts and not ncnn_dirs:
        return CheckResult("Models & NCNN", "FAIL", "models/ altında .pt veya geçerli NCNN modeli bulunamadı.")
    if not ncnn_dirs:
        return CheckResult(
            "Models & NCNN",
            "WARN",
            f"NCNN modeli yok; sadece .pt bulundu ({pts[0].name}). setup_pi.sh ile dönüştürün.",
        )
    ncnn_dir = ncnn_dirs[0]
    exported = _parse_ncnn_imgsz(ncnn_dir / "metadata.yaml")
    if exported is not None and exported != int(expected_imgsz):
        return CheckResult(
            "Models & NCNN",
            "WARN",
            f"{ncnn_dir.name} imgsz={exported}, beklenen={expected_imgsz} (uyuşmazlık).",
        )
    info = f"NCNN={ncnn_dir.name}"
    if exported is not None:
        info += f" (imgsz={exported})"
    if pts:
        info += f", PT={pts[0].name}"
    return CheckResult("Models & NCNN", "OK", info)


def _find_dualsense_evdev() -> Optional[object]:
    if evdev is None:
        return None
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
        except Exception:
            continue
        name = (getattr(dev, "name", "") or "").lower()
        if any(k in name for k in ("dualsense", "wireless controller", "sony")):
            return dev
    return None


def check_dualsense(interactive: bool = False) -> CheckResult:
    if evdev is None:
        return CheckResult("DualSense (evdev)", "WARN", "evdev kurulu değil; kolsuz modda devam edilir.")
    try:
        dev = _find_dualsense_evdev()
    except Exception as exc:
        return CheckResult("DualSense (evdev)", "WARN", f"evdev cihaz taraması başarısız: {exc}")
    if dev is None:
        return CheckResult("DualSense (evdev)", "WARN", "Sony/DualSense kol bağlı değil (opsiyonel).")
    dev_name = getattr(dev, "name", "DualSense")
    dev_path = getattr(dev, "path", "")
    if interactive:
        print(f"[PAD] 5 saniye canlı test başlıyor: {dev_name} ({dev_path}) — Stick / Circle / Triangle deneyin...")
        deadline = time.monotonic() + 5.0
        seen = 0
        try:
            import select

            while time.monotonic() < deadline:
                r, _, _ = select.select([dev.fd], [], [], 0.2)
                if not r:
                    continue
                for event in dev.read():
                    if event.type in (evdev.ecodes.EV_ABS, evdev.ecodes.EV_KEY):
                        seen += 1
                        if event.type == evdev.ecodes.EV_KEY and event.value == 1:
                            print(f"  [KEY] code={event.code}")
                        elif event.type == evdev.ecodes.EV_ABS and seen % 10 == 0:
                            print(f"  [ABS] code={event.code} val={event.value}")
        except Exception as exc:
            return CheckResult("DualSense (evdev)", "WARN", f"Etkileşimli test hatası: {exc}")
        return CheckResult("DualSense (evdev)", "OK", f"{dev_name} ({dev_path}) — {seen} olay alındı.")
    return CheckResult("DualSense (evdev)", "OK", f"{dev_name} ({dev_path}) algılandı.")


def parse_throttled_flags(output: str) -> Optional[int]:
    m = re.search(r"throttled=0x([0-9a-fA-F]+)", output or "")
    if not m:
        return None
    return int(m.group(1), 16)


def check_thermal_ram_throttle(
    thermal_path: Path = Path("/sys/class/thermal/thermal_zone0/temp"),
    meminfo_path: Path = Path("/proc/meminfo"),
    runner: Callable[[List[str]], Tuple[int, str]] = _run_cmd,
) -> CheckResult:
    parts: List[str] = []
    status = "OK"

    try:
        temp_c = float(thermal_path.read_text(encoding="utf-8").strip()) / 1000.0
        parts.append(f"CPU={temp_c:.1f}C")
        if temp_c >= 80.0:
            status = "FAIL"
        elif temp_c >= 70.0 and status == "OK":
            status = "WARN"
    except (OSError, ValueError):
        parts.append("CPU=okunamadı")
        if status == "OK":
            status = "WARN"

    try:
        mem_txt = meminfo_path.read_text(encoding="utf-8", errors="ignore")
        mt = re.search(r"MemTotal:\s*(\d+)\s*kB", mem_txt)
        ma = re.search(r"MemAvailable:\s*(\d+)\s*kB", mem_txt)
        if mt and ma:
            total_mb = int(mt.group(1)) / 1024.0
            avail_mb = int(ma.group(1)) / 1024.0
            parts.append(f"RAM={avail_mb:.0f}/{total_mb:.0f}MB boş")
    except OSError:
        pass

    if shutil.which("vcgencmd") is not None:
        rc, out = runner(["vcgencmd", "get_throttled"])
        flags = parse_throttled_flags(out) if rc == 0 else None
        if flags is not None:
            if flags & 0x1:
                status = "FAIL"
                parts.append("throttled=DÜŞÜK_VOLTAJ_AKTİF")
            elif flags & 0x4:
                if status == "OK":
                    status = "WARN"
                parts.append("throttled=TERMAL_KISMA_AKTİF")
            elif flags & (0x10000 | 0x40000):
                if status == "OK":
                    status = "WARN"
                parts.append(f"throttled=0x{flags:x}(geçmiş)")
            else:
                parts.append("throttled=0x0")

    return CheckResult("Thermal / RAM / Power", status, ", ".join(parts))


def check_service_and_url(
    root_dir: Path, runner: Callable[[List[str]], Tuple[int, str]] = _run_cmd
) -> CheckResult:
    parts: List[str] = []
    status = "OK"

    if shutil.which("systemctl") is not None:
        rc, out = runner(["systemctl", "is-active", "neo-autonomy-pi.service"])
        svc = out.strip() or ("active" if rc == 0 else "inactive")
        parts.append(f"service={svc}")
        if svc != "active":
            status = "WARN"
    else:
        parts.append("service=systemctl_yok")
        status = "WARN"

    url_file = root_dir / ".neo_access_url"
    if url_file.is_file():
        try:
            url_txt = url_file.read_text(encoding="utf-8", errors="ignore").strip()
            parts.append("access_url=mevcut" if url_txt else "access_url=boş")
            if not url_txt:
                status = "WARN"
        except OSError:
            parts.append("access_url=okunamadı")
            status = "WARN"
    else:
        parts.append("access_url=yok")
        status = "WARN"

    return CheckResult("Service & Access URL", status, ", ".join(parts))


def run_all_checks(
    root_dir: Path,
    expected_imgsz: int = 320,
    interactive_pad: bool = False,
) -> List[CheckResult]:
    return [
        check_user_groups(),
        check_adb_and_device(),
        check_scrcpy_version(),
        check_models(root_dir, expected_imgsz=expected_imgsz),
        check_dualsense(interactive=interactive_pad),
        check_thermal_ram_throttle(),
        check_service_and_url(root_dir),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Neo Autonomy Pi saha öncesi kontrol aracı")
    parser.add_argument("--interactive-pad", action="store_true", help="5 sn canlı DualSense evdev testi")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Proje kök dizini",
    )
    parser.add_argument("--expected-imgsz", type=int, default=320, help="Beklenen NCNN imgsz (varsayılan: 320)")
    args = parser.parse_args(argv)

    results = run_all_checks(
        root_dir=args.root.resolve(),
        expected_imgsz=args.expected_imgsz,
        interactive_pad=args.interactive_pad,
    )
    print(f"{'Durum':<7} | {'Kontrol':<24} | Detay")
    print("-" * 78)
    for r in results:
        tag = f"[{r.status}]"
        print(f"{tag:<7} | {r.name:<24} | {r.detail}")
    has_fail = any(r.status == "FAIL" for r in results)
    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
