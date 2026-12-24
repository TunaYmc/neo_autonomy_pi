"""Zero-latency 1 Hz cached cross-platform CPU & RAM telemetry sampler (stdlib only)."""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class SystemMetrics:
    proc_cpu_pct: float = 0.0
    proc_ram_mb: float = 0.0
    sys_ram_pct: float = 0.0
    sampled_ts: float = 0.0


def _sample_posix_ps(pid: int) -> Tuple[float, float]:
    """Read (proc_cpu_pct, proc_ram_mb) via `ps -o %cpu=,rss= -p <pid>` on macOS/Linux."""
    try:
        res = subprocess.run(
            ["ps", "-o", "%cpu=,rss=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=0.8,
            check=False,
        )
        if res.returncode != 0:
            return (0.0, 0.0)
        parts = res.stdout.strip().split()
        if len(parts) < 2:
            return (0.0, 0.0)
        cpu_pct = max(0.0, float(parts[0].replace(",", ".")))
        rss_kb = max(0.0, float(parts[1]))
        return (round(cpu_pct, 1), round(rss_kb / 1024.0, 1))
    except Exception:
        return (0.0, 0.0)


def _sample_linux_sys_ram_pct() -> float:
    try:
        total_kb = 0.0
        avail_kb = 0.0
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_kb = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = float(line.split()[1])
                if total_kb > 0.0 and avail_kb > 0.0:
                    break
        if total_kb <= 0.0:
            return 0.0
        used_pct = ((total_kb - avail_kb) / total_kb) * 100.0
        return round(max(0.0, min(100.0, used_pct)), 1)
    except Exception:
        return 0.0


def _sample_darwin_sys_ram_pct() -> float:
    try:
        mem_res = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=0.8,
            check=False,
        )
        vm_res = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            timeout=0.8,
            check=False,
        )
        if mem_res.returncode != 0 or vm_res.returncode != 0:
            return 0.0
        total_bytes = float(mem_res.stdout.strip())
        if total_bytes <= 0.0:
            return 0.0
        vm_txt = vm_res.stdout
        ps_match = re.search(r"page size of (\d+) bytes", vm_txt)
        page_size = float(ps_match.group(1)) if ps_match else 4096.0
        pages_used = 0.0
        for key in (
            "Pages active",
            "Pages wired down",
            "Pages occupied by compressor",
        ):
            m = re.search(rf"^{re.escape(key)}:\s+(\d+)\.", vm_txt, re.MULTILINE)
            if m:
                pages_used += float(m.group(1))
        used_pct = ((pages_used * page_size) / total_bytes) * 100.0
        return round(max(0.0, min(100.0, used_pct)), 1)
    except Exception:
        return 0.0


class _WindowsSamplerState:
    def __init__(self) -> None:
        self.prev_wall: float = 0.0
        self.prev_proc_time: float = 0.0

    def sample(self) -> Tuple[float, float, float]:
        if sys.platform != "win32":
            return (0.0, 0.0, 0.0)
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            class _FILETIME(ctypes.Structure):
                _fields_ = [
                    ("dwLowDateTime", ctypes.c_ulong),
                    ("dwHighDateTime", ctypes.c_ulong),
                ]

            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            h_proc = k32.GetCurrentProcess()

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            sys_ram_pct = float(ms.dwMemoryLoad) if k32.GlobalMemoryStatusEx(ctypes.byref(ms)) else 0.0

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            proc_ram_mb = (
                float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
                if psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb)
                else 0.0
            )

            ft_create, ft_exit, ft_kernel, ft_user = (
                _FILETIME(),
                _FILETIME(),
                _FILETIME(),
                _FILETIME(),
            )
            cpu_pct = 0.0
            if k32.GetProcessTimes(
                h_proc,
                ctypes.byref(ft_create),
                ctypes.byref(ft_exit),
                ctypes.byref(ft_kernel),
                ctypes.byref(ft_user),
            ):
                k_sec = ((ft_kernel.dwHighDateTime << 32) | ft_kernel.dwLowDateTime) * 1e-7
                u_sec = ((ft_user.dwHighDateTime << 32) | ft_user.dwLowDateTime) * 1e-7
                now_wall = time.monotonic()
                proc_t = k_sec + u_sec
                if self.prev_wall > 0.0 and now_wall > self.prev_wall:
                    ncpu = max(1, os.cpu_count() or 1)
                    cpu_pct = ((proc_t - self.prev_proc_time) / (now_wall - self.prev_wall) / ncpu) * 100.0
                self.prev_wall = now_wall
                self.prev_proc_time = proc_t
            return (round(max(0.0, cpu_pct), 1), round(max(0.0, proc_ram_mb), 1), round(sys_ram_pct, 1))
        except Exception:
            return (0.0, 0.0, 0.0)


class SystemMetricsSampler:
    """1 Hz background sampler whose `snapshot()` returns cached values in O(1) without blocking."""

    def __init__(self, interval_sec: float = 1.0, pid: Optional[int] = None) -> None:
        self._interval = max(0.2, float(interval_sec))
        self._pid = int(pid) if pid is not None else os.getpid()
        self._lock = threading.Lock()
        self._latest = SystemMetrics()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._win_state = _WindowsSamplerState()
        self._linux_prev_wall: Optional[float] = None
        self._linux_prev_cpu: Optional[float] = None
        self._linux_sample_lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, name="SystemMetricsThread", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _sample_linux_proc(self) -> Tuple[float, float]:
        """Read process CPU deltas and RSS without spawning a process."""
        base = "/proc/self" if self._pid == os.getpid() else f"/proc/{self._pid}"
        with self._linux_sample_lock:
            with open(f"{base}/stat", "r", encoding="utf-8") as fh:
                stat = fh.read()
            closing = stat.rfind(")")
            if closing < 0:
                raise ValueError("invalid proc stat")
            fields = stat[closing + 1:].split()
            ticks = int(fields[11]) + int(fields[12])
            cpu_seconds = ticks / float(os.sysconf("SC_CLK_TCK"))
            rss_kb = None
            with open(f"{base}/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss_kb = float(line.split()[1])
                        break
            if rss_kb is None:
                raise ValueError("missing VmRSS")
            now = time.monotonic()
            cpu_pct = 0.0
            if self._linux_prev_wall is not None and self._linux_prev_cpu is not None and now > self._linux_prev_wall:
                cpu_pct = max(0.0, (cpu_seconds - self._linux_prev_cpu) / (now - self._linux_prev_wall) * 100.0)
            self._linux_prev_wall, self._linux_prev_cpu = now, cpu_seconds
            return (round(cpu_pct, 1), round(max(0.0, rss_kb) / 1024.0, 1))

    def sample_once(self) -> SystemMetrics:
        """Collect one measurement synchronously (called from background thread)."""
        if sys.platform == "win32":
            cpu, ram_mb, sys_ram = self._win_state.sample()
        else:
            if sys.platform.startswith("linux"):
                try:
                    cpu, ram_mb = self._sample_linux_proc()
                except (OSError, ValueError, IndexError, ZeroDivisionError):
                    cpu, ram_mb = _sample_posix_ps(self._pid)
            else:
                cpu, ram_mb = _sample_posix_ps(self._pid)
            if sys.platform == "darwin":
                sys_ram = _sample_darwin_sys_ram_pct()
            else:
                sys_ram = _sample_linux_sys_ram_pct()
        m = SystemMetrics(
            proc_cpu_pct=cpu,
            proc_ram_mb=ram_mb,
            sys_ram_pct=sys_ram,
            sampled_ts=time.monotonic(),
        )
        with self._lock:
            self._latest = m
        return m

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self.sample_once()
            self._stop_event.wait(self._interval)

    def snapshot(self) -> SystemMetrics:
        """O(1) lock-light read of the most recent cached metrics."""
        with self._lock:
            return self._latest

    def snapshot_dict(self) -> Dict[str, Any]:
        m = self.snapshot()
        return {
            "proc_cpu_pct": m.proc_cpu_pct,
            "proc_ram_mb": m.proc_ram_mb,
            "sys_ram_pct": m.sys_ram_pct,
        }


_SHARED_SAMPLER_LOCK = threading.Lock()
_SHARED_SAMPLER: Optional[SystemMetricsSampler] = None


def get_system_metrics_sampler() -> SystemMetricsSampler:
    """Return a shared, started 1 Hz SystemMetricsSampler singleton."""
    global _SHARED_SAMPLER
    with _SHARED_SAMPLER_LOCK:
        if _SHARED_SAMPLER is None:
            _SHARED_SAMPLER = SystemMetricsSampler(interval_sec=1.0)
            _SHARED_SAMPLER.start()
        return _SHARED_SAMPLER
