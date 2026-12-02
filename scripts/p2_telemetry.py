#!/usr/bin/env python3
"""Low-overhead host/GPU telemetry sampler for the single-request P2 campaign."""
from __future__ import annotations

import csv
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager


def _read_proc_meminfo():
    result = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            fields = rest.split()
            if fields and fields[0].isdigit():
                result[key] = int(fields[0]) * 1024
    except OSError:
        pass
    return result


def _read_vmstat():
    result = {}
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            key, _, value = line.partition(" ")
            if value.isdigit() and key in {"pswpin", "pswpout", "pgfault", "pgmajfault"}:
                result[key] = int(value)
    except OSError:
        pass
    if not result and platform.system() == "Darwin":
        try:
            raw = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=2)
            for line in raw.splitlines():
                key, sep, value = line.partition(":")
                if not sep:
                    continue
                digits = "".join(ch for ch in value if ch.isdigit())
                if digits:
                    counter = {"Translation faults": "vm_translation_faults",
                               "Pageins": "vm_pageins", "Pageouts": "vm_pageouts",
                               "Swapins": "vm_swapins", "Swapouts": "vm_swapouts"}.get(key.strip())
                    if counter:
                        result[counter] = int(digits)
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def _apple_gpu_stats():
    if platform.system() != "Darwin":
        return {}
    try:
        raw = subprocess.check_output(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=2)
        start = raw.find('"PerformanceStatistics" = {')
        if start < 0:
            return {}
        end = raw.find("}", start)
        blob = raw[start:end]
        def value(key):
            import re
            match = re.search(r'"' + re.escape(key) + r'"\s*=\s*(\d+)', blob)
            return int(match.group(1)) if match else None
        return {"apple_gpu_device_util_pct": value("Device Utilization %"),
                "apple_gpu_renderer_util_pct": value("Renderer Utilization %"),
                "apple_gpu_tiler_util_pct": value("Tiler Utilization %"),
                "apple_gpu_alloc_system_memory_bytes": value("Alloc system memory"),
                "apple_gpu_in_use_system_memory_bytes": value("In use system memory")}
    except (OSError, subprocess.SubprocessError):
        return {}


def _gpu_rows(device_index=None):
    binary = shutil.which("nvidia-smi")
    if not binary:
        return []
    query = ("index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,"
             "clocks.current.graphics,clocks.current.memory,driver_version,name")
    try:
        raw = subprocess.check_output([binary, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=2)
        rows = []
        for line in raw.splitlines():
            fields = [x.strip() for x in line.split(",")]
            if len(fields) != 11:
                continue
            idx = int(fields[0])
            if device_index is not None and idx != device_index:
                continue
            def number(s):
                try:
                    return float(s)
                except ValueError:
                    return None
            rows.append({"gpu_index": idx, "gpu_util_pct": number(fields[1]),
                         "gpu_memory_util_pct": number(fields[2]), "gpu_memory_used_mib": number(fields[3]),
                         "gpu_memory_total_mib": number(fields[4]), "gpu_power_w": number(fields[5]),
                         "gpu_temperature_c": number(fields[6]), "gpu_clock_graphics_mhz": number(fields[7]),
                         "gpu_clock_memory_mhz": number(fields[8]), "gpu_driver_version": fields[9],
                         "gpu_name": fields[10]})
        return rows
    except (OSError, subprocess.SubprocessError):
        return []


class Telemetry:
    def __init__(self, output_dir, interval_s=1.0, device_index=None):
        self.output_dir = Path(output_dir)
        self.interval_s = interval_s
        self.device_index = device_index
        self.path = self.output_dir / "telemetry.csv"
        self._stop = threading.Event()
        self._thread = None
        self._writer = None
        self._file = None
        self._lock = threading.Lock()
        self._phase = "idle"
        self._metadata = {}

    def _sample(self):
        mem = _read_proc_meminfo()
        vm = _read_vmstat()
        row = {"timestamp_unix": time.time(), "monotonic_s": time.monotonic(), "phase": self._phase,
               "metadata_json": json.dumps(self._metadata, sort_keys=True),
               "host_mem_total_bytes": mem.get("MemTotal"), "host_mem_available_bytes": mem.get("MemAvailable"),
               "swap_total_bytes": mem.get("SwapTotal"), "swap_free_bytes": mem.get("SwapFree"),
               "pswpin": None, "pswpout": None, "pgfault": None, "pgmajfault": None,
               "vm_translation_faults": None, "vm_pageins": None, "vm_pageouts": None,
               "vm_swapins": None, "vm_swapouts": None, "cpu_util_pct": None, "cpu_count": None,
               "disk_read_bytes": None, "disk_write_bytes": None,
               "gpu_index": None, "gpu_util_pct": None, "gpu_memory_util_pct": None,
               "gpu_memory_used_mib": None, "gpu_memory_total_mib": None, "gpu_power_w": None,
               "gpu_temperature_c": None, "gpu_clock_graphics_mhz": None, "gpu_clock_memory_mhz": None,
               "gpu_driver_version": None, "gpu_name": None, "apple_gpu_device_util_pct": None,
               "apple_gpu_renderer_util_pct": None, "apple_gpu_tiler_util_pct": None,
               "apple_gpu_alloc_system_memory_bytes": None, "apple_gpu_in_use_system_memory_bytes": None, **vm}
        for gpu in _gpu_rows(self.device_index):
            row.update(gpu)
            break
        row.update(_apple_gpu_stats())
        try:
            import psutil
            cpu = psutil.cpu_percent(interval=None)
            row["cpu_util_pct"] = cpu
            row["cpu_count"] = psutil.cpu_count()
            memory = psutil.virtual_memory()
            row["host_mem_total_bytes"] = row.get("host_mem_total_bytes") or memory.total
            row["host_mem_available_bytes"] = row.get("host_mem_available_bytes") or memory.available
            swap = psutil.swap_memory()
            row["swap_total_bytes"] = row.get("swap_total_bytes") or swap.total
            row["swap_free_bytes"] = row.get("swap_free_bytes") or max(0, swap.total - swap.used)
            io = psutil.disk_io_counters()
            if io:
                row["disk_read_bytes"] = io.read_bytes
                row["disk_write_bytes"] = io.write_bytes
        except ImportError:
            pass
        return row

    def _run(self):
        while not self._stop.is_set():
            row = self._sample()
            with self._lock:
                if self._writer is None:
                    self._file = self.path.open("w", newline="", encoding="utf-8")
                    self._writer = csv.DictWriter(self._file, fieldnames=list(row))
                    self._writer.writeheader()
                self._writer.writerow(row)
                self._file.flush()
            self._stop.wait(self.interval_s)

    @contextmanager
    def sample(self, label, metadata=None):
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("telemetry sample blocks cannot overlap")
            self._phase = label
            self._metadata = metadata or {}
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        try:
            yield
        finally:
            self._stop.set()
            self._thread.join(timeout=max(2.0, self.interval_s * 2))
            with self._lock:
                self._phase = "idle"
                self._metadata = {}

    def close(self):
        if self._thread and self._thread.is_alive():
            self._stop.set()
            self._thread.join(timeout=2)
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None

    def __enter__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(self, *_):
        self.close()
