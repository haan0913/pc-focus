"""
Background metrics collector — GPU, CPU, RAM, inference API KPIs.

Runs in a daemon thread; pushes MetricsSnapshot objects into a queue.Queue
that the GUI drains on every refresh tick.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass

import psutil
import requests

logger = logging.getLogger(__name__)

# Attempt to import nvitop; graceful fallback if unavailable.
try:
    from nvitop import Device as NvDevice
    from nvitop import NA as _NVITOP_NA
    _NVITOP_OK = True
except Exception:  # noqa: BLE001
    _NVITOP_NA = None  # type: ignore[assignment]
    _NVITOP_OK = False


def _int(val) -> int | None:
    """Cast nvitop value to int, returning None for NA / unavailable."""
    if val is _NVITOP_NA or val is None:
        return None
    try:
        return int(val)
    except Exception:
        return None


def _float(val) -> float | None:
    if val is _NVITOP_NA or val is None:
        return None
    try:
        return float(val)
    except Exception:
        return None


@dataclass
class MetricsSnapshot:
    ts: float = 0.0

    # ── GPU (None when monitoring unavailable) ────────────────────────────
    gpu_name: str | None = None
    gpu_util: int | None = None        # 0-100 %
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None
    gpu_temp: int | None = None        # °C
    power_w: float | None = None       # Watts
    power_limit_w: float | None = None # Watts — TDP cap
    gpu_clock_mhz: int | None = None   # graphics clock
    mem_clock_mhz: int | None = None   # memory clock

    # ── System ────────────────────────────────────────────────────────────
    cpu_pct: float = 0.0
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0

    # ── Inference (None when no backend active / no metrics endpoint) ─────
    tokens_per_sec: float | None = None    # llama.cpp predicted_tokens_seconds
    kv_cache_pct: float | None = None      # llama.cpp kv_cache_usage_ratio * 100
    requests_active: int | None = None     # llama.cpp requests_processing
    context_tokens: int | None = None      # llama.cpp kv_cache_tokens


class MetricsCollector:
    """
    Daemon thread that polls hardware and inference metrics every `poll_ms`
    milliseconds. Inference endpoints are polled 4× less often (every 2 s
    at the default 500 ms GPU interval).
    """

    def __init__(self, out_queue: queue.Queue, poll_ms: int = 500):
        self._queue = out_queue
        self._poll_s = poll_ms / 1000.0
        self._running = False
        self._thread: threading.Thread | None = None
        self._device = None
        self._gpu_name: str | None = None
        self._tick = 0

        if _NVITOP_OK:
            try:
                self._device = NvDevice(0)
                self._gpu_name = self._device.name()
                logger.info(f"GPU monitoring active: {self._gpu_name}")
            except Exception as exc:
                logger.warning(f"GPU monitoring unavailable: {exc}")

    # ── lifecycle ─────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="metrics-collector"
        )
        self._thread.start()
        logger.debug("MetricsCollector started")

    def stop(self) -> None:
        self._running = False

    # ── internal ──────────────────────────────────────────────────────────

    def _loop(self) -> None:
        while self._running:
            snap = self._collect()
            # Drop oldest snapshot if consumer is lagging
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._queue.put_nowait(snap)
            except queue.Full:
                pass
            self._tick += 1
            time.sleep(self._poll_s)

    def _collect(self) -> MetricsSnapshot:
        snap = MetricsSnapshot(ts=time.monotonic(), gpu_name=self._gpu_name)
        self._collect_gpu(snap)
        self._collect_system(snap)
        if self._tick % 4 == 0:      # every ~2 s
            self._collect_inference(snap)
        return snap

    # ── GPU ───────────────────────────────────────────────────────────────

    def _collect_gpu(self, snap: MetricsSnapshot) -> None:
        if not self._device:
            return
        try:
            snap.gpu_util = _int(self._device.gpu_utilization())

            mu = self._device.memory_used()
            mt = self._device.memory_total()
            snap.vram_used_mb = _int(mu) // (1024 * 1024) if _int(mu) is not None else None
            snap.vram_total_mb = _int(mt) // (1024 * 1024) if _int(mt) is not None else None

            snap.gpu_temp = _int(self._device.temperature())

            pu = _float(self._device.power_usage())
            snap.power_w = pu / 1000.0 if pu is not None else None

            pl = _float(self._device.power_limit())
            snap.power_limit_w = pl / 1000.0 if pl is not None else None

            snap.gpu_clock_mhz = _int(self._device.graphics_clock())
            snap.mem_clock_mhz = _int(self._device.memory_clock())
        except Exception as exc:
            logger.debug(f"GPU collection error: {exc}")

    # ── System ────────────────────────────────────────────────────────────

    def _collect_system(self, snap: MetricsSnapshot) -> None:
        try:
            snap.cpu_pct = psutil.cpu_percent()
            vm = psutil.virtual_memory()
            snap.ram_used_gb = vm.used / (1024 ** 3)
            snap.ram_total_gb = vm.total / (1024 ** 3)
        except Exception as exc:
            logger.debug(f"System collection error: {exc}")

    # ── Inference ─────────────────────────────────────────────────────────

    def _collect_inference(self, snap: MetricsSnapshot) -> None:
        """Try llama.cpp /metrics (richest), then skip Ollama (no TPS)."""
        try:
            resp = requests.get("http://localhost:8080/metrics", timeout=1)
            if resp.status_code == 200:
                self._parse_llama_metrics(resp.text, snap)
        except Exception:
            pass

    @staticmethod
    def _parse_llama_metrics(text: str, snap: MetricsSnapshot) -> None:
        """Parse Prometheus text format from llama-server /metrics."""
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            name = parts[0]
            try:
                val = float(parts[-1])
            except ValueError:
                continue

            if name == "llamacpp:predicted_tokens_seconds":
                snap.tokens_per_sec = val
            elif name == "llamacpp:kv_cache_usage_ratio":
                snap.kv_cache_pct = val * 100.0
            elif name == "llamacpp:requests_processing":
                snap.requests_active = int(val)
            elif name == "llamacpp:kv_cache_tokens":
                snap.context_tokens = int(val)
