import requests
import psutil
import logging
from .base import InferenceBackend, InferenceInfo

logger = logging.getLogger(__name__)

LLAMA_EXE_NAMES = {"llama-server.exe", "llama-cli.exe", "llama.exe", "server.exe"}


class LlamaCppBackend(InferenceBackend):
    def __init__(self, host: str = "http://localhost:8080"):
        self.host = host.rstrip("/")

    def detect(self) -> InferenceInfo | None:
        proc_info = self._find_proc()
        if not proc_info:
            return None

        pid, exe_name, cmdline = proc_info
        n_gpu_layers, n_total_layers = self._parse_layers(cmdline)
        gpu_fraction = self._gpu_fraction_from_api() or self._gpu_fraction_from_layers(n_gpu_layers, n_total_layers)
        vram_mb = self._estimate_vram_from_proc(pid)

        logger.info(
            f"llama.cpp: pid={pid}, ngl={n_gpu_layers}/{n_total_layers}, "
            f"gpu_fraction={gpu_fraction:.0%}"
        )
        return InferenceInfo(
            backend="llama_cpp",
            model_name=self._model_name_from_cmdline(cmdline),
            gpu_fraction=gpu_fraction,
            vram_mb=vram_mb,
            total_mb=vram_mb,  # best estimate without full model size
            process_name=exe_name,
            pid=pid,
        )

    def _gpu_fraction_from_api(self) -> float | None:
        """Try /props endpoint for n_gpu_layers info."""
        try:
            resp = requests.get(f"{self.host}/props", timeout=2)
            if resp.status_code != 200:
                return None
            data = resp.json()
            # llama.cpp /props may include total_slots, model_path etc.
            # n_gpu_layers not always exposed — use as confirmation only
            if "n_gpu_layers" in data:
                ngl = data["n_gpu_layers"]
                # Without total layers from API, use heuristic: >=99 means full GPU
                if ngl >= 99:
                    return 1.0
                # Rough mapping: typical models have 32-80 layers
                return min(ngl / 40.0, 1.0)
        except Exception:
            pass
        return None

    def _find_proc(self) -> tuple[int, str, list[str]] | None:
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                name = (proc.info["name"] or "").lower()
                if name in {n.lower() for n in LLAMA_EXE_NAMES}:
                    return proc.info["pid"], proc.info["name"], proc.info["cmdline"] or []
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return None

    @staticmethod
    def _parse_layers(cmdline: list[str]) -> tuple[int, int]:
        """Extract -ngl / --n-gpu-layers from command line."""
        n_gpu = -1
        for i, arg in enumerate(cmdline):
            if arg in ("-ngl", "--n-gpu-layers", "--gpu-layers") and i + 1 < len(cmdline):
                try:
                    n_gpu = int(cmdline[i + 1])
                except ValueError:
                    pass
        # Total layers: not in CLI args, use 9999 sentinel if -ngl >= 99
        n_total = 9999 if n_gpu >= 99 else max(n_gpu, 40)
        return n_gpu, n_total

    @staticmethod
    def _gpu_fraction_from_layers(n_gpu: int, n_total: int) -> float:
        if n_gpu < 0:
            return 0.5  # unknown — assume mixed, don't over-throttle
        if n_gpu >= 99:
            return 1.0
        if n_total <= 0:
            return 0.5
        return min(n_gpu / n_total, 1.0)

    @staticmethod
    def _model_name_from_cmdline(cmdline: list[str]) -> str:
        for i, arg in enumerate(cmdline):
            if arg in ("-m", "--model") and i + 1 < len(cmdline):
                path = cmdline[i + 1]
                return path.split("\\")[-1].split("/")[-1]
        return "unknown"

    @staticmethod
    def _estimate_vram_from_proc(pid: int) -> int:
        """Rough VRAM estimate: GPU memory isn't directly in psutil, use RSS as proxy."""
        try:
            proc = psutil.Process(pid)
            return proc.memory_info().rss // 1024 // 1024
        except Exception:
            return 0


class LMStudioBackend(InferenceBackend):
    def __init__(self, host: str = "http://localhost:1234"):
        self.host = host.rstrip("/")

    def detect(self) -> InferenceInfo | None:
        try:
            resp = requests.get(f"{self.host}/v1/models", timeout=2)
            resp.raise_for_status()
            data = resp.json()
            models = data.get("data", [])
            if not models:
                return None
            model_id = models[0].get("id", "unknown")
            pid = self._find_pid()
            # LM Studio doesn't expose offload info via API — assume full GPU
            return InferenceInfo(
                backend="lm_studio",
                model_name=model_id,
                gpu_fraction=1.0,  # conservative assumption
                vram_mb=0,
                total_mb=0,
                process_name="LMStudio.exe",
                pid=pid,
            )
        except Exception:
            return None

    @staticmethod
    def _find_pid() -> int | None:
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                if proc.info["name"] and "lmstudio" in proc.info["name"].lower():
                    return proc.info["pid"]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return None
