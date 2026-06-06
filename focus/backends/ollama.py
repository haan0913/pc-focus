import requests
import psutil
import logging
from .base import InferenceBackend, InferenceInfo

logger = logging.getLogger(__name__)


class OllamaBackend(InferenceBackend):
    def __init__(self, host: str = "http://localhost:11434"):
        self.host = host.rstrip("/")

    def detect(self) -> InferenceInfo | None:
        try:
            resp = requests.get(f"{self.host}/api/ps", timeout=2)
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            return None

        models = data.get("models", [])
        if not models:
            # Ollama is running but no model loaded — still report it
            # so we can boost its process priority
            pid = self._find_pid("ollama.exe")
            return InferenceInfo(
                backend="ollama",
                model_name="(none loaded)",
                gpu_fraction=0.0,
                vram_mb=0,
                total_mb=0,
                process_name="ollama.exe",
                pid=pid,
            )

        model = models[0]
        size_total = model.get("size", 0)
        size_vram = model.get("size_vram", 0)

        if size_total > 0:
            gpu_fraction = min(size_vram / size_total, 1.0)
        else:
            # Can't determine — assume full GPU if VRAM is reported
            gpu_fraction = 1.0 if size_vram > 0 else 0.0

        pid = self._find_pid("ollama.exe")
        logger.info(
            f"Ollama: model={model.get('name')}, "
            f"gpu_fraction={gpu_fraction:.0%}, vram={size_vram // 1024 // 1024}MB"
        )
        return InferenceInfo(
            backend="ollama",
            model_name=model.get("name", "unknown"),
            gpu_fraction=gpu_fraction,
            vram_mb=size_vram // 1024 // 1024,
            total_mb=size_total // 1024 // 1024,
            process_name="ollama.exe",
            pid=pid,
        )

    @staticmethod
    def _find_pid(exe_name: str) -> int | None:
        for proc in psutil.process_iter(["pid", "name"]):
            if proc.info["name"] and proc.info["name"].lower() == exe_name.lower():
                return proc.info["pid"]
        return None
