from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class InferenceInfo:
    backend: str           # "ollama", "llama_cpp", "lm_studio"
    model_name: str
    gpu_fraction: float    # 0.0 = all CPU, 1.0 = all GPU
    vram_mb: int
    total_mb: int
    process_name: str      # e.g. "ollama.exe"
    pid: int | None = None


class InferenceBackend(ABC):
    @abstractmethod
    def detect(self) -> InferenceInfo | None:
        """Return InferenceInfo if this backend is running, else None."""
        ...
