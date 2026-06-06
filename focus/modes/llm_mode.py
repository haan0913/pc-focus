"""LLM Mode: strips system down for local inference, config-aware."""
import logging
from typing import Any

from ..backends import OllamaBackend, LlamaCppBackend, LMStudioBackend, InferenceInfo, InferenceBackend
from ..cpu_budget import calculate_budget, CpuBudget
from ..process_mgr import apply_llm_mode, restore_snapshot, Snapshot

logger = logging.getLogger(__name__)


def detect_inference(cfg: dict) -> InferenceInfo | None:
    """Try each backend in order, return first one running."""
    backends_cfg = cfg.get("llm_backends", {})

    checks: list[InferenceBackend] = []
    if backends_cfg.get("ollama", {}).get("enabled", True):
        checks.append(OllamaBackend(backends_cfg.get("ollama", {}).get("host", "http://localhost:11434")))
    if backends_cfg.get("llama_cpp", {}).get("enabled", True):
        checks.append(LlamaCppBackend(backends_cfg.get("llama_cpp", {}).get("host", "http://localhost:8080")))
    if backends_cfg.get("lm_studio", {}).get("enabled", True):
        checks.append(LMStudioBackend(backends_cfg.get("lm_studio", {}).get("host", "http://localhost:1234")))

    for backend in checks:
        info = backend.detect()
        if info:
            return info

    return None


class LLMMode:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._snapshot: Snapshot | None = None
        self._active = False
        self._inference_info: InferenceInfo | None = None
        self._budget: CpuBudget | None = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def inference_info(self) -> InferenceInfo | None:
        return self._inference_info

    @property
    def budget(self) -> CpuBudget | None:
        return self._budget

    def activate(self) -> dict[str, Any]:
        if self._active:
            return {"status": "already_active"}

        logger.info("=== Activating LLM Mode ===")

        # 1. Detect what's running
        info = detect_inference(self.cfg)
        if info:
            self._inference_info = info
            logger.info(f"Backend: {info.backend} | model: {info.model_name} | gpu: {info.gpu_fraction:.0%}")
        else:
            logger.warning("No inference backend detected — defaulting to full-GPU budget")
            from ..backends.base import InferenceInfo as II
            info = II("none", "unknown", 1.0, 0, 0, "unknown")
            self._inference_info = info

        # 2. Compute CPU budget
        total_cores = self.cfg.get("cpu", {}).get("total_cores", 32)
        budget = calculate_budget(info.gpu_fraction, total_cores)
        self._budget = budget
        logger.info(f"CPU budget: {budget.label} (background cores: {budget.background_cores})")

        # 3. Apply process changes
        llm_cfg = self.cfg.get("llm_mode", {})
        inference_pids = [info.pid] if info.pid else []

        self._snapshot = apply_llm_mode(
            kill_names=llm_cfg.get("kill", []),
            suspend_names=llm_cfg.get("suspend", []),
            throttle_names=llm_cfg.get("throttle", []),
            boost_names=llm_cfg.get("boost", []),
            budget=budget,
            inference_pids=inference_pids,
            total_cores=total_cores,
            user_pinned=self.cfg.get("user_pinned", []),
        )

        self._active = True
        logger.info(
            f"LLM Mode active — modified {len(self._snapshot.modified)} procs, "
            f"boosted {len(self._snapshot.boosted)}"
        )
        return {
            "status": "activated",
            "backend": info.backend,
            "model": info.model_name,
            "gpu_fraction": info.gpu_fraction,
            "budget_label": budget.label,
            "modified": len(self._snapshot.modified),
            "boosted": len(self._snapshot.boosted),
        }

    def deactivate(self) -> dict[str, Any]:
        if not self._active:
            return {"status": "not_active"}

        logger.info("=== Deactivating LLM Mode ===")
        if self._snapshot:
            restore_snapshot(self._snapshot)
            modified = len(self._snapshot.modified)
            boosted = len(self._snapshot.boosted)
        else:
            modified = boosted = 0

        self._active = False
        self._snapshot = None
        self._inference_info = None
        self._budget = None

        logger.info(f"LLM Mode deactivated — restored {modified} procs, {boosted} boosted")
        return {"status": "deactivated", "restored": modified + boosted}
