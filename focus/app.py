"""Central app state. Owns the mode objects and coordinates transitions."""
import logging
from pathlib import Path
from typing import Any

import yaml

from .modes import LLMMode, FocusMode

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).parent.parent / "config.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


class App:
    def __init__(self, config_path: Path = DEFAULT_CONFIG):
        self._config_path = config_path
        self.cfg = load_config(config_path)
        self._mode: str = "off"  # "off" | "llm" | "focus"
        self._llm = LLMMode(self.cfg)
        self._focus = FocusMode(self.cfg)

    def save_config(self) -> None:
        """Persist the in-memory cfg dict back to config.yaml."""
        try:
            with open(self._config_path, "w", encoding="utf-8") as f:
                yaml.dump(self.cfg, f, default_flow_style=False,
                          sort_keys=False, allow_unicode=True)
        except Exception as e:
            logger.warning(f"save_config failed: {e}")

    @property
    def mode(self) -> str:
        return self._mode

    def activate_llm(self) -> dict[str, Any]:
        if self._mode == "focus":
            self._focus.deactivate()
        result = self._llm.activate()
        if result.get("status") in ("activated", "already_active"):
            self._mode = "llm"
        return result

    def activate_focus(self) -> dict[str, Any]:
        if self._mode == "llm":
            self._llm.deactivate()
        result = self._focus.activate()
        if result.get("status") in ("activated", "already_active"):
            self._mode = "focus"
        return result

    def deactivate(self) -> dict[str, Any]:
        if self._mode == "llm":
            result = self._llm.deactivate()
        elif self._mode == "focus":
            result = self._focus.deactivate()
        else:
            result = {"status": "already_off"}
        self._mode = "off"
        return result

    def status(self) -> dict[str, Any]:
        base = {"mode": self._mode}
        if self._mode == "llm" and self._llm.inference_info:
            info = self._llm.inference_info
            budget = self._llm.budget
            base.update({
                "backend": info.backend,
                "model": info.model_name,
                "gpu_fraction": f"{info.gpu_fraction:.0%}",
                "vram_mb": str(info.vram_mb),
                "cpu_budget": budget.label if budget else "unknown",
                "background_cores": str(budget.background_cores) if budget else "?",
            })
        elif self._mode == "focus":
            base["context"] = self._focus.current_context
        return base
