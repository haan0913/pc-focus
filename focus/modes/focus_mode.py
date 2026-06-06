"""Smart Focus Mode: watches active window, applies per-context process rules."""
import logging
from typing import Any

from ..process_mgr import apply_focus_mode, restore_snapshot, Snapshot
from ..window_watcher import WindowWatcher, ForegroundInfo

logger = logging.getLogger(__name__)


class FocusMode:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._active = False
        self._snapshot: Snapshot | None = None
        self._current_context = "unknown"
        self._watcher = WindowWatcher(
            poll_interval=cfg.get("focus_mode", {}).get("poll_interval", 2.0),
            idle_timeout=cfg.get("focus_mode", {}).get("idle_timeout", 30.0),
        )
        self._watcher.on_context_change = self._on_context_change

    @property
    def active(self) -> bool:
        return self._active

    @property
    def current_context(self) -> str:
        return self._current_context

    def activate(self) -> dict[str, Any]:
        if self._active:
            return {"status": "already_active"}

        logger.info("=== Activating Smart Focus Mode ===")
        self._active = True
        self._watcher.start()
        logger.info("Window watcher started")
        return {"status": "activated"}

    def deactivate(self) -> dict[str, Any]:
        if not self._active:
            return {"status": "not_active"}

        logger.info("=== Deactivating Smart Focus Mode ===")
        self._watcher.stop()

        if self._snapshot:
            restore_snapshot(self._snapshot)
            restored = len(self._snapshot.modified)
        else:
            restored = 0

        self._active = False
        self._snapshot = None
        self._current_context = "unknown"
        logger.info(f"Focus Mode deactivated — restored {restored} procs")
        return {"status": "deactivated", "restored": restored}

    def _on_context_change(self, old_ctx: str, new_ctx: str, info: ForegroundInfo):
        """Called by WindowWatcher when foreground app context changes."""
        logger.info(f"Context switch: {old_ctx} → {new_ctx}")

        # Restore previous context's changes before applying new ones
        if self._snapshot:
            restore_snapshot(self._snapshot)
            self._snapshot = None

        self._current_context = new_ctx

        if new_ctx == "unknown":
            return  # Don't apply rules for unrecognized context

        contexts_cfg = self.cfg.get("focus_mode", {}).get("contexts", {})
        ctx_cfg = contexts_cfg.get(new_ctx, {})
        if not ctx_cfg:
            logger.debug(f"No rules for context: {new_ctx}")
            return

        self._snapshot = apply_focus_mode(
            throttle_names=ctx_cfg.get("throttle", []),
            suspend_names=ctx_cfg.get("suspend", []),
            keep_names=ctx_cfg.get("keep", []),
            context=new_ctx,
            user_pinned=self.cfg.get("user_pinned", []),
        )
        logger.info(
            f"Focus/{new_ctx}: modified {len(self._snapshot.modified)} procs"
        )
