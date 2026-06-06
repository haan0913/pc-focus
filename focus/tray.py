"""System tray icon for pc-focus."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw
import pystray

if TYPE_CHECKING:
    from .gui import GuiWindow

logger = logging.getLogger(__name__)

_COLORS = {
    "off":   "#555555",
    "llm":   "#00cc44",
    "focus": "#0088ff",
    "error": "#cc3300",
}
_TITLES = {
    "off":   "pc-focus: off",
    "llm":   "pc-focus: LLM Mode",
    "focus": "pc-focus: Focus Mode",
}


def _make_icon(color: str) -> Image.Image:
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([6, 6, 58, 58], fill=color, outline="#ffffff", width=3)
    return img


class TrayApp:
    def __init__(self, app, gui: GuiWindow | None = None):
        self._app = app
        self._gui = gui
        self._icon: pystray.Icon | None = None

    # ── menu ──────────────────────────────────────────────────────────────────

    def _build_menu(self) -> pystray.Menu:
        def llm_checked(item):
            return self._app.mode == "llm"

        def focus_checked(item):
            return self._app.mode == "focus"

        items = []
        if self._gui is not None:
            items.append(pystray.MenuItem("Open Dashboard", self._open_dashboard))
            items.append(pystray.Menu.SEPARATOR)

        items += [
            pystray.MenuItem("LLM Mode", self._toggle_llm, checked=llm_checked),
            pystray.MenuItem("Focus Mode", self._toggle_focus, checked=focus_checked),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Status", self._show_status),
            pystray.MenuItem("Quit", self._quit),
        ]
        return pystray.Menu(*items)

    # ── callbacks (run on pystray's thread) ───────────────────────────────────

    def _open_dashboard(self, icon, item) -> None:
        if self._gui:
            self._gui.show()  # internally uses root.after(0, ...) — thread-safe

    def _toggle_llm(self, icon, item) -> None:
        if self._app.mode == "llm":
            self._app.deactivate()
        else:
            self._app.activate_llm()
        self._refresh_icon()

    def _toggle_focus(self, icon, item) -> None:
        if self._app.mode == "focus":
            self._app.deactivate()
        else:
            self._app.activate_focus()
        self._refresh_icon()

    def _show_status(self, icon, item) -> None:
        logger.info(f"Status: {self._app.status()}")

    def _quit(self, icon, item) -> None:
        self._app.deactivate()
        if self._gui:
            self._gui.stop()   # dispatches root.destroy onto main thread
        icon.stop()

    # ── icon refresh ──────────────────────────────────────────────────────────

    def _refresh_icon(self) -> None:
        if not self._icon:
            return
        mode = self._app.mode
        self._icon.icon = _make_icon(_COLORS.get(mode, _COLORS["off"]))
        self._icon.title = _TITLES.get(mode, "pc-focus")

    # ── run ───────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Blocking run — pystray owns the main thread. Used with --no-gui."""
        self._icon = pystray.Icon(
            name="pc-focus",
            icon=_make_icon(_COLORS.get(self._app.mode, _COLORS["off"])),
            title=_TITLES.get(self._app.mode, "pc-focus"),
            menu=self._build_menu(),
        )
        self._icon.run()

    def run_detached(self) -> None:
        """Non-blocking run — pystray runs in its own thread.
        Frees the main thread for tkinter's mainloop."""
        self._icon = pystray.Icon(
            name="pc-focus",
            icon=_make_icon(_COLORS.get(self._app.mode, _COLORS["off"])),
            title=_TITLES.get(self._app.mode, "pc-focus"),
            menu=self._build_menu(),
        )
        self._icon.run_detached()
