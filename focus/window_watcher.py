"""
Active window watcher for Smart Focus Mode.

Uses SetWinEventHook(EVENT_SYSTEM_FOREGROUND) for zero-latency detection
of foreground-window changes, with a 300 ms debounce before classifying
the new context.  Falls back to 2 s polling if the hook fails.
"""
import ctypes
import ctypes.wintypes
import logging
import threading
import time
from typing import Callable

import psutil
import win32gui
import win32process

logger = logging.getLogger(__name__)

_user32 = ctypes.windll.user32

WINEVENT_OUTOFCONTEXT   = 0x0000
EVENT_SYSTEM_FOREGROUND = 0x0003
WM_QUIT  = 0x0012
PM_REMOVE = 0x0001

_WinEventProc = ctypes.WINFUNCTYPE(
    None,
    ctypes.wintypes.HANDLE,  # hWinEventHook
    ctypes.wintypes.DWORD,   # event
    ctypes.wintypes.HWND,    # hwnd
    ctypes.wintypes.LONG,    # idObject
    ctypes.wintypes.LONG,    # idChild
    ctypes.wintypes.DWORD,   # dwEventThread
    ctypes.wintypes.DWORD,   # dwmsEventTime
)

# ── context classification ────────────────────────────────────────────────────

CONTEXT_RULES: dict[str, dict] = {
    "coding": {
        "processes": {
            "code.exe", "cursor.exe", "pycharm64.exe", "idea64.exe", "devenv.exe",
            "vim.exe", "nvim.exe", "sublime_text.exe", "notepad++.exe", "helix.exe",
            "zed.exe", "fleet.exe",
        },
        "keywords": {
            "visual studio code", "pycharm", "intellij idea", "vs code", "cursor",
            "sublime text", "notepad++", "visual studio", "neovim", "vim",
        },
    },
    "browsing": {
        "processes": {
            "chrome.exe", "firefox.exe", "msedge.exe", "brave.exe", "opera.exe",
            "vivaldi.exe", "arc.exe",
        },
        "keywords": set(),
    },
    "media": {
        "processes": {
            "vlc.exe", "mpv.exe", "mpc-hc64.exe", "potplayer64.exe", "mpc-be64.exe",
            "wmplayer.exe",
        },
        "keywords": {
            "vlc", "mpv", "mpc-hc", "potplayer", "netflix", "youtube",
            "prime video", "disney+", "hbo max",
        },
    },
    "gaming": {
        "processes": {
            "steam.exe", "gameoverlayui.exe",
        },
        "keywords": set(),
    },
}


class ForegroundInfo:
    __slots__ = ("pid", "exe_name", "window_title", "context")

    def __init__(self, pid: int, exe_name: str, window_title: str, context: str):
        self.pid         = pid
        self.exe_name    = exe_name
        self.window_title = window_title
        self.context     = context

    def __repr__(self):
        return f"ForegroundInfo(exe={self.exe_name}, ctx={self.context}, title={self.window_title!r})"


def classify_context(exe_name: str, window_title: str) -> str:
    lname  = exe_name.lower()
    ltitle = window_title.lower()
    for ctx, rules in CONTEXT_RULES.items():
        if lname in rules["processes"]:
            return ctx
        for kw in rules["keywords"]:
            if kw in ltitle:
                return ctx
    return "unknown"


def get_foreground() -> ForegroundInfo | None:
    try:
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return None
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        title = win32gui.GetWindowText(hwnd)
        try:
            exe_name = psutil.Process(pid).name()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            exe_name = "unknown.exe"
        return ForegroundInfo(pid, exe_name, title, classify_context(exe_name, title))
    except Exception as e:
        logger.debug(f"get_foreground error: {e}")
        return None


# ── watcher ───────────────────────────────────────────────────────────────────

class WindowWatcher:
    """
    Monitors foreground-window changes via SetWinEventHook.

    Fires on_context_change(old_ctx, new_ctx, ForegroundInfo) after a
    300 ms debounce — rapid alt-tab sequences collapse into one event.
    Automatically falls back to 2 s polling if the hook can't be installed.
    """

    DEBOUNCE_SECS = 0.30

    def __init__(self, poll_interval: float = 2.0, idle_timeout: float = 30.0):
        # poll_interval / idle_timeout kept for API compatibility
        self._poll_interval  = poll_interval
        self.idle_timeout    = idle_timeout
        self._running        = False
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._current_context: str = "unknown"
        self._debounce_timer: threading.Timer | None = None
        self._debounce_lock  = threading.Lock()
        self._hook_proc_ref  = None   # keep ctypes callback alive
        self.on_context_change: Callable[[str, str, ForegroundInfo], None] | None = None

    @property
    def current_context(self) -> str:
        return self._current_context

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._message_loop, daemon=True, name="window-watcher")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread_id:
            _user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        if self._thread:
            self._thread.join(timeout=3)
        with self._debounce_lock:
            if self._debounce_timer:
                self._debounce_timer.cancel()
                self._debounce_timer = None

    # ── internal ──────────────────────────────────────────────────────────────

    def _on_win_event(self, hook, event, hwnd, idObj, idChild, dwThread, dwTime):
        """Hook callback — schedule debounced context check."""
        with self._debounce_lock:
            if self._debounce_timer:
                self._debounce_timer.cancel()
            t = threading.Timer(self.DEBOUNCE_SECS, self._check_context)
            t.daemon = True
            t.start()
            self._debounce_timer = t

    def _check_context(self) -> None:
        """Runs after debounce. Classifies foreground app and fires callback."""
        info = get_foreground()
        if not info:
            return
        new_ctx = info.context
        if new_ctx != self._current_context:
            old_ctx = self._current_context
            self._current_context = new_ctx
            logger.info(f"Context changed: {old_ctx} → {new_ctx} ({info.exe_name})")
            if self.on_context_change:
                try:
                    self.on_context_change(old_ctx, new_ctx, info)
                except Exception as e:
                    logger.error(f"on_context_change error: {e}")

    def _message_loop(self) -> None:
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()

        proc = _WinEventProc(self._on_win_event)
        self._hook_proc_ref = proc  # prevent GC

        hook = _user32.SetWinEventHook(
            EVENT_SYSTEM_FOREGROUND,
            EVENT_SYSTEM_FOREGROUND,
            None,
            proc,
            0, 0,
            WINEVENT_OUTOFCONTEXT,
        )

        if not hook:
            logger.warning("SetWinEventHook failed — falling back to polling")
            self._polling_fallback()
            return

        logger.info("SetWinEventHook active (EVENT_SYSTEM_FOREGROUND, 300 ms debounce)")

        msg = ctypes.wintypes.MSG()
        while self._running:
            ret = _user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE)
            if ret:
                if msg.message == WM_QUIT:
                    break
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
            else:
                time.sleep(0.01)

        _user32.UnhookWinEvent(hook)

    def _polling_fallback(self) -> None:
        """Simple 2 s poll — used only when SetWinEventHook fails."""
        while self._running:
            self._check_context()
            time.sleep(self._poll_interval)
