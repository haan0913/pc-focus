"""
pc-focus GUI dashboard.

A dark-themed tkinter window that shows:
  - Mode control buttons (LLM Mode / Focus Mode / Off)
  - GPU panel: util, VRAM, temp, power, clocks (via nvitop)
  - Inference panel (LLM mode): backend, model, tokens/sec, KV cache
  - System panel: CPU sparkline, RAM bar
  - Focus panel (Focus mode): current context

Threading rules:
  - GuiWindow.build() and mainloop() must be called from the MAIN thread.
  - show() / stop() are safe to call from any thread (dispatch via root.after).
  - _refresh() runs exclusively on the main thread via root.after scheduling.
"""
from __future__ import annotations

import logging
import queue
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .app import App
    from .metrics import MetricsSnapshot

# ── palette ───────────────────────────────────────────────────────────────────
BG        = "#1a1a2e"
SURFACE   = "#16213e"
SURFACE2  = "#0f3460"
ACC_LLM   = "#00cc44"
ACC_FOCUS = "#0088ff"
ACC_OFF   = "#888888"
ACC_WARN  = "#ffaa00"
ACC_CRIT  = "#ff4444"
TEXT      = "#e0e0e0"
TEXT_DIM  = "#888888"
SPARK_GPU = "#00cc44"
SPARK_CPU = "#4488ff"
BAR_BG    = "#2a2a4a"

_MODE_COLOR = {"off": ACC_OFF, "llm": ACC_LLM, "focus": ACC_FOCUS}
_MODE_LABEL = {"off": "Off", "llm": "LLM Mode", "focus": "Focus Mode"}


# ── helper widgets ────────────────────────────────────────────────────────────

class Sparkline(tk.Canvas):
    """Scrolling line graph drawn on a Canvas. Thread-safe via push()."""

    def __init__(self, parent, width: int = 90, height: int = 28,
                 color: str = SPARK_GPU, max_points: int = 60, **kwargs):
        super().__init__(parent, width=width, height=height,
                         bg=SURFACE, highlightthickness=0, **kwargs)
        self._color = color
        self._max = max_points
        self._data: list[float] = []

    def push(self, value: float) -> None:
        self._data.append(float(value))
        if len(self._data) > self._max:
            self._data.pop(0)
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        n = len(self._data)
        if n < 2:
            return
        w = self.winfo_width() or int(self["width"])
        h = self.winfo_height() or int(self["height"])
        mn, mx = 0.0, max(max(self._data), 1.0)
        rng = mx - mn
        pts: list[float] = []
        for i, v in enumerate(self._data):
            x = i / (n - 1) * w
            y = h - (v - mn) / rng * (h - 2) - 1
            pts += [x, y]
        self.create_line(pts, fill=self._color, width=1.5, smooth=True)
        # Faint area fill
        area = [0.0, float(h)] + pts + [float(w), float(h)]
        self.create_polygon(area, fill=self._color, stipple="gray25", outline="")


class BarMeter(tk.Canvas):
    """Horizontal filled bar [████░░░] with a value label to its right."""

    def __init__(self, parent, width: int = 130, height: int = 10,
                 color: str = ACC_LLM, **kwargs):
        super().__init__(parent, width=width, height=height,
                         bg=SURFACE, highlightthickness=0, **kwargs)
        self._color = color
        self._bar_id = self.create_rectangle(0, 0, 0, height, fill=color, outline="")
        self._bg_id  = self.create_rectangle(0, 0, width, height, fill=BAR_BG, outline="")
        self.tag_lower(self._bg_id)

    def set(self, pct: float) -> None:
        """pct in 0-100."""
        pct = max(0.0, min(100.0, pct))
        w = self.winfo_width() or int(self["width"])
        h = self.winfo_height() or int(self["height"])
        fill_w = int(w * pct / 100)
        color = (ACC_CRIT if pct > 90 else ACC_WARN if pct > 75 else self._color)
        self.coords(self._bar_id, 0, 0, fill_w, h)
        self.itemconfig(self._bar_id, fill=color)


# ── section header helper ─────────────────────────────────────────────────────

def _section(parent, title: str) -> ttk.Frame:
    """Returns a SURFACE-colored frame with a bold header label."""
    outer = tk.Frame(parent, bg=SURFACE2, padx=0, pady=0)
    tk.Label(outer, text=f"  {title}", bg=SURFACE2, fg=TEXT,
             font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x", pady=(3, 0))
    inner = tk.Frame(outer, bg=SURFACE, padx=10, pady=6)
    inner.pack(fill="x")
    return outer, inner  # type: ignore[return-value]


def _row(parent, key: str, value: str = "—") -> tk.Label:
    """Single key/value row; returns the value label for later updates."""
    f = tk.Frame(parent, bg=SURFACE)
    tk.Label(f, text=key, bg=SURFACE, fg=TEXT_DIM,
             font=("Segoe UI", 9), width=13, anchor="w").pack(side="left")
    val_lbl = tk.Label(f, text=value, bg=SURFACE, fg=TEXT,
                       font=("Segoe UI", 9), anchor="w")
    val_lbl.pack(side="left")
    f.pack(fill="x", pady=1)
    return val_lbl


def _row_with_widget(parent, key: str, widget) -> None:
    f = tk.Frame(parent, bg=SURFACE)
    tk.Label(f, text=key, bg=SURFACE, fg=TEXT_DIM,
             font=("Segoe UI", 9), width=13, anchor="w").pack(side="left")
    widget.pack(side="left")
    f.pack(fill="x", pady=2)


# ── main window ───────────────────────────────────────────────────────────────

class GuiWindow:
    """
    Main dashboard window. Call .build() then .mainloop() on the main thread.
    """

    def __init__(self, app: "App"):
        self._app = app
        self._root: tk.Tk | None = None
        self._after_id: str | None = None
        self._last_mode: str = ""
        self._metrics_queue: queue.Queue = queue.Queue(maxsize=5)
        self._last_snap: "MetricsSnapshot | None" = None

        # Cached label references (populated in build())
        self._dot: tk.Canvas | None = None
        self._dot_item: int = 0
        self._mode_title: tk.Label | None = None

        # Mode buttons
        self._btn_llm: tk.Button | None = None
        self._btn_focus: tk.Button | None = None
        self._btn_off: tk.Button | None = None

        # Power panel
        self._bar_tdp: BarMeter | None = None
        self._bar_cpu_est: BarMeter | None = None
        self._lbl_gpu_w: tk.Label | None = None
        self._lbl_gpu_tdp_pct: tk.Label | None = None
        self._lbl_cpu_est: tk.Label | None = None
        self._lbl_total_est: tk.Label | None = None
        self._lbl_savings: tk.Label | None = None
        self._savings_row: tk.Frame | None = None
        self._baseline_power_w: float | None = None

        # GPU labels
        self._lbl_gpu_name: tk.Label | None = None
        self._spark_gpu: Sparkline | None = None
        self._bar_vram: BarMeter | None = None
        self._lbl_vram: tk.Label | None = None
        self._lbl_temp: tk.Label | None = None
        self._lbl_clocks: tk.Label | None = None

        # Inference panel
        self._inf_frame: tk.Frame | None = None
        self._lbl_backend: tk.Label | None = None
        self._lbl_model: tk.Label | None = None
        self._lbl_gpu_off: tk.Label | None = None
        self._lbl_tps: tk.Label | None = None
        self._lbl_kv: tk.Label | None = None
        self._lbl_budget: tk.Label | None = None
        self._lbl_procs: tk.Label | None = None

        # System panel frame reference (for before= insertion)
        self._system_outer: tk.Frame | None = None

        # System labels
        self._spark_cpu: Sparkline | None = None
        self._bar_ram: BarMeter | None = None
        self._lbl_ram: tk.Label | None = None

        # Focus panel
        self._focus_frame: tk.Frame | None = None
        self._lbl_context: tk.Label | None = None

        # Process rules panel
        self._pinned_vars: dict[str, tk.BooleanVar] = {}
        self._pinned_canvas: tk.Canvas | None = None

    # ── public API ────────────────────────────────────────────────────────────

    def build(self) -> "GuiWindow":
        """Create all widgets. Must be called on the main thread."""
        self._root = tk.Tk()
        self._root.title("pc-focus")
        self._root.resizable(False, False)
        self._root.configure(bg=BG)
        self._root.protocol("WM_DELETE_WINDOW", self.hide)
        # Center on primary monitor using logical pixels
        self._root.update_idletasks()
        sw = self._root.winfo_screenwidth()
        sh = self._root.winfo_screenheight()
        x = max(0, (sw - 440) // 2)
        y = max(0, (sh - 640) // 2)
        self._root.geometry(f"440x720+{x}+{y}")
        self._root.lift()
        self._root.attributes("-topmost", True)
        self._root.after(2000, lambda: self._root.attributes("-topmost", False))

        self._apply_style()
        self._build_header()
        self._build_mode_buttons()
        self._build_power_panel()
        self._build_gpu_panel()
        self._build_inference_panel()
        self._build_system_panel()
        self._build_focus_panel()
        self._build_pinned_panel()

        # Start background metrics thread
        from .metrics import MetricsCollector
        self._collector = MetricsCollector(self._metrics_queue)
        self._collector.start()

        # Schedule first refresh after mainloop starts
        self._root.after(150, self._refresh)
        return self

    def mainloop(self) -> None:
        self._root.mainloop()

    def show(self) -> None:
        """Thread-safe: can be called from any thread."""
        if self._root:
            self._root.after(0, self._do_show)

    def hide(self) -> None:
        """Hide window (keep tray + mainloop alive)."""
        if self._root:
            self._root.withdraw()

    def stop(self) -> None:
        """Thread-safe: destroy root → mainloop() returns → process exits."""
        if self._collector:
            self._collector.stop()
        if self._root:
            self._root.after(0, self._root.destroy)

    # ── style ─────────────────────────────────────────────────────────────────

    def _apply_style(self) -> None:
        s = ttk.Style(self._root)
        s.theme_use("clam")
        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG, foreground=TEXT,
                    font=("Segoe UI", 9))

    # ── layout builders ───────────────────────────────────────────────────────

    def _build_header(self) -> None:
        hdr = tk.Frame(self._root, bg=BG, pady=8)
        hdr.pack(fill="x", padx=14)

        self._dot = tk.Canvas(hdr, width=14, height=14, bg=BG, highlightthickness=0)
        self._dot.pack(side="left", padx=(0, 8))
        self._dot_item = self._dot.create_oval(1, 1, 13, 13, fill=ACC_OFF, outline="")

        self._mode_title = tk.Label(hdr, text="pc-focus  —  off",
                                    bg=BG, fg=TEXT,
                                    font=("Segoe UI", 12, "bold"))
        self._mode_title.pack(side="left")

    def _build_mode_buttons(self) -> None:
        bf = tk.Frame(self._root, bg=BG, pady=4)
        bf.pack(fill="x", padx=14)

        btn_cfg = dict(
            font=("Segoe UI", 9), relief="flat", bd=0,
            padx=12, pady=5, cursor="hand2",
        )
        self._btn_llm = tk.Button(
            bf, text="LLM Mode", command=lambda: self._on_mode_btn("llm"),
            bg=SURFACE, fg=TEXT_DIM, **btn_cfg)
        self._btn_focus = tk.Button(
            bf, text="Focus Mode", command=lambda: self._on_mode_btn("focus"),
            bg=SURFACE, fg=TEXT_DIM, **btn_cfg)
        self._btn_off = tk.Button(
            bf, text="Off", command=lambda: self._on_mode_btn("off"),
            bg=SURFACE, fg=TEXT_DIM, **btn_cfg)

        for btn in (self._btn_llm, self._btn_focus, self._btn_off):
            btn.pack(side="left", padx=3)

        # Spacer
        tk.Frame(self._root, bg=BG, height=4).pack()

    def _build_power_panel(self) -> None:
        outer, inner = _section(self._root, "Power Draw")
        outer.pack(fill="x", padx=6, pady=(0, 4))

        # GPU power: bar + big watt number + TDP %
        f_gpu = tk.Frame(inner, bg=SURFACE)
        tk.Label(f_gpu, text="GPU", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=7, anchor="w").pack(side="left")
        self._bar_tdp = BarMeter(f_gpu, width=100, height=10, color=SPARK_GPU)
        self._bar_tdp.pack(side="left", padx=(4, 8))
        self._lbl_gpu_w = tk.Label(f_gpu, text="— W", bg=SURFACE, fg=TEXT,
                                   font=("Segoe UI", 14, "bold"))
        self._lbl_gpu_w.pack(side="left", padx=(0, 6))
        self._lbl_gpu_tdp_pct = tk.Label(f_gpu, text="", bg=SURFACE, fg=TEXT_DIM,
                                         font=("Segoe UI", 8))
        self._lbl_gpu_tdp_pct.pack(side="left")
        f_gpu.pack(fill="x", pady=(2, 4))

        # CPU power estimate row
        f_cpu = tk.Frame(inner, bg=SURFACE)
        tk.Label(f_cpu, text="CPU est.", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=7, anchor="w").pack(side="left")
        self._bar_cpu_est = BarMeter(f_cpu, width=100, height=10, color=SPARK_CPU)
        self._bar_cpu_est.pack(side="left", padx=(4, 8))
        self._lbl_cpu_est = tk.Label(f_cpu, text="—", bg=SURFACE, fg=TEXT_DIM,
                                     font=("Segoe UI", 9))
        self._lbl_cpu_est.pack(side="left")
        f_cpu.pack(fill="x", pady=2)

        # Total system estimate row
        f_total = tk.Frame(inner, bg=SURFACE)
        tk.Label(f_total, text="System", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=7, anchor="w").pack(side="left")
        self._lbl_total_est = tk.Label(f_total, text="—", bg=SURFACE, fg=TEXT,
                                       font=("Segoe UI", 9))
        self._lbl_total_est.pack(side="left", padx=(12, 0))
        f_total.pack(fill="x", pady=2)

        # Savings row — only visible when a mode is active
        self._savings_row = tk.Frame(inner, bg=SURFACE)
        tk.Label(self._savings_row, text="Savings", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=7, anchor="w").pack(side="left")
        self._lbl_savings = tk.Label(self._savings_row, text="", bg=SURFACE,
                                     fg=ACC_LLM, font=("Segoe UI", 9, "bold"))
        self._lbl_savings.pack(side="left", padx=(12, 0))
        # packed/forgotten dynamically in _update_power

    def _build_gpu_panel(self) -> None:
        outer, inner = _section(self._root, "GPU")
        outer.pack(fill="x", padx=6, pady=(0, 4))

        self._lbl_gpu_name = tk.Label(inner, text="Detecting…",
                                      bg=SURFACE, fg=TEXT_DIM,
                                      font=("Segoe UI", 8))
        self._lbl_gpu_name.pack(anchor="w", pady=(0, 4))

        # Util row: sparkline + bar + %
        f_util = tk.Frame(inner, bg=SURFACE)
        tk.Label(f_util, text="Util", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=6, anchor="w").pack(side="left")
        self._spark_gpu = Sparkline(f_util, width=90, height=24, color=SPARK_GPU)
        self._spark_gpu.pack(side="left", padx=(4, 8))
        self._lbl_util_pct = tk.Label(f_util, text="—", bg=SURFACE, fg=TEXT,
                                      font=("Segoe UI", 9), width=6, anchor="w")
        self._lbl_util_pct.pack(side="left")
        f_util.pack(fill="x", pady=2)

        # VRAM row: bar + label
        f_vram = tk.Frame(inner, bg=SURFACE)
        tk.Label(f_vram, text="VRAM", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=6, anchor="w").pack(side="left")
        self._bar_vram = BarMeter(f_vram, width=120, height=10, color=ACC_LLM)
        self._bar_vram.pack(side="left", padx=(4, 8))
        self._lbl_vram = tk.Label(f_vram, text="—", bg=SURFACE, fg=TEXT,
                                  font=("Segoe UI", 9), anchor="w")
        self._lbl_vram.pack(side="left")
        f_vram.pack(fill="x", pady=2)

        # Temp + Clocks row
        f_tc = tk.Frame(inner, bg=SURFACE)
        tk.Label(f_tc, text="Temp", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=6, anchor="w").pack(side="left")
        self._lbl_temp = tk.Label(f_tc, text="—", bg=SURFACE, fg=TEXT,
                                  font=("Segoe UI", 9), width=7, anchor="w")
        self._lbl_temp.pack(side="left")
        tk.Label(f_tc, text="Clocks", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9)).pack(side="left", padx=(8, 4))
        self._lbl_clocks = tk.Label(f_tc, text="—", bg=SURFACE, fg=TEXT,
                                    font=("Segoe UI", 9))
        self._lbl_clocks.pack(side="left")
        f_tc.pack(fill="x", pady=2)

    def _build_inference_panel(self) -> None:
        outer, inner = _section(self._root, "Inference")
        self._inf_frame = outer
        # Don't pack yet — shown only in LLM mode

        self._lbl_backend = _row(inner, "Backend")
        self._lbl_model   = _row(inner, "Model")
        self._lbl_gpu_off = _row(inner, "GPU offload")
        self._lbl_tps     = _row(inner, "Gen speed")
        self._lbl_kv      = _row(inner, "KV cache")
        self._lbl_budget  = _row(inner, "CPU budget")
        self._lbl_procs   = _row(inner, "Processes")

    def _build_system_panel(self) -> None:
        outer, inner = _section(self._root, "System")
        self._system_outer = outer
        outer.pack(fill="x", padx=6, pady=(0, 4))

        # CPU row: sparkline + %
        f_cpu = tk.Frame(inner, bg=SURFACE)
        tk.Label(f_cpu, text="CPU", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=6, anchor="w").pack(side="left")
        self._spark_cpu = Sparkline(f_cpu, width=90, height=24, color=SPARK_CPU)
        self._spark_cpu.pack(side="left", padx=(4, 8))
        self._lbl_cpu_pct = tk.Label(f_cpu, text="—", bg=SURFACE, fg=TEXT,
                                     font=("Segoe UI", 9), width=6, anchor="w")
        self._lbl_cpu_pct.pack(side="left")
        f_cpu.pack(fill="x", pady=2)

        # RAM row: bar + label
        f_ram = tk.Frame(inner, bg=SURFACE)
        tk.Label(f_ram, text="RAM", bg=SURFACE, fg=TEXT_DIM,
                 font=("Segoe UI", 9), width=6, anchor="w").pack(side="left")
        self._bar_ram = BarMeter(f_ram, width=120, height=10, color=SPARK_CPU)
        self._bar_ram.pack(side="left", padx=(4, 8))
        self._lbl_ram = tk.Label(f_ram, text="—", bg=SURFACE, fg=TEXT,
                                 font=("Segoe UI", 9))
        self._lbl_ram.pack(side="left")
        f_ram.pack(fill="x", pady=2)

    def _build_focus_panel(self) -> None:
        outer, inner = _section(self._root, "Focus")
        self._focus_frame = outer
        # Don't pack yet — shown only in Focus mode

        self._lbl_context = _row(inner, "Context")
        self._lbl_focus_procs = _row(inner, "Modified")

    # ── refresh loop ──────────────────────────────────────────────────────────

    def _refresh(self) -> None:
        # Drain the metrics queue (take the most recent snapshot)
        snap = None
        while not self._metrics_queue.empty():
            try:
                snap = self._metrics_queue.get_nowait()
            except queue.Empty:
                break
        if snap is not None:
            self._last_snap = snap

        status = self._app.status()
        self._update_header(status)
        self._update_buttons(status.get("mode", "off"))
        self._update_panel_visibility(status)
        if self._last_snap:
            self._update_power(self._last_snap, status.get("mode", "off"))
            self._update_gpu(self._last_snap)
            self._update_system(self._last_snap)
        if status.get("mode") == "llm":
            self._update_inference(status, self._last_snap)
        if status.get("mode") == "focus":
            self._update_focus(status)

        self._after_id = self._root.after(500, self._refresh)

    # ── update helpers ────────────────────────────────────────────────────────

    def _update_header(self, status: dict) -> None:
        mode = status.get("mode", "off")
        color = _MODE_COLOR.get(mode, ACC_OFF)
        self._dot.itemconfig(self._dot_item, fill=color)
        self._mode_title.config(text=f"pc-focus  —  {_MODE_LABEL.get(mode, mode)}")

    def _update_buttons(self, mode: str) -> None:
        configs = {
            "llm":   (self._btn_llm,   ACC_LLM,   SURFACE2),
            "focus": (self._btn_focus, ACC_FOCUS,  SURFACE2),
            "off":   (self._btn_off,   TEXT,       SURFACE2),
        }
        inactive_bg = SURFACE
        for m, (btn, acc, active_bg) in configs.items():
            if m == mode:
                btn.config(bg=active_bg, fg=acc,
                           font=("Segoe UI", 9, "bold"), relief="sunken")
            else:
                btn.config(bg=inactive_bg, fg=TEXT_DIM,
                           font=("Segoe UI", 9), relief="flat")

    def _update_panel_visibility(self, status: dict) -> None:
        mode = status.get("mode", "off")
        if mode == "llm":
            if not self._inf_frame.winfo_ismapped():
                self._inf_frame.pack(fill="x", padx=6, pady=(0, 4),
                                     before=self._system_outer)
            if self._focus_frame.winfo_ismapped():
                self._focus_frame.pack_forget()
        elif mode == "focus":
            if self._inf_frame.winfo_ismapped():
                self._inf_frame.pack_forget()
            if not self._focus_frame.winfo_ismapped():
                self._focus_frame.pack(fill="x", padx=6, pady=(0, 4))
        else:
            if self._inf_frame.winfo_ismapped():
                self._inf_frame.pack_forget()
            if self._focus_frame.winfo_ismapped():
                self._focus_frame.pack_forget()

    # Ryzen 9 5950X rough power model (W at given CPU load %)
    _CPU_TDP    = 105.0
    _CPU_FLOOR  = 10.0
    _BASE_SYS_W = 50.0   # mobo + RAM + NVMe + fans

    def _update_power(self, snap: "MetricsSnapshot", mode: str) -> None:
        cpu_est = max(
            self._CPU_FLOOR,
            snap.cpu_pct / 100.0 * (self._CPU_TDP - self._CPU_FLOOR) + self._CPU_FLOOR,
        )

        gpu_w = snap.power_w
        if gpu_w is not None:
            tdp = snap.power_limit_w or 350.0
            tdp_pct = min(100.0, gpu_w / tdp * 100.0)
            gpu_color = (
                ACC_CRIT if tdp_pct > 90 else ACC_WARN if tdp_pct > 75 else SPARK_GPU
            )
            self._lbl_gpu_w.config(text=f"{gpu_w:.0f} W", fg=gpu_color)
            self._bar_tdp.set(tdp_pct)
            self._lbl_gpu_tdp_pct.config(
                text=f"({tdp_pct:.0f}% of {tdp:.0f} W TDP)"
            )

            cpu_bar_pct = min(100.0, cpu_est / self._CPU_TDP * 100.0)
            self._bar_cpu_est.set(cpu_bar_pct)
            self._lbl_cpu_est.config(text=f"~{cpu_est:.0f} W")

            total = gpu_w + cpu_est + self._BASE_SYS_W
            self._lbl_total_est.config(
                text=f"~{total:.0f} W  (GPU + CPU est. + {self._BASE_SYS_W:.0f} W base)"
            )

            current_pw = gpu_w + cpu_est
            if mode != "off" and self._baseline_power_w is not None:
                savings = self._baseline_power_w - current_pw
                if not self._savings_row.winfo_ismapped():
                    self._savings_row.pack(fill="x", pady=(6, 0))
                if savings >= 0:
                    self._lbl_savings.config(
                        text=f"↓ {savings:.0f} W vs pre-activation  (was {self._baseline_power_w:.0f} W)",
                        fg=ACC_LLM,
                    )
                else:
                    self._lbl_savings.config(
                        text=f"↑ {-savings:.0f} W above pre-activation  (was {self._baseline_power_w:.0f} W)",
                        fg=ACC_WARN,
                    )
            elif mode == "off":
                if self._savings_row.winfo_ismapped():
                    self._savings_row.pack_forget()
        else:
            self._lbl_gpu_w.config(text="— W", fg=TEXT_DIM)
            self._lbl_gpu_tdp_pct.config(text="")
            self._lbl_cpu_est.config(text="—")
            self._lbl_total_est.config(text="—")

    def _update_gpu(self, snap: "MetricsSnapshot") -> None:
        if snap.gpu_name:
            self._lbl_gpu_name.config(text=snap.gpu_name)

        util = snap.gpu_util
        if util is not None:
            self._spark_gpu.push(util)
            color = ACC_CRIT if util > 95 else ACC_WARN if util > 80 else SPARK_GPU
            self._lbl_util_pct.config(text=f"{util}%", fg=color)
        else:
            self._lbl_util_pct.config(text="N/A", fg=TEXT_DIM)

        if snap.vram_used_mb is not None and snap.vram_total_mb:
            pct = snap.vram_used_mb / snap.vram_total_mb * 100
            self._bar_vram.set(pct)
            used_g = snap.vram_used_mb / 1024
            total_g = snap.vram_total_mb / 1024
            self._lbl_vram.config(text=f"{used_g:.1f} / {total_g:.0f} GB  ({pct:.0f}%)")
        else:
            self._lbl_vram.config(text="N/A")

        temp = snap.gpu_temp
        if temp is not None:
            color = ACC_CRIT if temp >= 85 else ACC_WARN if temp >= 75 else TEXT
            self._lbl_temp.config(text=f"{temp}°C", fg=color)
        else:
            self._lbl_temp.config(text="—", fg=TEXT_DIM)

        parts = []
        if snap.gpu_clock_mhz is not None:
            parts.append(f"GPU {snap.gpu_clock_mhz} MHz")
        if snap.mem_clock_mhz is not None:
            parts.append(f"Mem {snap.mem_clock_mhz} MHz")
        self._lbl_clocks.config(text="  |  ".join(parts) if parts else "—")

    def _update_system(self, snap: "MetricsSnapshot") -> None:
        self._spark_cpu.push(snap.cpu_pct)
        color = ACC_CRIT if snap.cpu_pct > 90 else ACC_WARN if snap.cpu_pct > 75 else TEXT
        self._lbl_cpu_pct.config(text=f"{snap.cpu_pct:.0f}%", fg=color)

        if snap.ram_total_gb > 0:
            pct = snap.ram_used_gb / snap.ram_total_gb * 100
            self._bar_ram.set(pct)
            self._lbl_ram.config(
                text=f"{snap.ram_used_gb:.1f} / {snap.ram_total_gb:.0f} GB")

    def _update_inference(self, status: dict, snap: "MetricsSnapshot | None") -> None:
        self._lbl_backend.config(text=status.get("backend", "—"))
        model = status.get("model", "—")
        # Truncate long model names
        self._lbl_model.config(
            text=model[:32] + "…" if len(model) > 32 else model)
        self._lbl_gpu_off.config(text=status.get("gpu_fraction", "—"))

        if snap and snap.tokens_per_sec is not None:
            self._lbl_tps.config(
                text=f"{snap.tokens_per_sec:.1f} tok/s", fg=ACC_LLM)
        else:
            self._lbl_tps.config(text="—  (llama.cpp only)", fg=TEXT_DIM)

        if snap and snap.kv_cache_pct is not None:
            kv = snap.kv_cache_pct
            color = ACC_CRIT if kv > 90 else ACC_WARN if kv > 70 else TEXT
            ctx = f"  {snap.context_tokens} tok" if snap.context_tokens else ""
            self._lbl_kv.config(text=f"{kv:.0f}%{ctx}", fg=color)
        else:
            self._lbl_kv.config(text="—", fg=TEXT_DIM)

        self._lbl_budget.config(text=status.get("cpu_budget", "—"))
        bg_cores = status.get("background_cores", "—")
        self._lbl_procs.config(text=f"bg cores: {bg_cores}")

    def _update_focus(self, status: dict) -> None:
        ctx = status.get("context", "unknown")
        self._lbl_context.config(text=ctx)

    # ── private helpers ───────────────────────────────────────────────────────

    def _do_show(self) -> None:
        self._root.deiconify()
        self._root.lift()
        self._root.focus_force()

    def _on_mode_btn(self, mode: str) -> None:
        # Capture pre-activation baseline before throttling kicks in
        if mode != "off" and self._last_snap and self._last_snap.power_w is not None:
            cpu_est = max(
                self._CPU_FLOOR,
                self._last_snap.cpu_pct / 100.0 * (self._CPU_TDP - self._CPU_FLOOR) + self._CPU_FLOOR,
            )
            self._baseline_power_w = self._last_snap.power_w + cpu_est
        else:
            self._baseline_power_w = None

        if mode == "llm":
            self._app.activate_llm()
        elif mode == "focus":
            self._app.activate_focus()
        else:
            self._app.deactivate()
        # Cancel pending refresh and run immediately
        if self._after_id:
            self._root.after_cancel(self._after_id)
        self._refresh()

    # ── process rules panel ───────────────────────────────────────────────────

    # Category tag → short label + hex color shown next to process name
    _PROC_CAT: dict[str, tuple[str, str]] = {
        "chrome.exe":              ("browser", "#4488ff"),
        "firefox.exe":             ("browser", "#4488ff"),
        "msedge.exe":              ("browser", "#4488ff"),
        "brave.exe":               ("browser", "#4488ff"),
        "opera.exe":               ("browser", "#4488ff"),
        "vivaldi.exe":             ("browser", "#4488ff"),
        "discord.exe":             ("comms",   "#aa55ff"),
        "slack.exe":               ("comms",   "#aa55ff"),
        "teams.exe":               ("comms",   "#aa55ff"),
        "microsoftteams.exe":      ("comms",   "#aa55ff"),
        "zoom.exe":                ("comms",   "#aa55ff"),
        "spotify.exe":             ("audio",   "#ff55aa"),
        "vlc.exe":                 ("audio",   "#ff55aa"),
        "mpv.exe":                 ("audio",   "#ff55aa"),
        "steam.exe":               ("gaming",  "#ff8800"),
        "epicgameslauncher.exe":   ("gaming",  "#ff8800"),
        "goggalaxy.exe":           ("gaming",  "#ff8800"),
        "onedrive.exe":            ("cloud",   "#44ccff"),
        "dropbox.exe":             ("cloud",   "#44ccff"),
        "googledrivesync.exe":     ("cloud",   "#44ccff"),
        "snagiteditor.exe":        ("tools",   "#88cc44"),
        "sharex.exe":              ("tools",   "#88cc44"),
    }

    def _build_pinned_panel(self) -> None:
        """Scrollable checklist of config-known processes the user can pin (protect)."""
        outer, inner = _section(self._root, "Process Rules  —  check to protect")
        outer.pack(fill="x", padx=6, pady=(0, 4))

        # Canvas + vertical scrollbar
        list_frame = tk.Frame(inner, bg=SURFACE)
        list_frame.pack(fill="both", expand=True)

        self._pinned_canvas = tk.Canvas(
            list_frame, bg=SURFACE, highlightthickness=0, height=148)
        sb = tk.Scrollbar(list_frame, orient="vertical",
                          command=self._pinned_canvas.yview)
        self._pinned_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._pinned_canvas.pack(side="left", fill="both", expand=True)

        rows = tk.Frame(self._pinned_canvas, bg=SURFACE)
        win_id = self._pinned_canvas.create_window((0, 0), window=rows, anchor="nw")

        def _resize_inner(e):
            self._pinned_canvas.itemconfig(win_id, width=e.width)
        self._pinned_canvas.bind("<Configure>", _resize_inner)

        def _update_scrollregion(e):
            self._pinned_canvas.configure(scrollregion=self._pinned_canvas.bbox("all"))
        rows.bind("<Configure>", _update_scrollregion)

        # Mouse-wheel scroll
        def _on_wheel(e):
            self._pinned_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
        self._pinned_canvas.bind("<MouseWheel>", _on_wheel)

        # Populate rows
        user_pinned_lower = {p.lower() for p in self._app.cfg.get("user_pinned", [])}
        procs = self._collect_config_processes()

        for proc_name, (cat_label, cat_color) in procs:
            var = tk.BooleanVar(value=proc_name.lower() in user_pinned_lower)
            self._pinned_vars[proc_name] = var

            row = tk.Frame(rows, bg=SURFACE)
            tk.Checkbutton(
                row, variable=var, bg=SURFACE, fg=TEXT,
                activebackground=SURFACE2, selectcolor=SURFACE2,
                relief="flat", bd=0,
                command=lambda pn=proc_name, v=var: self._on_pin_change(pn, v),
            ).pack(side="left")
            tk.Label(row, text=proc_name, bg=SURFACE, fg=TEXT,
                     font=("Segoe UI", 8), width=22, anchor="w").pack(side="left")
            tk.Label(row, text=cat_label, bg=SURFACE, fg=cat_color,
                     font=("Segoe UI", 7), anchor="w").pack(side="left", padx=(4, 0))
            row.pack(fill="x", pady=0)

    def _collect_config_processes(self) -> list[tuple[str, tuple[str, str]]]:
        """
        Return deduplicated (proc_name, (category, color)) pairs from all
        kill / suspend / throttle lists in the config.
        Sorted by category then name.
        """
        cfg = self._app.cfg
        seen: set[str] = set()
        result: list[tuple[str, tuple[str, str]]] = []
        _default = ("app", TEXT_DIM)

        def add(name: str) -> None:
            key = name.lower()
            if key not in seen:
                seen.add(key)
                cat_info = self._PROC_CAT.get(key, _default)
                result.append((name, cat_info))

        llm = cfg.get("llm_mode", {})
        for section in ("kill", "suspend", "throttle"):
            for p in llm.get(section, []):
                add(p)

        for ctx_cfg in cfg.get("focus_mode", {}).get("contexts", {}).values():
            for section in ("throttle", "suspend"):
                for p in ctx_cfg.get(section, []):
                    add(p)

        result.sort(key=lambda x: (x[1][0], x[0].lower()))
        return result

    def _on_pin_change(self, proc_name: str, var: tk.BooleanVar) -> None:
        """Persist checkbox state to config and save."""
        pinned = sorted(pn for pn, v in self._pinned_vars.items() if v.get())
        self._app.cfg["user_pinned"] = pinned
        self._app.save_config()
