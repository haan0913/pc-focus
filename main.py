import ctypes
import logging

# Must be called before tkinter initializes so Windows reports logical DPI coords
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import click

from focus.app import App
from focus.tray import TrayApp


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


@click.command()
@click.option("--mode", type=click.Choice(["off", "llm", "focus"]), default="off",
              show_default=True, help="Mode to activate on startup.")
@click.option("--log-level", default="INFO", show_default=True,
              help="Logging verbosity (DEBUG, INFO, WARNING, ERROR).")
@click.option("--no-gui", is_flag=True, default=False,
              help="Tray icon only — no dashboard window.")
def main(mode: str, log_level: str, no_gui: bool) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if not is_admin():
        logging.warning("Not running as admin — process throttling may fail silently")

    app = App()

    if mode == "llm":
        app.activate_llm()
    elif mode == "focus":
        app.activate_focus()

    if no_gui:
        # Original blocking path: pystray owns the main thread.
        TrayApp(app).run()
        return

    # GUI path: pystray runs detached, tkinter mainloop owns the main thread.
    from focus.gui import GuiWindow
    gui = GuiWindow(app).build()
    tray = TrayApp(app, gui=gui)
    tray.run_detached()
    gui.mainloop()          # blocks until root.destroy() is called (Quit from tray)


if __name__ == "__main__":
    main()
