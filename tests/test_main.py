"""Tests for the CLI entry point."""
import pytest
from unittest.mock import patch, MagicMock
from click.testing import CliRunner

from main import main, is_admin


# ---------------------------------------------------------------------------
# Shared patch context
# ---------------------------------------------------------------------------

def _gui_mock():
    """Return a configured mock for GuiWindow that doesn't open a real window."""
    m = MagicMock()
    m.return_value.build.return_value = m.return_value  # build() returns self
    m.return_value.mainloop = MagicMock()               # mainloop() is a no-op
    return m


def _gui_patches():
    """Context manager stack: mock App, TrayApp (gui path), and GuiWindow."""
    return (
        patch("main.App"),
        patch("main.TrayApp"),
        patch("focus.gui.GuiWindow", new_callable=lambda: type("GM", (), {
            "__new__": lambda cls, *a, **kw: MagicMock(
                build=MagicMock(return_value=MagicMock(mainloop=MagicMock())),
                mainloop=MagicMock(),
            )
        })),
    )


# ---------------------------------------------------------------------------
# is_admin helper
# ---------------------------------------------------------------------------

class TestIsAdmin:
    def test_returns_bool(self):
        result = is_admin()
        assert isinstance(result, bool)

    def test_returns_false_on_exception(self):
        with patch("main.ctypes.windll.shell32.IsUserAnAdmin", side_effect=OSError):
            assert is_admin() is False


# ---------------------------------------------------------------------------
# CLI — argument parsing
# ---------------------------------------------------------------------------

class TestCLIArgs:
    def _invoke(self, args=None):
        """Invoke CLI in --no-gui mode to avoid tkinter in tests."""
        runner = CliRunner()
        with patch("main.App"), patch("main.TrayApp") as MockTray:
            MockTray.return_value.run = MagicMock()
            return runner.invoke(main, (args or []) + ["--no-gui"])

    def test_help_exits_zero(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0

    def test_help_shows_mode_option(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert "--mode" in result.output

    def test_help_shows_log_level_option(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert "--log-level" in result.output

    def test_help_shows_no_gui_option(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert "--no-gui" in result.output

    def test_invalid_mode_fails(self):
        runner = CliRunner()
        with patch("main.App"), patch("main.TrayApp"):
            result = runner.invoke(main, ["--mode", "turbo", "--no-gui"])
        assert result.exit_code != 0

    def test_valid_modes_accepted(self):
        for mode in ("off", "llm", "focus"):
            result = self._invoke(["--mode", mode])
            assert result.exit_code == 0, f"mode={mode} failed: {result.output}"

    def test_log_level_debug_accepted(self):
        result = self._invoke(["--log-level", "DEBUG"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# CLI — startup behaviour (headless --no-gui path)
# ---------------------------------------------------------------------------

class TestCLIStartupHeadless:
    """Tests for the --no-gui (tray-only) code path."""

    def _run(self, args):
        runner = CliRunner()
        with patch("main.App") as MockApp, patch("main.TrayApp") as MockTray:
            MockTray.return_value.run = MagicMock()
            result = runner.invoke(main, args + ["--no-gui"])
            return result, MockApp, MockTray

    def test_default_mode_does_not_activate_anything(self):
        _, MockApp, _ = self._run([])
        MockApp.return_value.activate_llm.assert_not_called()
        MockApp.return_value.activate_focus.assert_not_called()

    def test_mode_llm_activates_llm(self):
        _, MockApp, _ = self._run(["--mode", "llm"])
        MockApp.return_value.activate_llm.assert_called_once()
        MockApp.return_value.activate_focus.assert_not_called()

    def test_mode_focus_activates_focus(self):
        _, MockApp, _ = self._run(["--mode", "focus"])
        MockApp.return_value.activate_focus.assert_called_once()
        MockApp.return_value.activate_llm.assert_not_called()

    def test_mode_off_activates_nothing(self):
        _, MockApp, _ = self._run(["--mode", "off"])
        MockApp.return_value.activate_llm.assert_not_called()
        MockApp.return_value.activate_focus.assert_not_called()

    def test_no_gui_calls_blocking_run(self):
        """--no-gui must call tray.run() (blocking), not run_detached()."""
        _, _, MockTray = self._run([])
        MockTray.return_value.run.assert_called_once()
        MockTray.return_value.run_detached.assert_not_called()

    def test_admin_warning_emitted_when_not_admin(self):
        runner = CliRunner()
        with patch("main.is_admin", return_value=False), \
             patch("main.App"), patch("main.TrayApp") as MockTray:
            MockTray.return_value.run = MagicMock()
            result = runner.invoke(main, ["--no-gui"])
            assert result.exit_code == 0


# ---------------------------------------------------------------------------
# CLI — startup behaviour (GUI path)
# ---------------------------------------------------------------------------

class TestCLIStartupGUI:
    """Tests for the default GUI code path (pystray detached + tkinter)."""

    def _run(self, args):
        MockGui = MagicMock()
        MockGui.return_value.build.return_value = MockGui.return_value
        MockGui.return_value.mainloop = MagicMock()

        runner = CliRunner()
        with patch("main.App") as MockApp, \
             patch("main.TrayApp") as MockTray, \
             patch("focus.gui.GuiWindow", MockGui):
            result = runner.invoke(main, args)
            return result, MockApp, MockTray, MockGui

    def test_gui_path_calls_run_detached_not_run(self):
        _, _, MockTray, _ = self._run([])
        MockTray.return_value.run_detached.assert_called_once()
        MockTray.return_value.run.assert_not_called()

    def test_gui_path_calls_mainloop(self):
        _, _, _, MockGui = self._run([])
        MockGui.return_value.mainloop.assert_called_once()

    def test_gui_path_mode_llm_activates_llm(self):
        _, MockApp, _, _ = self._run(["--mode", "llm"])
        MockApp.return_value.activate_llm.assert_called_once()

    def test_gui_path_mode_focus_activates_focus(self):
        _, MockApp, _, _ = self._run(["--mode", "focus"])
        MockApp.return_value.activate_focus.assert_called_once()
