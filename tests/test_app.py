"""Tests for App — mode state machine and transition logic."""
import pytest
from unittest.mock import MagicMock, patch, call

from focus.app import App


def _make_app() -> App:
    """Create an App with fully mocked modes (no real Windows calls)."""
    with patch("focus.app.load_config", return_value={}), \
         patch("focus.app.LLMMode") as MockLLM, \
         patch("focus.app.FocusMode") as MockFocus:
        app = App()
    # Replace with fresh mocks so callers can configure return values
    app._llm = MagicMock()
    app._focus = MagicMock()
    return app


# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------

class TestInitialState:
    def test_mode_starts_off(self):
        assert _make_app().mode == "off"

    def test_status_returns_off(self):
        app = _make_app()
        assert app.status() == {"mode": "off"}


# ---------------------------------------------------------------------------
# LLM mode activation
# ---------------------------------------------------------------------------

class TestLLMModeActivation:
    def test_activate_llm_sets_mode(self):
        app = _make_app()
        app._llm.activate.return_value = {"status": "activated"}
        app.activate_llm()
        assert app.mode == "llm"

    def test_activate_llm_returns_result(self):
        app = _make_app()
        app._llm.activate.return_value = {"status": "activated", "backend": "ollama"}
        result = app.activate_llm()
        assert result["status"] == "activated"

    def test_activate_llm_already_active_does_not_change_mode(self):
        app = _make_app()
        app._llm.activate.return_value = {"status": "already_active"}
        app.activate_llm()
        assert app.mode == "llm"

    def test_activate_llm_failure_does_not_set_mode(self):
        app = _make_app()
        app._llm.activate.return_value = {"status": "error"}
        app.activate_llm()
        assert app.mode == "off"


# ---------------------------------------------------------------------------
# Focus mode activation
# ---------------------------------------------------------------------------

class TestFocusModeActivation:
    def test_activate_focus_sets_mode(self):
        app = _make_app()
        app._focus.activate.return_value = {"status": "activated"}
        app.activate_focus()
        assert app.mode == "focus"

    def test_activate_focus_already_active(self):
        app = _make_app()
        app._focus.activate.return_value = {"status": "already_active"}
        app.activate_focus()
        assert app.mode == "focus"


# ---------------------------------------------------------------------------
# Mode transitions
# ---------------------------------------------------------------------------

class TestModeTransitions:
    def test_llm_to_focus_deactivates_llm_first(self):
        app = _make_app()
        app._llm.activate.return_value = {"status": "activated"}
        app._focus.activate.return_value = {"status": "activated"}
        app._llm.deactivate.return_value = {"status": "deactivated"}

        app.activate_llm()
        app.activate_focus()

        app._llm.deactivate.assert_called_once()
        assert app.mode == "focus"

    def test_focus_to_llm_deactivates_focus_first(self):
        app = _make_app()
        app._focus.activate.return_value = {"status": "activated"}
        app._llm.activate.return_value = {"status": "activated"}
        app._focus.deactivate.return_value = {"status": "deactivated"}

        app.activate_focus()
        app.activate_llm()

        app._focus.deactivate.assert_called_once()
        assert app.mode == "llm"

    def test_llm_to_off(self):
        app = _make_app()
        app._llm.activate.return_value = {"status": "activated"}
        app._llm.deactivate.return_value = {"status": "deactivated"}

        app.activate_llm()
        result = app.deactivate()

        assert app.mode == "off"
        app._llm.deactivate.assert_called_once()

    def test_focus_to_off(self):
        app = _make_app()
        app._focus.activate.return_value = {"status": "activated"}
        app._focus.deactivate.return_value = {"status": "deactivated"}

        app.activate_focus()
        result = app.deactivate()

        assert app.mode == "off"
        app._focus.deactivate.assert_called_once()

    def test_deactivate_when_off_is_noop(self):
        app = _make_app()
        result = app.deactivate()
        assert result == {"status": "already_off"}
        assert app.mode == "off"
        app._llm.deactivate.assert_not_called()
        app._focus.deactivate.assert_not_called()

    def test_activate_llm_twice_does_not_call_deactivate(self):
        app = _make_app()
        app._llm.activate.return_value = {"status": "activated"}
        app.activate_llm()
        app._llm.activate.return_value = {"status": "already_active"}
        app.activate_llm()
        app._llm.deactivate.assert_not_called()


# ---------------------------------------------------------------------------
# status() output
# ---------------------------------------------------------------------------

class TestStatus:
    def test_status_off(self):
        app = _make_app()
        assert app.status() == {"mode": "off"}

    def test_status_focus_includes_context(self):
        app = _make_app()
        app._focus.activate.return_value = {"status": "activated"}
        app._focus.current_context = "coding"
        app.activate_focus()

        status = app.status()
        assert status["mode"] == "focus"
        assert status["context"] == "coding"

    def test_status_llm_without_inference_info(self):
        app = _make_app()
        app._llm.activate.return_value = {"status": "activated"}
        app._llm.inference_info = None  # no backend detected
        app.activate_llm()

        status = app.status()
        assert status["mode"] == "llm"
        assert "backend" not in status

    def test_status_llm_with_inference_info(self):
        from focus.backends.base import InferenceInfo
        from focus.cpu_budget import calculate_budget

        app = _make_app()
        app._llm.activate.return_value = {"status": "activated"}
        app._llm.inference_info = InferenceInfo(
            backend="ollama", model_name="llama3:8b",
            gpu_fraction=1.0, vram_mb=4096, total_mb=4096,
            process_name="ollama.exe", pid=1234,
        )
        app._llm.budget = calculate_budget(1.0)
        app.activate_llm()

        status = app.status()
        assert status["mode"] == "llm"
        assert status["backend"] == "ollama"
        assert status["model"] == "llama3:8b"
        assert status["gpu_fraction"] == "100%"
        assert status["vram_mb"] == "4096"
        assert "cpu_budget" in status
        assert "background_cores" in status
