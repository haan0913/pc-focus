"""Tests for process manager — protected list, mocked Windows API calls."""
import pytest
from unittest.mock import patch, MagicMock, call

import win32process

from focus.process_mgr import (
    _is_protected,
    PROTECTED,
    ProcState,
    Snapshot,
    restore_snapshot,
)
from focus.cpu_budget import calculate_budget, cores_to_affinity_mask


# ---------------------------------------------------------------------------
# _is_protected
# ---------------------------------------------------------------------------

class TestIsProtected:
    def test_system(self):
        assert _is_protected("system") is True

    def test_registry(self):
        assert _is_protected("registry") is True

    def test_csrss(self):
        assert _is_protected("csrss.exe") is True

    def test_lsass(self):
        assert _is_protected("lsass.exe") is True

    def test_explorer(self):
        assert _is_protected("explorer.exe") is True

    def test_dwm(self):
        assert _is_protected("dwm.exe") is True

    def test_taskmgr(self):
        assert _is_protected("taskmgr.exe") is True

    def test_svchost(self):
        assert _is_protected("svchost.exe") is True

    def test_audiodg(self):
        assert _is_protected("audiodg.exe") is True

    # Case insensitivity
    def test_upper_csrss(self):
        assert _is_protected("CSRSS.EXE") is True

    def test_mixed_case_lsass(self):
        assert _is_protected("Lsass.Exe") is True

    # Non-protected
    def test_chrome_not_protected(self):
        assert _is_protected("chrome.exe") is False

    def test_discord_not_protected(self):
        assert _is_protected("discord.exe") is False

    def test_spotify_not_protected(self):
        assert _is_protected("spotify.exe") is False

    def test_ollama_not_protected(self):
        assert _is_protected("ollama.exe") is False

    def test_empty_name_not_protected(self):
        assert _is_protected("") is False

    def test_protected_set_is_lowercase(self):
        """All entries in PROTECTED must be lowercase so the comparison works."""
        for name in PROTECTED:
            assert name == name.lower(), f"PROTECTED entry '{name}' is not lowercase"


# ---------------------------------------------------------------------------
# ProcState / Snapshot data classes
# ---------------------------------------------------------------------------

class TestProcState:
    def test_default_flags(self):
        state = ProcState(pid=100, name="test.exe",
                          original_priority=win32process.NORMAL_PRIORITY_CLASS,
                          original_affinity=0xFFFFFFFF)
        assert state.suspended is False
        assert state.terminated is False

    def test_suspended_flag(self):
        state = ProcState(100, "test.exe", win32process.NORMAL_PRIORITY_CLASS, 0xFF,
                          suspended=True)
        assert state.suspended is True


class TestSnapshot:
    def test_empty_snapshot(self):
        snap = Snapshot()
        assert snap.modified == []
        assert snap.boosted == []

    def test_snapshot_independence(self):
        # Two snapshots should not share lists
        s1, s2 = Snapshot(), Snapshot()
        s1.modified.append(ProcState(1, "a.exe", 32, 0xFF))
        assert s2.modified == []


# ---------------------------------------------------------------------------
# restore_snapshot — verify it calls resume/priority/affinity APIs
# ---------------------------------------------------------------------------

class TestRestoreSnapshot:
    def _make_state(self, pid=100, name="test.exe", suspended=False) -> ProcState:
        return ProcState(
            pid=pid, name=name,
            original_priority=win32process.NORMAL_PRIORITY_CLASS,
            original_affinity=0xFFFFFFFF,
            suspended=suspended,
        )

    def test_restore_suspended_process_calls_resume(self):
        state = self._make_state(suspended=True)
        snap = Snapshot(modified=[state])

        with patch("focus.process_mgr.resume_process") as mock_resume, \
             patch("focus.process_mgr._open", return_value=None):
            restore_snapshot(snap)

        mock_resume.assert_called_once_with(state.pid, state.name)

    def test_restore_non_suspended_does_not_call_resume(self):
        state = self._make_state(suspended=False)
        snap = Snapshot(modified=[state])

        with patch("focus.process_mgr.resume_process") as mock_resume, \
             patch("focus.process_mgr._open", return_value=None):
            restore_snapshot(snap)

        mock_resume.assert_not_called()

    def test_restore_sets_priority_and_affinity_when_handle_available(self):
        state = self._make_state()
        snap = Snapshot(modified=[state])

        fake_handle = MagicMock()
        with patch("focus.process_mgr.resume_process"), \
             patch("focus.process_mgr._open", return_value=fake_handle), \
             patch("focus.process_mgr.win32process.SetPriorityClass") as mock_prio, \
             patch("focus.process_mgr.win32process.SetProcessAffinityMask") as mock_aff, \
             patch("focus.process_mgr.win32api.CloseHandle"):
            restore_snapshot(snap)

        mock_prio.assert_called_once_with(fake_handle, win32process.NORMAL_PRIORITY_CLASS)
        mock_aff.assert_called_once_with(fake_handle, 0xFFFFFFFF)

    def test_restore_boosted_procs(self):
        state = self._make_state(pid=200, name="ollama.exe")
        snap = Snapshot(boosted=[state])

        fake_handle = MagicMock()
        with patch("focus.process_mgr._open", return_value=fake_handle), \
             patch("focus.process_mgr.win32process.SetPriorityClass") as mock_prio, \
             patch("focus.process_mgr.win32process.SetProcessAffinityMask"), \
             patch("focus.process_mgr.win32api.CloseHandle"):
            restore_snapshot(snap)

        mock_prio.assert_called_once_with(fake_handle, win32process.NORMAL_PRIORITY_CLASS)

    def test_restore_empty_snapshot_is_noop(self):
        with patch("focus.process_mgr.resume_process") as mock_resume, \
             patch("focus.process_mgr._open") as mock_open:
            restore_snapshot(Snapshot())

        mock_resume.assert_not_called()
        mock_open.assert_not_called()

    def test_restore_handles_missing_process_gracefully(self):
        """Process may have died between snapshot and restore — should not raise."""
        state = self._make_state()
        snap = Snapshot(modified=[state])

        with patch("focus.process_mgr.resume_process", side_effect=Exception("dead")), \
             patch("focus.process_mgr._open", return_value=None):
            restore_snapshot(snap)  # must not raise
