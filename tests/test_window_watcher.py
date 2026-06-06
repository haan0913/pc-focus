"""Tests for window context classification logic."""
import pytest

from focus.window_watcher import classify_context, ForegroundInfo, CONTEXT_RULES


class TestClassifyContext:
    # --- coding ---
    def test_code_exe(self):
        assert classify_context("code.exe", "") == "coding"

    def test_cursor_exe(self):
        assert classify_context("cursor.exe", "") == "coding"

    def test_pycharm(self):
        assert classify_context("pycharm64.exe", "") == "coding"

    def test_intellij(self):
        assert classify_context("idea64.exe", "") == "coding"

    def test_sublime(self):
        assert classify_context("sublime_text.exe", "") == "coding"

    def test_notepadpp(self):
        assert classify_context("notepad++.exe", "") == "coding"

    def test_vim(self):
        assert classify_context("vim.exe", "") == "coding"

    def test_nvim(self):
        assert classify_context("nvim.exe", "") == "coding"

    def test_devenv(self):
        assert classify_context("devenv.exe", "") == "coding"

    def test_coding_by_title_vscode(self):
        assert classify_context("explorer.exe", "Visual Studio Code") == "coding"

    def test_coding_by_title_pycharm(self):
        assert classify_context("explorer.exe", "PyCharm") == "coding"

    # --- browsing ---
    def test_chrome(self):
        assert classify_context("chrome.exe", "") == "browsing"

    def test_firefox(self):
        assert classify_context("firefox.exe", "") == "browsing"

    def test_msedge(self):
        assert classify_context("msedge.exe", "") == "browsing"

    def test_brave(self):
        assert classify_context("brave.exe", "") == "browsing"

    def test_opera(self):
        assert classify_context("opera.exe", "") == "browsing"

    def test_vivaldi(self):
        assert classify_context("vivaldi.exe", "") == "browsing"

    # --- media ---
    def test_vlc(self):
        assert classify_context("vlc.exe", "") == "media"

    def test_mpv(self):
        assert classify_context("mpv.exe", "") == "media"

    def test_potplayer(self):
        assert classify_context("potplayer64.exe", "") == "media"

    def test_media_by_title_netflix(self):
        assert classify_context("chrome.exe", "Netflix") == "browsing"  # process wins over keyword

    def test_media_by_title_vlc(self):
        assert classify_context("explorer.exe", "VLC media player") == "media"

    def test_media_by_title_youtube(self):
        assert classify_context("explorer.exe", "YouTube - Mozilla Firefox") == "media"

    # --- gaming ---
    def test_steam(self):
        assert classify_context("steam.exe", "") == "gaming"

    def test_game_overlay(self):
        assert classify_context("gameoverlayui.exe", "") == "gaming"

    # --- unknown ---
    def test_notepad_unknown(self):
        assert classify_context("notepad.exe", "Untitled - Notepad") == "unknown"

    def test_explorer_no_keywords(self):
        assert classify_context("explorer.exe", "Documents") == "unknown"

    def test_completely_random(self):
        assert classify_context("foobar.exe", "random window title") == "unknown"

    # --- case insensitivity ---
    def test_uppercase_exe(self):
        assert classify_context("CODE.EXE", "") == "coding"

    def test_mixed_case_exe(self):
        assert classify_context("Chrome.Exe", "") == "browsing"

    def test_title_case_insensitive(self):
        assert classify_context("explorer.exe", "PYCHARM PROFESSIONAL") == "coding"

    # --- empty inputs ---
    def test_empty_both(self):
        assert classify_context("", "") == "unknown"

    def test_empty_exe_known_title(self):
        assert classify_context("", "Visual Studio Code") == "coding"


class TestForegroundInfo:
    def test_construction(self):
        info = ForegroundInfo(pid=1234, exe_name="code.exe", window_title="main.py", context="coding")
        assert info.pid == 1234
        assert info.exe_name == "code.exe"
        assert info.window_title == "main.py"
        assert info.context == "coding"

    def test_repr_contains_exe_and_context(self):
        info = ForegroundInfo(1, "chrome.exe", "Google", "browsing")
        r = repr(info)
        assert "chrome.exe" in r
        assert "browsing" in r


class TestContextRulesStructure:
    """Sanity-check the CONTEXT_RULES dict itself."""

    def test_all_expected_contexts_present(self):
        assert set(CONTEXT_RULES.keys()) >= {"coding", "browsing", "media", "gaming"}

    def test_each_context_has_processes_and_keywords(self):
        for ctx, rules in CONTEXT_RULES.items():
            assert "processes" in rules, f"{ctx} missing 'processes'"
            assert "keywords" in rules, f"{ctx} missing 'keywords'"
            assert isinstance(rules["processes"], set)
            assert isinstance(rules["keywords"], set)

    def test_all_process_names_are_lowercase(self):
        for ctx, rules in CONTEXT_RULES.items():
            for name in rules["processes"]:
                assert name == name.lower(), f"{ctx}: process name '{name}' is not lowercase"

    def test_all_keyword_strings_are_lowercase(self):
        for ctx, rules in CONTEXT_RULES.items():
            for kw in rules["keywords"]:
                assert kw == kw.lower(), f"{ctx}: keyword '{kw}' is not lowercase"
