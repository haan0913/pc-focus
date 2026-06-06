"""Tests for inference backend detection logic."""
import pytest
from unittest.mock import patch, MagicMock

from focus.backends.base import InferenceInfo
from focus.backends.llama_cpp import LlamaCppBackend, LMStudioBackend
from focus.backends.ollama import OllamaBackend


# ---------------------------------------------------------------------------
# llama.cpp — pure static methods (no I/O)
# ---------------------------------------------------------------------------

class TestLlamaCppParseLayers:
    def test_short_flag_ngl(self):
        n_gpu, _ = LlamaCppBackend._parse_layers(["-m", "model.gguf", "-ngl", "35"])
        assert n_gpu == 35

    def test_long_flag_n_gpu_layers(self):
        n_gpu, _ = LlamaCppBackend._parse_layers(["--n-gpu-layers", "40"])
        assert n_gpu == 40

    def test_long_flag_gpu_layers(self):
        n_gpu, _ = LlamaCppBackend._parse_layers(["--gpu-layers", "32"])
        assert n_gpu == 32

    def test_full_offload_99(self):
        n_gpu, n_total = LlamaCppBackend._parse_layers(["-ngl", "99"])
        assert n_gpu == 99
        assert n_total == 9999

    def test_full_offload_999(self):
        n_gpu, n_total = LlamaCppBackend._parse_layers(["-ngl", "999"])
        assert n_gpu == 999
        assert n_total == 9999

    def test_missing_ngl_flag(self):
        n_gpu, _ = LlamaCppBackend._parse_layers(["-m", "model.gguf"])
        assert n_gpu == -1

    def test_empty_cmdline(self):
        n_gpu, _ = LlamaCppBackend._parse_layers([])
        assert n_gpu == -1

    def test_ngl_at_end_without_value(self):
        # flag at end without a value — should not crash
        n_gpu, _ = LlamaCppBackend._parse_layers(["-ngl"])
        assert n_gpu == -1

    def test_ngl_non_integer_value(self):
        n_gpu, _ = LlamaCppBackend._parse_layers(["-ngl", "all"])
        assert n_gpu == -1

    def test_n_total_for_partial_load(self):
        # ngl=20 < 99 → n_total = max(20, 40) = 40
        _, n_total = LlamaCppBackend._parse_layers(["-ngl", "20"])
        assert n_total == 40

    def test_n_total_when_ngl_greater_than_40(self):
        _, n_total = LlamaCppBackend._parse_layers(["-ngl", "60"])
        assert n_total == 60  # max(60, 40)


class TestLlamaCppGpuFraction:
    def test_full_offload(self):
        assert LlamaCppBackend._gpu_fraction_from_layers(99, 9999) == 1.0

    def test_no_offload(self):
        assert LlamaCppBackend._gpu_fraction_from_layers(0, 40) == 0.0

    def test_half_offload(self):
        assert LlamaCppBackend._gpu_fraction_from_layers(20, 40) == 0.5

    def test_unknown_ngl_returns_conservative_half(self):
        assert LlamaCppBackend._gpu_fraction_from_layers(-1, 40) == 0.5

    def test_clamps_at_1(self):
        assert LlamaCppBackend._gpu_fraction_from_layers(50, 40) == 1.0

    def test_zero_total_layers(self):
        # Avoid ZeroDivisionError — returns 0.5 (unknown)
        assert LlamaCppBackend._gpu_fraction_from_layers(0, 0) == 0.5


class TestLlamaCppModelName:
    def test_windows_path(self):
        cmdline = ["llama-server.exe", "-m", "C:\\models\\mistral-7b-q4.gguf", "-ngl", "99"]
        assert LlamaCppBackend._model_name_from_cmdline(cmdline) == "mistral-7b-q4.gguf"

    def test_unix_path(self):
        cmdline = ["server", "--model", "/home/user/models/llama3-8b.gguf"]
        assert LlamaCppBackend._model_name_from_cmdline(cmdline) == "llama3-8b.gguf"

    def test_plain_filename(self):
        cmdline = ["-m", "ggml-model.bin"]
        assert LlamaCppBackend._model_name_from_cmdline(cmdline) == "ggml-model.bin"

    def test_missing_model_flag(self):
        assert LlamaCppBackend._model_name_from_cmdline(["-ngl", "99"]) == "unknown"

    def test_empty_cmdline(self):
        assert LlamaCppBackend._model_name_from_cmdline([]) == "unknown"


# ---------------------------------------------------------------------------
# Ollama backend — mocked HTTP
# ---------------------------------------------------------------------------

class TestOllamaBackend:
    BASE = "http://localhost:11434"

    def _make_backend(self):
        return OllamaBackend(self.BASE)

    def test_detect_model_loaded_full_gpu(self):
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "models": [{
                "name": "llama3:8b",
                "size": 4_000_000_000,
                "size_vram": 4_000_000_000,
            }]
        }
        with patch("focus.backends.ollama.requests.get", return_value=mock_resp), \
             patch.object(OllamaBackend, "_find_pid", return_value=1234):
            info = self._make_backend().detect()

        assert info is not None
        assert info.backend == "ollama"
        assert info.model_name == "llama3:8b"
        assert info.gpu_fraction == 1.0
        assert info.pid == 1234

    def test_detect_model_partial_gpu(self):
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "models": [{
                "name": "mixtral:8x7b",
                "size": 8_000_000_000,
                "size_vram": 4_000_000_000,
            }]
        }
        with patch("focus.backends.ollama.requests.get", return_value=mock_resp), \
             patch.object(OllamaBackend, "_find_pid", return_value=None):
            info = self._make_backend().detect()

        assert info is not None
        assert info.gpu_fraction == pytest.approx(0.5)

    def test_detect_no_model_loaded(self):
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"models": []}
        with patch("focus.backends.ollama.requests.get", return_value=mock_resp), \
             patch.object(OllamaBackend, "_find_pid", return_value=999):
            info = self._make_backend().detect()

        assert info is not None
        assert info.model_name == "(none loaded)"
        assert info.gpu_fraction == 0.0

    def test_detect_ollama_not_running(self):
        with patch("focus.backends.ollama.requests.get", side_effect=ConnectionError):
            info = self._make_backend().detect()
        assert info is None

    def test_detect_timeout(self):
        import requests as req_mod
        with patch("focus.backends.ollama.requests.get", side_effect=req_mod.Timeout):
            info = self._make_backend().detect()
        assert info is None

    def test_detect_vram_mb_calculation(self):
        size_vram = 6 * 1024 * 1024 * 1024  # 6 GB
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "models": [{"name": "x", "size": size_vram, "size_vram": size_vram}]
        }
        with patch("focus.backends.ollama.requests.get", return_value=mock_resp), \
             patch.object(OllamaBackend, "_find_pid", return_value=None):
            info = self._make_backend().detect()

        assert info.vram_mb == 6 * 1024  # 6144 MB

    def test_detect_zero_size_model(self):
        # size=0 edge case — should assume GPU if size_vram > 0
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "models": [{"name": "x", "size": 0, "size_vram": 100}]
        }
        with patch("focus.backends.ollama.requests.get", return_value=mock_resp), \
             patch.object(OllamaBackend, "_find_pid", return_value=None):
            info = self._make_backend().detect()

        assert info.gpu_fraction == 1.0

    def test_detect_both_sizes_zero(self):
        # Neither size reported → assume CPU
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {
            "models": [{"name": "x", "size": 0, "size_vram": 0}]
        }
        with patch("focus.backends.ollama.requests.get", return_value=mock_resp), \
             patch.object(OllamaBackend, "_find_pid", return_value=None):
            info = self._make_backend().detect()

        assert info.gpu_fraction == 0.0


# ---------------------------------------------------------------------------
# LM Studio backend — mocked HTTP
# ---------------------------------------------------------------------------

class TestLMStudioBackend:
    BASE = "http://localhost:1234"

    def test_detect_model_loaded(self):
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": [{"id": "mistral-7b-instruct"}]}
        with patch("focus.backends.llama_cpp.requests.get", return_value=mock_resp), \
             patch.object(LMStudioBackend, "_find_pid", return_value=5678):
            info = LMStudioBackend(self.BASE).detect()

        assert info is not None
        assert info.backend == "lm_studio"
        assert info.model_name == "mistral-7b-instruct"
        assert info.gpu_fraction == 1.0
        assert info.pid == 5678

    def test_detect_no_models(self):
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"data": []}
        with patch("focus.backends.llama_cpp.requests.get", return_value=mock_resp):
            info = LMStudioBackend(self.BASE).detect()

        assert info is None

    def test_detect_not_running(self):
        with patch("focus.backends.llama_cpp.requests.get", side_effect=ConnectionError):
            info = LMStudioBackend(self.BASE).detect()
        assert info is None

    def test_detect_http_error(self):
        import requests as req_mod
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = req_mod.HTTPError
        with patch("focus.backends.llama_cpp.requests.get", return_value=mock_resp):
            info = LMStudioBackend(self.BASE).detect()
        assert info is None


# ---------------------------------------------------------------------------
# InferenceInfo dataclass
# ---------------------------------------------------------------------------

class TestInferenceInfo:
    def test_construction_with_defaults(self):
        info = InferenceInfo("ollama", "llama3:8b", 1.0, 4096, 4096, "ollama.exe")
        assert info.pid is None  # default

    def test_construction_with_pid(self):
        info = InferenceInfo("ollama", "llama3:8b", 1.0, 4096, 4096, "ollama.exe", pid=42)
        assert info.pid == 42

    def test_gpu_fraction_range(self):
        for frac in (0.0, 0.5, 1.0):
            info = InferenceInfo("test", "model", frac, 0, 0, "test.exe")
            assert 0.0 <= info.gpu_fraction <= 1.0
