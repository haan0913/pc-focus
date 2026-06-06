"""Tests for CPU budget calculation logic."""
import win32process
import pytest

from focus.cpu_budget import calculate_budget, cores_to_affinity_mask


# ---------------------------------------------------------------------------
# calculate_budget — tier boundaries
# ---------------------------------------------------------------------------

class TestCalculateBudget:
    def test_full_gpu_at_100pct(self):
        b = calculate_budget(1.0)
        assert b.background_cores == 4
        assert b.throttle_affinity is True
        assert b.inference_priority == win32process.HIGH_PRIORITY_CLASS
        assert b.background_priority == win32process.IDLE_PRIORITY_CLASS
        assert "full-GPU" in b.label

    def test_full_gpu_at_exact_99pct(self):
        b = calculate_budget(0.99)
        assert b.background_cores == 4
        assert b.throttle_affinity is True

    def test_mostly_gpu_at_80pct(self):
        # 0.80 is the lower bound of the mostly-GPU tier
        b = calculate_budget(0.80)
        assert b.background_cores == 8
        assert b.throttle_affinity is True
        assert b.background_priority == win32process.BELOW_NORMAL_PRIORITY_CLASS

    def test_mostly_gpu_between_80_and_99(self):
        b = calculate_budget(0.90)
        assert b.background_cores == 8
        assert b.throttle_affinity is True

    def test_mixed_at_50pct(self):
        # 0.50 is the lower bound of the mixed tier
        b = calculate_budget(0.50)
        assert b.throttle_affinity is False
        assert b.background_priority == win32process.BELOW_NORMAL_PRIORITY_CLASS

    def test_mixed_between_50_and_80(self):
        b = calculate_budget(0.65, total_logical_cores=32)
        assert b.background_cores == 32  # all cores; only priority changes
        assert b.throttle_affinity is False

    def test_cpu_heavy_below_50pct(self):
        b = calculate_budget(0.30)
        assert b.throttle_affinity is False
        assert b.background_priority == win32process.NORMAL_PRIORITY_CLASS

    def test_cpu_heavy_at_zero(self):
        b = calculate_budget(0.0)
        assert b.throttle_affinity is False
        assert b.background_priority == win32process.NORMAL_PRIORITY_CLASS

    def test_tier_boundary_just_below_99(self):
        # 0.989 → mostly-GPU, not full-GPU
        b = calculate_budget(0.989)
        assert b.background_cores == 8

    def test_tier_boundary_just_below_80(self):
        # 0.799 → mixed
        b = calculate_budget(0.799)
        assert b.throttle_affinity is False

    def test_tier_boundary_just_below_50(self):
        # 0.499 → CPU-heavy
        b = calculate_budget(0.499)
        assert b.background_priority == win32process.NORMAL_PRIORITY_CLASS

    def test_custom_total_cores(self):
        b = calculate_budget(0.65, total_logical_cores=16)
        assert b.background_cores == 16  # uses the custom total

    def test_label_is_string(self):
        for frac in (0.0, 0.4, 0.65, 0.85, 1.0):
            assert isinstance(calculate_budget(frac).label, str)
            assert len(calculate_budget(frac).label) > 0


# ---------------------------------------------------------------------------
# cores_to_affinity_mask
# ---------------------------------------------------------------------------

class TestCoresToAffinityMask:
    def test_zero_cores(self):
        assert cores_to_affinity_mask(0, 32) == 0

    def test_one_core(self):
        assert cores_to_affinity_mask(1, 32) == 0b1

    def test_four_cores(self):
        assert cores_to_affinity_mask(4, 32) == 0b1111  # 0xF

    def test_eight_cores(self):
        assert cores_to_affinity_mask(8, 32) == 0xFF

    def test_sixteen_cores(self):
        assert cores_to_affinity_mask(16, 32) == 0xFFFF

    def test_all_32_cores(self):
        assert cores_to_affinity_mask(32, 32) == 0xFFFFFFFF

    def test_clamps_to_total(self):
        # Requesting 64 on a 32-core machine should give all 32
        assert cores_to_affinity_mask(64, 32) == 0xFFFFFFFF

    def test_exact_total(self):
        # n == total → all bits set
        assert cores_to_affinity_mask(8, 8) == 0xFF
