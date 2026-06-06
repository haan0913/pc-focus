"""
Compute CPU throttle budget based on LLM offload ratio.

Ryzen 9 5950X: 16 physical cores / 32 logical processors (HT).
No P/E core distinction — affinity masks work on logical processors.
"""
from dataclasses import dataclass
import win32process


@dataclass
class CpuBudget:
    # How many logical cores background processes may use
    background_cores: int
    # win32 priority class for background processes
    background_priority: int
    # win32 priority class for inference process
    inference_priority: int
    # Should we touch affinity at all?
    throttle_affinity: bool
    # Human-readable label for status display
    label: str


def calculate_budget(gpu_fraction: float, total_logical_cores: int = 32) -> CpuBudget:
    """
    gpu_fraction=1.0: fully GPU — park the CPU
    gpu_fraction=0.0: fully CPU — don't touch anything
    """
    if gpu_fraction >= 0.99:
        # Model is entirely in VRAM. CPU is idle during inference.
        # Give background procs 4 logical cores, inference gets everything.
        return CpuBudget(
            background_cores=4,
            background_priority=win32process.IDLE_PRIORITY_CLASS,
            inference_priority=win32process.HIGH_PRIORITY_CLASS,
            throttle_affinity=True,
            label="full-GPU (CPU parked)",
        )
    elif gpu_fraction >= 0.80:
        # Mostly GPU. CPU contributes but not bottlenecked.
        return CpuBudget(
            background_cores=8,
            background_priority=win32process.BELOW_NORMAL_PRIORITY_CLASS,
            inference_priority=win32process.HIGH_PRIORITY_CLASS,
            throttle_affinity=True,
            label="mostly-GPU",
        )
    elif gpu_fraction >= 0.50:
        # Mixed. CPU is involved every token. Don't reduce cores but lower priority.
        return CpuBudget(
            background_cores=total_logical_cores,
            background_priority=win32process.BELOW_NORMAL_PRIORITY_CLASS,
            inference_priority=win32process.ABOVE_NORMAL_PRIORITY_CLASS,
            throttle_affinity=False,
            label="mixed CPU+GPU",
        )
    else:
        # CPU-heavy. Inference bottlenecked on CPU — give it everything.
        return CpuBudget(
            background_cores=total_logical_cores,
            background_priority=win32process.NORMAL_PRIORITY_CLASS,
            inference_priority=win32process.HIGH_PRIORITY_CLASS,
            throttle_affinity=False,
            label="CPU-heavy offload",
        )


def cores_to_affinity_mask(n_cores: int, total: int = 32) -> int:
    """Return bitmask for the first n_cores logical processors."""
    n = min(n_cores, total)
    return (1 << n) - 1
