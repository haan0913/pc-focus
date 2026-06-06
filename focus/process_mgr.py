"""
Windows process management: suspend, throttle (EcoQoS), boost, kill, restore.

Requires pywin32 + psutil. Some operations need admin elevation.

EcoQoS (ProcessPowerThrottling) forces a process onto efficiency-mode
execution: lower CPU frequency + prefer efficiency cores (P/E hybrid CPUs).
Combined with priority class changes, this is the gentlest-to-aggressive
throttle ladder:
  Focus mode  → EcoQoS only          (stays responsive, just cheaper)
  LLM mode    → EcoQoS + budget priority (IDLE/BELOW_NORMAL based on GPU load)
"""
import ctypes
import ctypes.wintypes
import logging
from dataclasses import dataclass, field

import psutil
import win32api
import win32con
import win32process

from .cpu_budget import CpuBudget, cores_to_affinity_mask

logger = logging.getLogger(__name__)

# Never modify these — system-critical
PROTECTED = {
    "system", "registry", "smss.exe", "csrss.exe", "wininit.exe",
    "winlogon.exe", "services.exe", "lsass.exe", "svchost.exe",
    "dwm.exe", "conhost.exe", "fontdrvhost.exe", "sihost.exe",
    "taskmgr.exe", "explorer.exe", "ntoskrnl.exe",
    "audiodg.exe", "lsm.exe", "spoolsv.exe",
}

# NT APIs for suspend/resume
_ntdll = ctypes.WinDLL("ntdll")
_ntdll.NtSuspendProcess.restype = ctypes.c_long
_ntdll.NtSuspendProcess.argtypes = [ctypes.wintypes.HANDLE]
_ntdll.NtResumeProcess.restype = ctypes.c_long
_ntdll.NtResumeProcess.argtypes = [ctypes.wintypes.HANDLE]

# EcoQoS via SetProcessInformation
_kernel32 = ctypes.windll.kernel32
_ProcessPowerThrottling = 4
_PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
_PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 1


class _PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version",     ctypes.c_ulong),
        ("ControlMask", ctypes.c_ulong),
        ("StateMask",   ctypes.c_ulong),
    ]


@dataclass
class ProcState:
    pid: int
    name: str
    original_priority: int
    original_affinity: int
    suspended: bool = False
    terminated: bool = False
    eco_qos: bool = False      # True → we applied EcoQoS; clear on restore


@dataclass
class Snapshot:
    modified: list[ProcState] = field(default_factory=list)
    boosted: list[ProcState] = field(default_factory=list)


# ── low-level helpers ─────────────────────────────────────────────────────────

def _open(pid: int, access: int = win32con.PROCESS_ALL_ACCESS):
    try:
        return win32api.OpenProcess(access, False, pid)
    except Exception:
        return None


def _get_priority(handle) -> int:
    try:
        return win32process.GetPriorityClass(handle)
    except Exception:
        return win32process.NORMAL_PRIORITY_CLASS


def _get_affinity(handle) -> int:
    try:
        proc_mask, _ = win32process.GetProcessAffinityMask(handle)
        return proc_mask
    except Exception:
        return 0xFFFFFFFF


def _is_protected(name: str) -> bool:
    return name.lower() in PROTECTED


# ── public primitives ─────────────────────────────────────────────────────────

def set_eco_qos(pid: int, enable: bool, name: str = "") -> bool:
    """
    Enable or disable EcoQoS (PROCESS_POWER_THROTTLING_EXECUTION_SPEED).

    When enabled the OS schedules the process on efficiency cores / lower
    frequencies.  Requires Windows 11 / Server 2022; silently no-ops on
    older Windows where SetProcessInformation ignores unknown classes.
    """
    if _is_protected(name):
        return False
    access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
    handle = _open(pid, access)
    if not handle:
        return False
    try:
        state = _PROCESS_POWER_THROTTLING_STATE()
        state.Version     = _PROCESS_POWER_THROTTLING_CURRENT_VERSION
        state.ControlMask = _PROCESS_POWER_THROTTLING_EXECUTION_SPEED
        state.StateMask   = _PROCESS_POWER_THROTTLING_EXECUTION_SPEED if enable else 0
        ok = bool(_kernel32.SetProcessInformation(
            int(handle),
            _ProcessPowerThrottling,
            ctypes.byref(state),
            ctypes.sizeof(state),
        ))
        return ok
    except Exception as e:
        logger.debug(f"set_eco_qos error for {name}({pid}): {e}")
        return False
    finally:
        win32api.CloseHandle(handle)


def suspend_process(pid: int, name: str = "") -> bool:
    if _is_protected(name):
        return False
    handle = _open(pid)
    if not handle:
        return False
    try:
        result = _ntdll.NtSuspendProcess(int(handle))
        if result != 0:
            logger.debug(f"NtSuspendProcess failed for {name}({pid}): 0x{result:08x}")
        return result == 0
    except Exception as e:
        logger.debug(f"suspend_process error for {name}({pid}): {e}")
        return False
    finally:
        win32api.CloseHandle(handle)


def resume_process(pid: int, name: str = "") -> bool:
    handle = _open(pid)
    if not handle:
        return False
    try:
        result = _ntdll.NtResumeProcess(int(handle))
        return result == 0
    except Exception as e:
        logger.debug(f"resume_process error for {name}({pid}): {e}")
        return False
    finally:
        win32api.CloseHandle(handle)


def set_priority(pid: int, priority_class: int, name: str = "") -> ProcState | None:
    if _is_protected(name):
        return None
    access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
    handle = _open(pid, access)
    if not handle:
        return None
    try:
        original_priority = _get_priority(handle)
        original_affinity = _get_affinity(handle)
        win32process.SetPriorityClass(handle, priority_class)
        return ProcState(pid, name, original_priority, original_affinity)
    except Exception as e:
        logger.debug(f"set_priority error for {name}({pid}): {e}")
        return None
    finally:
        win32api.CloseHandle(handle)


def set_affinity(pid: int, mask: int, name: str = "") -> bool:
    if _is_protected(name):
        return False
    access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
    handle = _open(pid, access)
    if not handle:
        return False
    try:
        win32process.SetProcessAffinityMask(handle, mask)
        return True
    except Exception as e:
        logger.debug(f"set_affinity error for {name}({pid}): {e}")
        return False
    finally:
        win32api.CloseHandle(handle)


def kill_process(pid: int, name: str = "") -> bool:
    if _is_protected(name):
        return False
    try:
        proc = psutil.Process(pid)
        proc.terminate()
        return True
    except Exception as e:
        logger.debug(f"kill_process error for {name}({pid}): {e}")
        return False


def restore_snapshot(snapshot: Snapshot):
    """Restore all processes to their pre-mode state."""
    for state in snapshot.modified:
        try:
            if state.suspended:
                resume_process(state.pid, state.name)
            if state.eco_qos:
                set_eco_qos(state.pid, False, state.name)
            access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
            handle = _open(state.pid, access)
            if handle:
                try:
                    win32process.SetPriorityClass(handle, state.original_priority)
                    win32process.SetProcessAffinityMask(handle, state.original_affinity)
                finally:
                    win32api.CloseHandle(handle)
        except Exception as e:
            logger.debug(f"restore error for {state.name}({state.pid}): {e}")

    for state in snapshot.boosted:
        try:
            access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
            handle = _open(state.pid, access)
            if handle:
                try:
                    win32process.SetPriorityClass(handle, state.original_priority)
                    win32process.SetProcessAffinityMask(handle, state.original_affinity)
                finally:
                    win32api.CloseHandle(handle)
        except Exception as e:
            logger.debug(f"restore boost error for {state.name}({state.pid}): {e}")


# ── mode-level functions ──────────────────────────────────────────────────────

def apply_llm_mode(
    kill_names: list[str],
    suspend_names: list[str],
    throttle_names: list[str],
    boost_names: list[str],
    budget: CpuBudget,
    inference_pids: list[int],
    total_cores: int = 32,
    user_pinned: list[str] | None = None,
) -> Snapshot:
    """
    Apply LLM mode process management.

    Throttle = EcoQoS + budget priority class (stacked for maximum effect).
    Audio-playing processes are skipped regardless of their list membership.
    user_pinned processes are never touched.

    Returns a Snapshot for later restore.
    """
    from .audio import get_audio_pids

    snapshot = Snapshot()
    kill_set     = {n.lower() for n in kill_names}
    suspend_set  = {n.lower() for n in suspend_names}
    throttle_set = {n.lower() for n in throttle_names}
    boost_set    = {n.lower() for n in boost_names}
    pinned_set   = {n.lower() for n in (user_pinned or [])}
    bg_affinity  = cores_to_affinity_mask(budget.background_cores, total_cores)

    audio_pids = set()
    try:
        audio_pids = get_audio_pids()
        if audio_pids:
            logger.debug(f"Audio-safe PIDs: {audio_pids}")
    except Exception as e:
        logger.debug(f"Audio PID detection failed: {e}")

    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid   = proc.info["pid"]
            name  = proc.info["name"] or ""
            lname = name.lower()

            if _is_protected(lname) or pid == 0:
                continue
            if lname in pinned_set:
                continue
            if pid in audio_pids:
                logger.debug(f"  skip (audio): {name} ({pid})")
                continue

            if lname in kill_set:
                logger.info(f"  kill: {name} ({pid})")
                kill_process(pid, name)

            elif lname in suspend_set:
                access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
                handle = _open(pid, access)
                if handle:
                    state = ProcState(pid, name, _get_priority(handle), _get_affinity(handle))
                    win32api.CloseHandle(handle)
                    if suspend_process(pid, name):
                        state.suspended = True
                        snapshot.modified.append(state)
                        logger.info(f"  suspend: {name} ({pid})")

            elif lname in throttle_set:
                # EcoQoS + priority class (stacked throttle)
                state = set_priority(pid, budget.background_priority, name)
                if state:
                    eco_ok = set_eco_qos(pid, True, name)
                    state.eco_qos = eco_ok
                    snapshot.modified.append(state)
                    if budget.throttle_affinity:
                        set_affinity(pid, bg_affinity, name)
                    logger.info(f"  throttle: {name} ({pid})")

            elif pid in inference_pids or lname in boost_set:
                access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
                handle = _open(pid, access)
                if handle:
                    state = ProcState(pid, name, _get_priority(handle), _get_affinity(handle))
                    win32api.CloseHandle(handle)
                    h2 = _open(pid, access)
                    if h2:
                        try:
                            win32process.SetPriorityClass(h2, budget.inference_priority)
                            full_mask = cores_to_affinity_mask(total_cores, total_cores)
                            win32process.SetProcessAffinityMask(h2, full_mask)
                        finally:
                            win32api.CloseHandle(h2)
                    snapshot.boosted.append(state)
                    logger.info(f"  boost: {name} ({pid})")

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    return snapshot


def apply_focus_mode(
    throttle_names: list[str],
    suspend_names: list[str],
    keep_names: list[str],
    context: str,
    user_pinned: list[str] | None = None,
) -> Snapshot:
    """
    Apply focus mode: EcoQoS-throttle / suspend distractions, leave focus procs alone.

    Focus mode uses EcoQoS only (no priority change) — distracting apps stay
    responsive when briefly foreground but don't hog efficiency cores in the
    background.  Audio-playing processes are always skipped.
    """
    from .audio import get_audio_pids

    snapshot    = Snapshot()
    throttle_set = {n.lower() for n in throttle_names}
    suspend_set  = {n.lower() for n in suspend_names}
    keep_set     = {n.lower() for n in keep_names}
    pinned_set   = {n.lower() for n in (user_pinned or [])}

    audio_pids = set()
    try:
        audio_pids = get_audio_pids()
    except Exception as e:
        logger.debug(f"Audio PID detection failed: {e}")

    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid   = proc.info["pid"]
            name  = proc.info["name"] or ""
            lname = name.lower()

            if _is_protected(lname) or pid == 0:
                continue
            if lname in keep_set or lname in pinned_set:
                continue
            if pid in audio_pids:
                logger.debug(f"  skip (audio): {name} ({pid})")
                continue

            if lname in suspend_set:
                access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
                handle = _open(pid, access)
                if handle:
                    state = ProcState(pid, name, _get_priority(handle), _get_affinity(handle))
                    win32api.CloseHandle(handle)
                    if suspend_process(pid, name):
                        state.suspended = True
                        snapshot.modified.append(state)
                        logger.info(f"  [focus/{context}] suspend: {name} ({pid})")

            elif lname in throttle_set:
                # EcoQoS only — gentler than priority change
                access = win32con.PROCESS_SET_INFORMATION | win32con.PROCESS_QUERY_INFORMATION
                handle = _open(pid, access)
                if handle:
                    state = ProcState(pid, name, _get_priority(handle), _get_affinity(handle))
                    win32api.CloseHandle(handle)
                    eco_ok = set_eco_qos(pid, True, name)
                    if eco_ok:
                        state.eco_qos = True
                        snapshot.modified.append(state)
                        logger.info(f"  [focus/{context}] eco-throttle: {name} ({pid})")

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    return snapshot
