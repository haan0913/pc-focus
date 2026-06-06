"""
WASAPI audio session PID enumeration via ctypes COM.

Enumerates the default render endpoint's audio sessions and returns
the set of PIDs that have active sessions.  Falls back gracefully
(returns empty set) if COM / audio stack is unavailable.
"""
import ctypes
import ctypes.wintypes
import logging

logger = logging.getLogger(__name__)

_ole32 = ctypes.windll.ole32

CLSCTX_ALL = 0x17
COINIT_APARTMENTTHREADED = 0x2
S_OK = 0
_eRender = 0
_eMultimedia = 1


# ── GUID helper ───────────────────────────────────────────────────────────────

class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _guid(d1, d2, d3, *b8) -> _GUID:
    g = _GUID()
    g.Data1, g.Data2, g.Data3 = d1, d2, d3
    for i, b in enumerate(b8):
        g.Data4[i] = b
    return g


_CLSID_MMDeviceEnumerator = _guid(0xBCDE0395, 0xE52F, 0x467C, 0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E)
_IID_IMMDeviceEnumerator   = _guid(0xA95664D2, 0x9614, 0x4F35, 0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6)
_IID_IAudioSessionManager2 = _guid(0x77AA99A0, 0x1BD6, 0x484F, 0x8B, 0xC7, 0x2C, 0x65, 0x4C, 0x9A, 0x9B, 0x6F)
_IID_IAudioSessionControl2 = _guid(0xBFB7FF88, 0x7239, 0x4FC9, 0x8F, 0xA2, 0x07, 0xC9, 0x50, 0xBE, 0x9C, 0x6D)


# ── COM vtable helpers ────────────────────────────────────────────────────────

def _vtbl(com_addr: int, idx: int, restype, *argtypes):
    """Return callable for vtable method `idx` of COM object at address `com_addr`."""
    vt_ptr = ctypes.cast(com_addr, ctypes.POINTER(ctypes.c_void_p))[0]
    fn_ptr = ctypes.cast(vt_ptr, ctypes.POINTER(ctypes.c_void_p))[idx]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn_ptr)


def _qi(com_addr: int, iid: _GUID) -> int | None:
    """QueryInterface → new interface address, or None on failure."""
    p_out = ctypes.c_void_p()
    hr = _vtbl(com_addr, 0, ctypes.HRESULT,
               ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
               )(com_addr, ctypes.byref(iid), ctypes.byref(p_out))
    return p_out.value if (hr == S_OK and p_out.value) else None


def _release(com_addr: int | None) -> None:
    if com_addr:
        try:
            _vtbl(com_addr, 2, ctypes.c_ulong)(com_addr)
        except Exception:
            pass


# ── public API ────────────────────────────────────────────────────────────────

def get_audio_pids() -> set[int]:
    """
    Return PIDs that have active WASAPI sessions on the default render device.

    Typical use: skip throttling any PID that appears in this set (audio in use).
    """
    pids: set[int] = set()
    enumerator = device = session_mgr = session_enum = None
    try:
        # CoInitializeEx may return S_FALSE (already inited) — that's fine
        _ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)

        # IMMDeviceEnumerator
        p = ctypes.c_void_p()
        hr = _ole32.CoCreateInstance(
            ctypes.byref(_CLSID_MMDeviceEnumerator), None, CLSCTX_ALL,
            ctypes.byref(_IID_IMMDeviceEnumerator), ctypes.byref(p))
        if hr != S_OK or not p.value:
            return pids
        enumerator = p.value

        # GetDefaultAudioEndpoint(eRender, eMultimedia) → IMMDevice  [vtable 4]
        p = ctypes.c_void_p()
        hr = _vtbl(enumerator, 4, ctypes.HRESULT,
                   ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
                   )(enumerator, _eRender, _eMultimedia, ctypes.byref(p))
        if hr != S_OK or not p.value:
            return pids
        device = p.value

        # IMMDevice::Activate → IAudioSessionManager2  [vtable 3]
        p = ctypes.c_void_p()
        hr = _vtbl(device, 3, ctypes.HRESULT,
                   ctypes.POINTER(_GUID), ctypes.c_uint, ctypes.c_void_p,
                   ctypes.POINTER(ctypes.c_void_p)
                   )(device, ctypes.byref(_IID_IAudioSessionManager2),
                     CLSCTX_ALL, None, ctypes.byref(p))
        if hr != S_OK or not p.value:
            return pids
        session_mgr = p.value

        # GetSessionEnumerator  [vtable 5]
        p = ctypes.c_void_p()
        hr = _vtbl(session_mgr, 5, ctypes.HRESULT,
                   ctypes.POINTER(ctypes.c_void_p)
                   )(session_mgr, ctypes.byref(p))
        if hr != S_OK or not p.value:
            return pids
        session_enum = p.value

        # GetCount  [vtable 3]
        count = ctypes.c_int(0)
        _vtbl(session_enum, 3, ctypes.HRESULT,
              ctypes.POINTER(ctypes.c_int))(session_enum, ctypes.byref(count))

        for i in range(count.value):
            # GetSession  [vtable 4]
            p = ctypes.c_void_p()
            hr = _vtbl(session_enum, 4, ctypes.HRESULT,
                       ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)
                       )(session_enum, i, ctypes.byref(p))
            if hr != S_OK or not p.value:
                continue
            sc = p.value

            # QI → IAudioSessionControl2
            sc2 = _qi(sc, _IID_IAudioSessionControl2)
            _release(sc)
            if not sc2:
                continue

            # GetProcessId  [vtable 14]
            pid = ctypes.wintypes.DWORD(0)
            hr = _vtbl(sc2, 14, ctypes.HRESULT,
                       ctypes.POINTER(ctypes.wintypes.DWORD)
                       )(sc2, ctypes.byref(pid))
            if hr == S_OK and pid.value > 0:
                pids.add(pid.value)
            _release(sc2)

    except Exception as e:
        logger.debug(f"get_audio_pids COM error: {e}")
    finally:
        _release(session_enum)
        _release(session_mgr)
        _release(device)
        _release(enumerator)

    return pids
