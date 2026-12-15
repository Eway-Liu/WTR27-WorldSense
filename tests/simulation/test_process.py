import ctypes
import sys
import types

import pytest

from simulation import process


def test_full_speed_is_noop_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert process.use_full_speed()


@pytest.mark.parametrize("ok", [0, 1])
def test_full_speed_turns_off_execution_throttling(monkeypatch, ok):
    calls = []

    def set_information(handle, kind, state, size):
        calls.append((handle, kind, list(state), size))
        return ok

    kernel = types.SimpleNamespace(GetCurrentProcess=lambda: 42, SetProcessInformation=set_information)
    # 普通函数也能挂 restype / argtypes，与 ctypes 函数指针一致
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: kernel, raising=False)
    assert process.use_full_speed() is bool(ok)
    size = 3 * ctypes.sizeof(ctypes.c_ulong)
    assert calls == [(42, 4, [1, 1, 0], size)]


@pytest.mark.skipif(sys.platform != "win32", reason="只在 Windows 上有效")
def test_full_speed_on_real_windows():
    assert process.use_full_speed()
