"""进程级的性能设置。"""
import ctypes
import sys

PROCESS_POWER_THROTTLING = 4   # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
EXECUTION_SPEED = 1            # PROCESS_POWER_THROTTLING_EXECUTION_SPEED


def use_full_speed():
    """Windows 上退出省电模式，其他系统不做任何事。返回是否成功。

    Windows 会把后台进程（如经 SSH 启动的训练）限制在能效核（E 核）上，性能核完全闲置。
    设置只对当前进程有效，不会传给子进程，所以采样进程也要各自调用。
    """
    if sys.platform != "win32":
        return True
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    # PROCESS_POWER_THROTTLING_STATE：版本、要控制的项、该项的状态（0 为关闭限流）
    state = (ctypes.c_ulong * 3)(1, EXECUTION_SPEED, 0)
    return bool(k.SetProcessInformation(k.GetCurrentProcess(), PROCESS_POWER_THROTTLING, state, ctypes.sizeof(state)))
