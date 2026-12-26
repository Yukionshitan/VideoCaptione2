"""Reuse the running Windows window when its launcher is opened again."""

import atexit
import os
from hashlib import sha256
from time import monotonic, sleep

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    import psutil
    import win32con
    import win32gui
    import winerror

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _user32 = ctypes.WinDLL("user32")
    _create_mutex = _kernel32.CreateMutexW
    _create_mutex.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    _create_mutex.restype = wintypes.HANDLE
    _close_handle = _kernel32.CloseHandle
    _close_handle.argtypes = (wintypes.HANDLE,)
    _close_handle.restype = wintypes.BOOL
    _get_window_pid = _user32.GetWindowThreadProcessId
    _get_window_pid.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    _get_window_pid.restype = wintypes.DWORD
    _show_window_async = _user32.ShowWindowAsync
    _show_window_async.argtypes = (wintypes.HWND, ctypes.c_int)
    _show_window_async.restype = wintypes.BOOL
    _set_foreground_window = _user32.SetForegroundWindow
    _set_foreground_window.argtypes = (wintypes.HWND,)
    _set_foreground_window.restype = wintypes.BOOL


def _canonical_path(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def _find_running_window(executable: str) -> int | None:
    match = None
    checked_pids = {os.getpid()}

    def visit(window, _):
        nonlocal match
        if match is not None:
            return True
        try:
            if (
                not win32gui.IsWindowVisible(window)
                or win32gui.GetWindow(window, win32con.GW_OWNER)
                or not win32gui.GetWindowText(window)
            ):
                return True
            pid = wintypes.DWORD()
            if _get_window_pid(window, ctypes.byref(pid)) and pid.value not in checked_pids:
                checked_pids.add(pid.value)
                if _canonical_path(psutil.Process(pid.value).exe()) == executable:
                    match = window
        except (win32gui.error, psutil.Error, OSError):
            # A window can disappear during enumeration or belong to another account.
            pass
        return True

    try:
        win32gui.EnumWindows(visit, None)
    except win32gui.error as exc:
        # Some Windows desktops have no enumerable windows at startup.
        # Activation is best-effort. The install mutex still owns the launch.
        if exc.winerror != winerror.ERROR_FILE_NOT_FOUND:
            raise
    return match


def _activate_existing_window(executable: str) -> bool:
    window = _find_running_window(executable)
    if window is None:
        return False
    try:
        if win32gui.IsIconic(window):
            _show_window_async(window, win32con.SW_RESTORE)
        popup = win32gui.GetWindow(window, win32con.GW_ENABLEDPOPUP)
        target = popup if popup and win32gui.IsWindowVisible(popup) else window
        if not _set_foreground_window(target):
            win32gui.FlashWindow(window, True)
    except win32gui.error:
        return bool(win32gui.IsWindow(window))
    return True


def claim_launch(executable: str) -> bool:
    """Claim this install for the lifetime of the process, or activate its existing window."""
    if os.name != "nt":
        return True

    executable = _canonical_path(executable)
    install_id = sha256(os.fsencode(executable)).hexdigest()[:32]
    ctypes.set_last_error(0)
    handle = _create_mutex(None, False, f"Local\\VideoCaptioner-{install_id}")
    error = ctypes.get_last_error()
    if handle and error != winerror.ERROR_ALREADY_EXISTS:
        # A copy launched before this guard was added can still have a window.
        if _activate_existing_window(executable):
            _close_handle(handle)
            return False
        atexit.register(_close_handle, handle)
        return True

    if handle:
        _close_handle(handle)
    elif error != winerror.ERROR_ACCESS_DENIED:
        raise ctypes.WinError(error)

    # A simultaneous launch can arrive before the first process has shown its window.
    deadline = monotonic() + 2
    while not _activate_existing_window(executable) and monotonic() < deadline:
        sleep(0.08)
    return False
