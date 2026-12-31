"""独立的临时窗口管理进程。只允许修改已连接的异环本地游戏窗口。"""

import ctypes
import json
import mmap
import secrets
import sys
import time
from contextlib import contextmanager
from ctypes import wintypes as wt
from pathlib import Path

if __name__ == "__main__":
    # 发行包内嵌 Python 使用 ._pth，不会自动加入脚本目录。
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import win32_process as win
else:
    from . import win32_process as win


class Placement(ctypes.Structure):
    _fields_ = [
        ("length", wt.UINT),
        ("flags", wt.UINT),
        ("showCmd", wt.UINT),
        ("ptMinPosition", wt.POINT),
        ("ptMaxPosition", wt.POINT),
        ("rcNormalPosition", wt.RECT),
    ]


user = win.user32
for fn in (user.GetWindowPlacement, user.SetWindowPlacement):
    fn.argtypes = [wt.HWND, ctypes.POINTER(Placement)]
    fn.restype = wt.BOOL
user.IsHungAppWindow.argtypes = [wt.HWND]
user.IsHungAppWindow.restype = wt.BOOL
TARGET = (1280, 720)
FRAME_MASK = win.WS_CAPTION | win.WS_POPUP
MARKER = "MaaNTE.AFK.Window.v1"
user.SetPropW.argtypes = [wt.HWND, wt.LPCWSTR, wt.HANDLE]
user.SetPropW.restype = wt.BOOL
for fn in (user.GetPropW, user.RemovePropW):
    fn.argtypes = [wt.HWND, wt.LPCWSTR]
    fn.restype = wt.HANDLE

kernel = win.kernel32
kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.LPCWSTR]
kernel.CreateMutexW.restype = wt.HANDLE
kernel.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
kernel.WaitForSingleObject.restype = wt.DWORD
kernel.ReleaseMutex.argtypes = [wt.HANDLE]
kernel.CloseHandle.argtypes = [wt.HANDLE]


@contextmanager
def window_lock(name):
    mutex = kernel.CreateMutexW(None, False, name)
    if not mutex:
        raise ctypes.WinError()
    try:
        # WAIT_OBJECT_0 或 WAIT_ABANDONED 表示本线程已经取得锁。
        if kernel.WaitForSingleObject(mutex, 5000) not in (0, 0x80):
            raise RuntimeError("window lease lock timeout")
        try:
            yield
        finally:
            kernel.ReleaseMutex(mutex)
    finally:
        kernel.CloseHandle(mutex)


def window_pid(hwnd):
    pid = wt.DWORD()
    if not user.IsWindow(hwnd) or not user.GetWindowThreadProcessId(
        hwnd, ctypes.byref(pid)
    ):
        raise RuntimeError("invalid window")
    return pid.value


def game_pid(hwnd):
    pid = window_pid(hwnd)
    if (
        win.get_class_name(hwnd) != "UnrealWindow"
        or win.get_window_text(hwnd).strip() not in ("异环", "NTE")
        or pid not in win.get_pids_by_name("HTGame.exe")
        or not user.IsWindowVisible(hwnd)
    ):
        raise RuntimeError("not a local HTGame window")
    return pid


class GameWindow(ctypes.Structure):
    """无进程内指针的快照，同一桌面会话的辅助进程通过命名映射共享。"""

    _fields_ = [
        ("hwnd", wt.HWND),
        ("pid", wt.DWORD),
        ("token", wt.HANDLE),
        ("users", wt.DWORD),
        ("placement", Placement),
        ("style", wt.DWORD),
        ("_rect", wt.RECT),
        ("_size", wt.SIZE),
        ("iconic", wt.BOOL),
        ("zoomed", wt.BOOL),
        ("changed", wt.BOOL),
    ]

    @property
    def size(self):
        return self._size.cx, self._size.cy

    @property
    def rect(self):
        r = self._rect
        return r.left, r.top, r.right, r.bottom

    def __init__(self, hwnd):
        super().__init__()
        self.hwnd = hwnd
        self.pid = game_pid(hwnd)
        if user.IsHungAppWindow(hwnd):
            raise RuntimeError("window is not responding")
        self.placement = Placement(length=ctypes.sizeof(Placement))
        if not user.GetWindowPlacement(hwnd, ctypes.byref(self.placement)):
            raise RuntimeError("cannot read placement")
        self.style = user.GetWindowLongW(hwnd, win.GWL_STYLE) & 0xFFFFFFFF
        rect = win.get_window_rect(hwnd)
        size = win.get_client_size(hwnd)
        if not self.style or not rect or not size:
            raise RuntimeError("incomplete window state")
        self._rect = wt.RECT(*rect)
        self._size = wt.SIZE(*size)
        self.iconic = bool(user.IsIconic(hwnd))
        self.zoomed = bool(user.IsZoomed(hwnd))
        self.changed = False
        self.token = secrets.randbits(31) + 1

    def is_original(self):
        return (
            bool(self.token)
            and user.GetPropW(self.hwnd, MARKER) == self.token
            and window_pid(self.hwnd) == self.pid
        )

    def resize(self):
        if game_pid(self.hwnd) != self.pid or not user.SetPropW(
            self.hwnd, MARKER, self.token
        ):
            raise RuntimeError("cannot identify original window")
        if (
            self.size == TARGET
            and not self.iconic
            and not self.zoomed
            and self.style & win.WS_CAPTION
        ):
            return
        self.changed = True
        if not win.resize_client_area(self.hwnd, *TARGET, center=True, tolerance=0):
            raise RuntimeError("cannot set 1280x720")
        if win.get_client_size(self.hwnd) != TARGET:
            raise RuntimeError("client size verification failed")

    def restore(self):
        # HWND 和 PID 都可能被复用，窗口销毁后原先绑定的属性不会跟随新窗口。
        if not self.is_original():
            return False
        try:
            return self._restore()
        finally:
            if self.is_original():
                user.RemovePropW(self.hwnd, MARKER)

    def _restore(self):
        if not self.changed:
            return True
        h = self.hwnd
        # 原窗口关闭或句柄被复用时，不能将原尺寸应用到新窗口。
        if game_pid(h) != self.pid:
            return False
        current = user.GetWindowLongW(h, win.GWL_STYLE) & 0xFFFFFFFF
        flags = win.SWP_NOZORDER | win.SWP_NOACTIVATE
        if (current ^ self.style) & FRAME_MASK:
            restored = (current & ~FRAME_MASK) | (self.style & FRAME_MASK)
            user.SetWindowLongW(h, win.GWL_STYLE, wt.LONG(restored).value)
            user.SetWindowPos(
                h,
                None,
                0,
                0,
                0,
                0,
                flags | win.SWP_FRAMECHANGED | win.SWP_NOSIZE | win.SWP_NOMOVE,
            )
        if not user.SetWindowPlacement(h, ctypes.byref(self.placement)):
            return False
        if not self.iconic and not self.zoomed:
            x, y, right, bottom = self.rect
            if not user.SetWindowPos(h, None, x, y, right - x, bottom - y, flags):
                return False
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if not self.is_original():
                return False
            restored_style = user.GetWindowLongW(h, win.GWL_STYLE)
            if (
                not ((restored_style ^ self.style) & FRAME_MASK)
                and bool(user.IsIconic(h)) == self.iconic
                and bool(user.IsZoomed(h)) == self.zoomed
                and (
                    self.iconic
                    or (
                        win.get_window_rect(h) == self.rect
                        and win.get_client_size(h) == self.size
                    )
                )
            ):
                self.changed = False
                return True
            time.sleep(0.05)
        return False


class SharedLease:
    """第一个进程保存窗口状态，最后一个离开的进程负责还原。"""

    def __init__(self, hwnd):
        self.hwnd = hwnd
        self.pid = game_pid(hwnd)
        self.name = f"Local\\MaaNTE.AFK.v1.{self.pid}.{hwnd}"
        self.token = None
        self.mapping = mmap.mmap(-1, ctypes.sizeof(GameWindow), tagname=self.name)

    def acquire(self):
        with window_lock(self.name + ".lock"):
            state = GameWindow.from_buffer_copy(self.mapping)
            if (
                state.users
                and state.hwnd == self.hwnd
                and state.pid == self.pid
                and state.is_original()
            ):
                if win.get_client_size(self.hwnd) != TARGET:
                    raise RuntimeError("shared window size changed")
            else:
                state = GameWindow(self.hwnd)
                try:
                    state.resize()
                except (OSError, ValueError, RuntimeError):
                    state.restore()
                    raise
            state.users += 1
            self.mapping[:] = bytes(state)
            self.token = state.token
            return state.size

    def release(self):
        try:
            if self.token is None:
                return 1
            with window_lock(self.name + ".lock"):
                state = GameWindow.from_buffer_copy(self.mapping)
                if (
                    state.hwnd != self.hwnd
                    or state.pid != self.pid
                    or state.token != self.token
                    or not state.users
                ):
                    return 2
                state.users -= 1
                self.mapping[:] = bytes(state)
                if state.users:
                    return 3
                return 0 if state.restore() else 2
        finally:
            self.mapping.close()


def run(hwnd):
    lease = None
    code = 1
    try:
        if hasattr(user, "SetThreadDpiAwarenessContext"):
            user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        lease = SharedLease(hwnd)
        before = lease.acquire()
        sys.stdout.write(json.dumps({"ok": True, "before": before}) + "\n")
        sys.stdout.flush()
        sys.stdin.buffer.read(1)
    except (OSError, RuntimeError, ValueError) as exc:
        code = 1
        if not isinstance(exc, BrokenPipeError):
            sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
            sys.stdout.flush()
    finally:
        if lease:
            code = lease.release()
    return code


if __name__ == "__main__":
    sys.exit(run(int(sys.argv[1])))
