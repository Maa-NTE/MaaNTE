"""MXU 挂机队列的临时窗口大小。仅对明确归属于挂机任务的入口生效。"""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from maa.tasker import TaskerEventSink

from . import pienv, screen
from .logger import logger

IDLE_SECONDS = 0.8


def afk_entries(root, controller):
    """MXU 不传实例名。用当前控制器和任务入口匹配，多个实例共用的入口不改窗口。"""
    settings = root / "config/mxu-MaaNTE.json"
    data = json.loads(settings.read_text(encoding="utf-8-sig"))
    folder = root / "resource/tasks"
    if not folder.is_dir():
        folder = root / "assets/resource/tasks"
    entries = {}
    for file in folder.glob("*.json"):
        try:
            tasks = json.loads(file.read_text(encoding="utf-8-sig")).get("task", [])
            for task in tasks:
                if "RealTimeAssist" not in task.get("group", []):
                    entries[task["name"]] = task["entry"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logger.debug("[AFK] 未能解析任务文件 %s", file.name)
    wanted, other = set(), set()
    for instance in data.get("instances", []):
        if instance.get("controllerName") != controller:
            continue
        name = instance.get("name", "").strip()
        target = wanted if name == "挂机任务" else other
        for task in instance.get("tasks", []):
            entry = entries.get(task.get("taskName"))
            if entry and task.get("enabled", True):
                target.add(entry)
    return wanted - other


def current_client_size(hwnd):
    from . import win32_process as win

    current = win.find_window_by_process(
        "HTGame.exe", hwnd_class="UnrealWindow", selected_hwnd=hwnd
    )
    return win.get_client_size(current) if current else None


def refresh_screen(hwnd, fallback=None):
    """还原失败或窗口重建后，用实际客户区校正坐标缩放。"""
    try:
        size = current_client_size(hwnd)
    except (OSError, ValueError):
        size = None
    if not size or min(size) <= 0:
        size = fallback
    if size and min(size) > 0:
        screen.update_screen_size(*size)


class WindowLease:
    """持有子进程的输入管道。父进程异常退出时，子进程也能收到 EOF 并还原窗口。"""

    def __init__(self, hwnd):
        if type(hwnd) is not int or not 0 < hwnd < 2**64:
            raise ValueError("invalid HWND")
        self.hwnd = hwnd
        # 固定解释器、同目录脚本，唯一动态参数为十进制整数。无需 shell 转义。
        script = Path(__file__).resolve().with_name("afk_window.py")
        self.process = subprocess.Popen(
            [sys.executable, "-B", str(script), str(hwnd)],
            shell=False,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.original_size = None
        try:
            # 在首帧截图前等待窗口验证完成，卡死的游戏窗口不能阻塞整个 Agent。
            ready = threading.Event()
            reply = []

            def read_ready():
                try:
                    reply.append(self.process.stdout.readline())
                finally:
                    ready.set()

            threading.Thread(target=read_ready, daemon=True).start()
            if not ready.wait(10) or not reply or not reply[0]:
                raise RuntimeError("未收到窗口调整结果")
            result = json.loads(reply[0])
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "窗口调整失败"))
            self.original_size = tuple(result["before"])
            screen.update_screen_size(1280, 720)
            logger.info(
                "[AFK] 挂机窗口 %s → 1280×720，已核对客户区", self.original_size
            )
        except (OSError, ValueError, KeyError, RuntimeError):
            self.close()
            raise

    def _finish_later(self):
        self.process.wait()
        self.process.stdout.close()
        refresh_screen(self.hwnd, self.original_size)

    def close(self):
        try:
            self.process.stdin.close()
            code = self.process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            logger.warning("[AFK] 还原窗口尚未完成，恢复进程将继续处理")
            threading.Thread(target=self._finish_later, daemon=True).start()
            return
        finally:
            refresh_screen(self.hwnd, self.original_size)
        self.process.stdout.close()
        if code == 3:
            logger.info("[AFK] 同一窗口仍有其他挂机任务，暂不还原")
        elif code:
            logger.warning("[AFK] 窗口恢复进程退出码 %d，请检查游戏窗口", code)
        elif self.original_size:
            logger.info("[AFK] 已恢复挂机前的窗口状态，原客户区 %s", self.original_size)


class AfkResolution(TaskerEventSink):
    def __init__(self, entries, lease_factory=WindowLease):
        self.entries = entries
        self.lease_factory = lease_factory
        self.lock = threading.RLock()
        self.lease = None
        self.hwnd = None
        self.active = set()
        self.timer = None
        self.closed = False

    def _cancel_timer(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None

    def _release(self):
        self._cancel_timer()
        self.active.clear()
        lease, self.lease = self.lease, None
        self.hwnd = None
        if lease:
            lease.close()

    def _idle(self):
        with self.lock:
            if self.timer is threading.current_thread() and not self.active:
                self._release()

    def close(self):
        with self.lock:
            self.closed = True
            self._release()

    def on_raw_notification(self, tasker, msg, details):
        if details.get("entry") not in self.entries:
            return
        try:
            with self.lock:
                if self.closed:
                    return
                task_id = details["task_id"]
                if msg == "Tasker.Task.Starting":
                    # Win32 控制器的 UUID 是十六进制 HWND。由子进程再校验窗口归属。
                    hwnd = int(details["uuid"], 16)
                    if not 0 < hwnd < 2**64:
                        return
                    self._cancel_timer()
                    if self.hwnd != hwnd:
                        self._release()
                        self.lease = self.lease_factory(hwnd)
                        self.hwnd = hwnd
                    self.active.add(task_id)
                elif msg in (
                    "Tasker.Task.Succeeded",
                    "Tasker.Task.Failed",
                    "Tasker.Task.Stopped",
                ):
                    if task_id not in self.active:
                        return
                    self.active.discard(task_id)
                    if not self.active:
                        # 同一批的下一项会立即开始。空闲后再恢复，避免任务之间反复闪屏。
                        self.timer = threading.Timer(IDLE_SECONDS, self._idle)
                        self.timer.daemon = True
                        self.timer.start()
        except (
            KeyError,
            OSError,
            TypeError,
            ValueError,
            RuntimeError,
            subprocess.SubprocessError,
        ) as exc:
            logger.warning("[AFK] 临时窗口管理未生效，保留原任务流程：%s", exc)


def register_afk_resolution(server, root):
    if (
        os.name != "nt"
        or pienv.client_name().upper() != "MXU"
        or pienv.controller_type() != "Win32"
    ):
        return None
    controller = pienv.controller_name()
    if controller not in ("Win32", "Win32-Front", "Win32-Background"):
        return None
    try:
        entries = afk_entries(root, controller)
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        logger.warning("[AFK] 无法确认挂机任务配置，跳过自动调整：%s", exc)
        return None
    if not entries:
        return None
    sink = AfkResolution(entries)
    server.add_tasker_sink(sink)
    logger.info("[AFK] 已启用临时窗口管理，挂机任务入口 %s", sorted(entries))
    return sink
