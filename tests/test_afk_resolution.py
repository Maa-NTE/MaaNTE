"""挂机队列的生命周期测试。无需游戏窗口。"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "agent"), *sys.path]
):
    from utils import afk_resolution as afk


class AfkResolutionTest(unittest.TestCase):
    def setUp(self):
        self.factory = Mock()
        self.sink = afk.AfkResolution({"First", "Second"}, self.factory)
        self.addCleanup(self.sink.close)

    def notify(self, event, number=1, entry="First", hwnd=987):
        self.sink.on_raw_notification(
            None,
            "Tasker.Task." + event,
            {"entry": entry, "task_id": number, "uuid": f"{hwnd:016X}"},
        )

    def test_queue_does_not_restore_between_tasks(self):
        self.notify("Starting")
        self.notify("Succeeded")
        previous_timer = self.sink.timer
        self.notify("Starting", 2, "Second")
        self.assertTrue(previous_timer.finished.is_set())
        self.factory.assert_called_once_with(987)
        self.factory.return_value.close.assert_not_called()
        self.notify("Succeeded", 2, "Second")
        self.sink.timer.join(2)
        self.factory.return_value.close.assert_called_once()

    def test_failed_and_stopped_tasks_release_window(self):
        for event in ("Failed", "Stopped"):
            with self.subTest(event=event):
                self.factory.reset_mock()
                self.notify("Starting")
                self.notify(event)
                timer = self.sink.timer
                self.assertIsNotNone(timer)
                timer.join(2)
                self.factory.return_value.close.assert_called_once()

    def test_agent_shutdown_releases_pending_window_once(self):
        self.notify("Starting")
        self.notify("Succeeded")
        self.sink.close()
        self.sink.close()
        self.notify("Starting", 2, "Second")
        self.factory.assert_called_once()
        self.factory.return_value.close.assert_called_once()

    def test_unrelated_tasks_do_not_resize(self):
        self.notify("Starting", entry="RealTimeTaskMain")
        self.notify("Succeeded", entry="RealTimeTaskMain")
        self.factory.assert_not_called()

    def test_switching_window_releases_old_lease(self):
        first = Mock()
        second = Mock()
        self.factory.side_effect = [first, second]
        self.notify("Starting")
        self.notify("Starting", 2, "Second", hwnd=234)
        self.assertEqual(self.factory.call_args_list, [call(987), call(234)])
        self.notify("Succeeded")
        first.close.assert_called_once()
        second.close.assert_not_called()
        self.sink.close()
        second.close.assert_called_once()

    def test_scope_ignores_other_controllers_shared_entries_and_realtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "resource/tasks").mkdir(parents=True)
            tasks = [
                {"name": "Cafe", "entry": "First"},
                {"name": "Daily", "entry": "Second"},
                {"name": "Assist", "entry": "Loop", "group": ["RealTimeAssist"]},
                {"name": "Off", "entry": "Disabled"},
            ]
            (root / "resource/tasks/tasks.json").write_text(
                json.dumps({"task": tasks}), encoding="utf-8"
            )
            queue = [
                {"taskName": item["name"], "enabled": item["name"] != "Off"}
                for item in tasks
            ]
            instances = [
                {"name": "挂机任务", "controllerName": "Win32-Front", "tasks": queue},
                {"name": "Other", "controllerName": "Win32-Front", "tasks": [queue[1]]},
                {"name": "Other", "controllerName": "Win32", "tasks": [queue[0]]},
            ]
            (root / "config/mxu-MaaNTE.json").write_text(
                json.dumps({"instances": instances}), encoding="utf-8"
            )
            self.assertEqual(afk.afk_entries(root, "Win32-Front"), {"First"})
            self.assertEqual(afk.afk_entries(root, "Win32"), set())

    def test_invalid_window_cannot_start_helper(self):
        with patch.object(afk.subprocess, "Popen") as spawn:
            for value in (0, -1, 2**64, "12", "1 & echo", True, None):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    afk.WindowLease(value)
            spawn.assert_not_called()

    def test_helper_uses_fixed_argv_without_shell(self):
        with patch.object(afk.subprocess, "Popen") as spawn, patch.object(
            afk.subprocess, "CREATE_NO_WINDOW", 0, create=True
        ), patch.object(afk.screen, "update_screen_size"):
            proc = spawn.return_value
            proc.stdout.readline.return_value = b'{"ok":true,"before":[1600,900]}\n'
            lease = afk.WindowLease(987)
            command = spawn.call_args.args[0]
            self.assertEqual(
                command,
                [
                    sys.executable,
                    "-B",
                    str(Path(afk.__file__).resolve().with_name("afk_window.py")),
                    "987",
                ],
            )
            self.assertIs(spawn.call_args.kwargs["shell"], False)
            with patch.object(afk, "refresh_screen"):
                lease.close()

    def test_restore_always_rereads_screen(self):
        for code in (0, 2, 3, afk.subprocess.TimeoutExpired("helper", 4)):
            with self.subTest(code=code), patch.object(
                afk, "refresh_screen"
            ) as refresh, patch.object(afk.threading, "Thread") as thread:
                lease = afk.WindowLease.__new__(afk.WindowLease)
                lease.hwnd = 987
                lease.original_size = (3440, 1440)
                lease.process = Mock()
                lease.process.wait.side_effect = [code, 0]
                lease.close()
                refresh.assert_called_with(987, (3440, 1440))
                if isinstance(code, afk.subprocess.TimeoutExpired):
                    thread.return_value.start.assert_called_once()
                    thread.call_args.kwargs["target"]()
                    self.assertEqual(refresh.call_count, 2)

    def test_recreated_window_is_used_for_scaling(self):
        with patch.object(
            afk, "current_client_size", return_value=(1920, 1080)
        ), patch.object(afk.screen, "update_screen_size") as update:
            afk.refresh_screen(987, (3440, 1440))
            update.assert_called_once_with(1920, 1080)


@unittest.skipUnless(sys.platform == "win32", "Windows 命名映射与窗口属性")
class SharedWindowTest(unittest.TestCase):
    def setUp(self):
        from utils import afk_window as window

        self.window = window
        self.hwnd = 234
        self.marker = {}
        self.user = self.enterContext(patch.object(window, "user"))
        self.user.IsHungAppWindow.return_value = False
        self.user.GetWindowLongW.return_value = window.win.WS_CAPTION
        self.user.IsIconic.return_value = self.user.IsZoomed.return_value = False
        self.user.SetPropW.side_effect = self.set_marker
        self.user.GetPropW.side_effect = self.marker.get
        self.user.RemovePropW.side_effect = self.marker.pop
        self.enterContext(patch.object(window, "game_pid", return_value=os.getpid()))
        self.enterContext(patch.object(window, "window_pid", return_value=os.getpid()))
        self.enterContext(
            patch.object(window.win, "get_window_rect", return_value=(0, 0, 1600, 900))
        )
        self.size = self.enterContext(
            patch.object(window.win, "get_client_size", return_value=(1600, 900))
        )
        self.resize = self.enterContext(
            patch.object(window.win, "resize_client_area", side_effect=self.set_size)
        )

    def set_marker(self, hwnd, name, token):
        self.marker[hwnd] = token
        return True

    def set_size(self, *args, **kwargs):
        self.size.return_value = self.window.TARGET
        return True

    def test_first_snapshot_survives_either_release_order(self):
        for first in (0, 1):
            with self.subTest(first=first):
                self.user.SetWindowPlacement.reset_mock()
                self.resize.reset_mock()
                leases = [self.window.SharedLease(self.hwnd) for _ in range(2)]
                for lease in leases:
                    self.assertEqual(lease.acquire(), (1600, 900))
                self.resize.assert_called_once()
                self.assertEqual(leases[first].release(), 3)
                self.user.SetWindowPlacement.assert_not_called()
                self.size.return_value = (1600, 900)
                self.assertEqual(leases[1 - first].release(), 0)
                self.user.SetWindowPlacement.assert_called_once()
                self.assertNotIn(self.hwnd, self.marker)

    def test_same_pid_and_reused_handle_cannot_restore_to_replacement(self):
        old = self.window.SharedLease(self.hwnd)
        old.acquire()
        self.marker.clear()
        self.assertEqual(old.release(), 2)
        self.user.SetWindowLongW.assert_not_called()
        self.user.SetWindowPlacement.assert_not_called()
        self.user.SetWindowPos.assert_not_called()


if __name__ == "__main__":
    unittest.main()
