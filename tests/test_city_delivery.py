"""同城派送选单与停止条件。不连接控制器，也不读取游戏截图。"""

import sys
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


def load_delivery():
    # 与钱包任务的测试一样，隔离动作注册，避免切换 MaaFramework 的原生库。
    agent = Path(__file__).resolve().parents[1] / "agent"
    spec = spec_from_file_location("city_delivery", agent / "custom/action/city_delivery.py")
    module = module_from_spec(spec)
    stub = SimpleNamespace(AgentServer=SimpleNamespace(custom_action=lambda name: lambda cls: cls))
    name = "maa.agent.agent_server"
    previous = sys.modules.get(name)
    sys.modules[name] = stub
    try:
        with patch.object(sys, "path", [str(agent), *sys.path]):
            spec.loader.exec_module(module)
    finally:
        if previous is None:
            del sys.modules[name]
        else:
            sys.modules[name] = previous
    return module


delivery = load_delivery()


class CityDeliveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.marker = Path(temp.name) / "pending.json"
        pending = patch.object(delivery, "PENDING_FILE", self.marker)
        pending.start()
        self.addCleanup(pending.stop)
        log = patch.object(delivery, "logger")
        log.start()
        self.addCleanup(log.stop)
        self.ctx = Mock()
        self.ctx.tasker.stopping = False
        self.task = delivery.Delivery(self.ctx)
        self.task.act = Mock()
        self.img = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.frame = delivery.Frame(self.ctx, self.img)
        self.frame.read = Mock(return_value=[])

    def add_stars(self, y, count):
        for i in range(count):
            x = round(99 + 18.6 * i)
            self.img[y - 5 : y + 6, x - 5 : x + 6] = (0, 175, 245)

    def test_completed_row_does_not_hide_another_five_star_order(self):
        self.add_stars(166, 5)
        self.add_stars(243, 3)
        self.add_stars(320, 5)
        self.frame.read.return_value = [("已完成", (266, 176))]
        _, candidate = self.task.find_order(self.frame, set())
        self.assertEqual(candidate, (5, 320))
        self.task.act.assert_not_called()

    def test_green_completed_and_countdown_on_adjacent_rows(self):
        for y in (166, 243, 321):
            self.add_stars(y, 5)
        self.img[170:179, 254:285] = (128, 183, 23)
        self.img[247:256, 240:291] = (128, 183, 23)
        labels = [("8分钟57秒", (260, 253)), ("已完成", (268, 176))]
        self.frame.read.return_value = labels
        self.assertEqual(self.frame.row_status(166, labels), "已完成")
        self.assertEqual(self.frame.row_status(243, labels), "派遣中（倒计时）")
        self.assertEqual(self.frame.candidates(set()), [(5, 321)])
        self.frame.read.assert_called_once_with(202, 105, 300, 537)

    def test_green_status_rechecks_only_the_current_row_when_column_ocr_misses(self):
        self.img[518:527, 254:285] = (128, 183, 23)
        labels = [("30分钟42秒", (260, 446)), ("已完威", (268, 522))]
        self.frame.read.return_value = [("已完成", (268, 522))]
        self.assertEqual(self.frame.row_status(514, labels), "已完成")
        self.frame.read.assert_called_once_with(219, 500, 299, 537)

    def test_clipped_completion_text_requires_a_green_badge(self):
        self.img[170:179, 254:285] = (128, 183, 23)
        self.frame.read.return_value = [("完成", (268, 176))]
        self.assertEqual(self.frame.row_status(166, []), "已完成")
        self.assertIsNone(self.frame.row_status(243, [("完成", (268, 253))]))
        self.frame.read.return_value = [("7分钟4秒", (262, 176))]
        self.assertEqual(self.frame.row_status(166, []), "派遣中（倒计时）")

    def test_unreadable_green_badge_stays_skipped_without_claiming_a_countdown(self):
        self.add_stars(166, 5)
        self.add_stars(243, 3)
        self.img[170:179, 254:285] = (128, 183, 23)
        self.assertEqual(self.frame.row_status(166, []), "绿色状态（文字未识别）")
        self.assertEqual(self.frame.candidates(set()), [(3, 243)])

    def test_completed_detail_with_white_border_and_missing_list_label(self):
        self.add_stars(513, 5)
        self.img[474:513, 23:27] = 245
        self.frame.detail_stars = Mock(return_value=5)
        self.frame.text = Mock(return_value="已完成")
        _, sent = self.task.dispatch_best(self.frame)
        self.assertFalse(sent)
        self.task.act.assert_not_called()

    def test_tracking_is_not_enough_to_exclude_even_special_orders(self):
        self.frame.read.return_value = [("追踪", (1080, 625))]
        self.assertIsNone(self.frame.unavailable_reason())
        self.frame.read.return_value = [("特殊订单", (1025, 133)), ("追踪", (1080, 625))]
        self.assertIsNone(self.frame.unavailable_reason())
        self.assertEqual(self.frame.text(910, 580, 1260, 675), "特殊订单追踪")

    def test_top_fragment_never_validates_old_details(self):
        self.add_stars(127, 5)
        self.assertFalse(self.frame.detail_matches(127))
        self.assertEqual(self.frame.candidates(set()), [])
        with self.assertRaises(RuntimeError):
            self.task.send(self.frame, 5, 127)
        self.task.act.assert_not_called()

    def test_job_deadline_and_stop_do_not_wait_on_the_native_handle(self):
        job = Mock(done=False)
        self.task.controller.post_screencap.return_value = job
        with patch.object(delivery.time, "monotonic", side_effect=[0, 0, 0, 20]), self.assertRaises(TimeoutError):
            self.task.capture()
        job.wait.assert_not_called()
        self.ctx.tasker.stopping = True
        with self.assertRaises(delivery.Interrupted):
            self.task.wait_job(job)
        job.wait.assert_not_called()

    def test_progress_extends_deadline_but_not_indefinitely(self):
        with patch.object(delivery.time, "monotonic") as clock:
            clock.return_value = 0
            task = delivery.Delivery(self.ctx)
            clock.return_value = 290
            task.progress()
            clock.return_value = 310
            task.guard()
            clock.return_value = 600
            with self.assertRaises(TimeoutError):
                task.guard()

    def test_uncertain_submit_blocks_retry_until_management_confirms_both_fields(self):
        self.task.act = Mock()
        self.frame.button = Mock(return_value=(1066, 626))
        self.task.wait = Mock(side_effect=TimeoutError)
        with self.assertRaises(TimeoutError):
            self.task.submit(self.frame, "拍卖物派送", "小马", Mock())
        self.task.act.assert_called_once()
        retry = delivery.Delivery(self.ctx)
        retry.act = Mock()
        with self.assertRaises(RuntimeError):
            retry.submit(self.frame, "拍卖物派送", "小马", Mock())
        with self.assertRaises(RuntimeError):
            retry.dispatch()
        retry.act.assert_not_called()
        self.frame.manage_title = Mock(return_value=True)
        self.frame.read.return_value = [("小马", (216, 280)), ("拍卖物派送", (484, 340))]
        self.assertFalse(retry.reconcile(self.frame))
        self.assertTrue(self.marker.exists())
        self.frame.read.return_value = [("小马", (216, 280)), ("拍卖物派送", (484, 230))]
        self.assertTrue(retry.reconcile(self.frame))
        self.assertFalse(self.marker.exists())

    def test_definitive_rejection_releases_pending_marker(self):
        self.frame.button = Mock(return_value=(1066, 626))
        self.task.wait = Mock(side_effect=delivery.Done("full"))
        with self.assertRaisesRegex(delivery.Done, "full"):
            self.task.submit(self.frame, "拍卖物派送", "小马", Mock())
        self.assertFalse(self.marker.exists())

    def test_countdown_filters_busy_rows_without_hiding_the_next_order(self):
        for y in (166, 243, 321, 398):
            self.add_stars(y, 5)
        self.frame.read.return_value = [("1小时23分钟", (262, 176)), ("53分钟52秒", (260, 253))]
        # 第三行的倒计时漏识别，保留其青绿色字迹。最后一行是可派单。
        self.img[325:335:2, 233:291:2] = (128, 183, 23)
        self.assertEqual(self.frame.candidates(set()), [(5, 398)])

    def test_same_stars_must_wait_for_the_matching_detail(self):
        self.frame.text = Mock(side_effect=["拍卖物派送", "帮派补给品派送", "拍卖物派送", "拍卖物派送"])
        self.assertFalse(self.frame.detail_matches(231))
        self.assertTrue(self.frame.detail_matches(231))

    def test_timer_appearing_after_scan_advances_to_next_ranked_order(self):
        self.add_stars(166, 4)
        self.add_stars(243, 3)
        ranked = {(4, 0): None, (3, 1): None}
        self.frame.read.return_value = [("1小时23分钟", (262, 176))]
        _, candidate = self.task.find_order(self.frame, set(), ranked)
        self.assertEqual(candidate, (3, 243))
        self.task.act.assert_not_called()

    def test_first_delivery_notice_is_local_to_one_order(self):
        for text in (
            "该订单需要完成一次配送后才能派遣",
            "该订单需先亲自完成1次派送后才可派遣司机",
            "无法派遣，请先完成一次配送后再派遣",
            "完成首次派送后解锁司机派遣功能",
            "首次配送需由你亲自完成",
            "您尚未完成过该订单，无法派遣司机",
            "请先自行派送１次",
        ):
            with self.subTest(text=text):
                self.frame.text = Mock(return_value=text)
                self.frame.check_notice()
                self.assertTrue(self.frame.needs_first_delivery)
        self.frame.text = Mock(return_value="已完成一次配送")
        self.frame.check_notice()
        self.assertFalse(self.frame.needs_first_delivery)
        self.assertFalse(delivery.first_delivery_required("派遣司机已完成一次配送"))
        self.assertFalse(delivery.first_delivery_required("首次配送奖励已领取"))
        self.assertFalse(delivery.first_delivery_required("亲自派送 派遣司机"))
        self.frame.text = Mock(return_value="无法派遣")
        with self.assertRaisesRegex(delivery.Done, "unavailable"):
            self.frame.check_notice()

    def test_rejected_order_does_not_end_the_batch(self):
        self.add_stars(166, 5)
        self.add_stars(243, 4)
        self.task.select_order = Mock(side_effect=[delivery.FirstDeliveryRequired(), (self.frame, None)])
        self.task.after_rejection = Mock(return_value=self.frame)
        self.task.send = Mock()
        _, sent = self.task.dispatch_best(self.frame)
        self.assertTrue(sent)
        self.task.send.assert_called_once_with(self.frame, 4, 243)
        self.assertIn((5, 0), self.task.tracking)

    def test_uncertain_tab_does_not_consume_refresh(self):
        self.task.tab_unconfirmed = True
        with self.assertRaisesRegex(delivery.Done, "unavailable"):
            self.task.refresh(self.frame)
        self.task.act.assert_not_called()

    def test_grey_plus_and_bright_portrait_with_dark_corners(self):
        slot = self.img[99:128, -85:-56]
        slot[:] = 35
        slot[13:16, 4:25] = 130
        slot[4:25, 13:16] = 130
        self.assertTrue(self.frame.has_plus())
        # 复现闪银头像的亮十字和暗角，几何形状不变，仅改变颜色。
        slot[13:16, 4:25] = (127, 186, 250)
        slot[4:25, 13:16] = (127, 186, 250)
        self.assertFalse(self.frame.has_plus())

    def test_preview_white_letters_must_match_the_full_driver_name(self):
        self.frame.text = Mock(return_value="小吗")
        self.img[145:175, 515:641] = 217
        self.img[152:165, 522:552] = 255
        item = SimpleNamespace(text="小马", score=0.999)
        self.ctx.run_recognition.return_value = SimpleNamespace(filtered_results=[item])
        self.assertTrue(self.frame.driver_name_matches("小马"))
        self.assertFalse(self.frame.driver_name_matches("小明"))
        item.score = 0.68
        self.assertFalse(self.frame.driver_name_matches("小马"))
        self.assertFalse(self.frame.driver_name_matches(""))

    def test_preview_without_letters_does_not_confirm_a_driver(self):
        self.frame.text = Mock(return_value="")
        self.assertFalse(self.frame.driver_name_matches("小马"))
        self.ctx.run_recognition.assert_not_called()

    def test_tracking_follows_row_shift_but_not_another_order_with_the_same_stars(self):
        self.add_stars(166, 5)
        self.add_stars(243, 5)
        self.img[153:167, 46:78] = (80, 120, 200)
        self.img[230:244, 46:78] = (80, 120, 200)
        self.frame.row_title = Mock(return_value="拍卖物派送")
        self.task.tracking[(5, 1)] = self.frame.identity(243)
        self.task.order_sent(0)
        self.assertEqual(self.task.find_order(self.frame, set())[1], (5, 243))
        self.frame.row_title.return_value = "高价值物品派送"
        self.assertEqual(self.task.find_order(self.frame, set())[1], (5, 166))
        self.frame.row_title.return_value = "拍卖物派送"
        self.img[153:167, 46:78] = (210, 60, 30)
        self.assertEqual(self.task.find_order(self.frame, set())[1], (5, 166))
        self.task.act.assert_not_called()

    def test_rejected_four_star_does_not_trigger_another_full_scan(self):
        self.add_stars(166, 3)
        self.add_stars(243, 4)
        self.img[120:326, 303:309] = 155
        bottom = delivery.Frame(self.ctx, np.zeros_like(self.img))
        bottom.img[324:530, 303:309] = 155
        bottom.read = Mock(return_value=[])
        self.task.scroll = Mock(side_effect=[bottom, self.frame])
        ranked = {}
        f, first = self.task.find_order(self.frame, set(), ranked)
        self.assertEqual(first, (4, 243))
        _, second = self.task.find_order(f, {f.order_key(*first)}, ranked)
        self.assertEqual(second, (3, 166))
        self.assertEqual(self.task.scroll.call_count, 2)

    def test_free_refresh_clears_tracking_only_after_confirmation(self):
        self.task.tracking[(5, 0)] = self.frame.identity(166)
        self.task.last_refresh = float("inf")
        self.img[565:578, 53:97] = 220
        self.frame.read.return_value = [("刷新：1/1", (166, 573))]
        self.frame.board = Mock(return_value=True)
        self.frame.is_empty = Mock(return_value=True)
        self.task.capture = Mock(return_value=self.frame)
        with patch.object(delivery, "PrintT"), patch.object(delivery.time, "sleep"), patch.object(
            delivery.time, "monotonic", side_effect=[0, 1, 2, 13]
        ), self.assertRaises(TimeoutError):
            self.task.refresh(self.frame)
        self.assertIn((5, 0), self.task.tracking)
        self.task.last_refresh = float("inf")
        self.frame.text = Mock(side_effect=["刷新：1/1", "刷新：1/1", "刷新：0/1", "刷新：0/1"])
        self.task.capture.reset_mock()
        with patch.object(delivery, "PrintT"), patch.object(delivery.time, "sleep"):
            self.task.refresh(self.frame)
        self.assertEqual(self.task.capture.call_count, 3)
        self.assertFalse(self.task.tracking)

    def test_scrollbar_remains_detectable_after_dimming(self):
        self.img[270:476, 303:309] = 155
        self.assertEqual(delivery.thumb(self.img), (306, 270, 206))
        self.assertFalse(delivery.thumb_obscured(self.img))

    def test_activity_banner_splits_thumb_after_settlement(self):
        self.img[120:326, 303:309] = 155
        self.img[150:206] = 35
        self.assertTrue(delivery.thumb_obscured(self.img))
        self.assertIsNone(delivery.thumb(self.img))
        self.img[150:206, 303:309] = 155
        self.assertFalse(delivery.thumb_obscured(self.img))
        self.assertEqual(delivery.thumb(self.img), (306, 120, 206))

    def test_missing_thumb_is_not_a_clipped_thumb(self):
        self.assertFalse(delivery.thumb_obscured(self.img))
        self.img[120:150, 303:309] = 155
        self.assertTrue(delivery.thumb_obscured(self.img))

    def test_no_scroll_before_the_whole_thumb_is_stable(self):
        self.add_stars(243, 3)
        self.frame.order_complete = Mock(return_value=None)
        self.frame.board = Mock(return_value=True)
        clipped = self.frame
        clipped.img[120:150, 303:309] = 155
        clean = delivery.Frame(self.ctx, self.img.copy())
        clean.read = Mock(return_value=[])
        clean.order_complete = Mock(return_value=None)
        clean.board = Mock(return_value=True)
        clean.img[120:326, 303:309] = 155
        self.task.capture = Mock(side_effect=[clipped, clipped, clean, clean])
        self.task.dispatch_best = Mock(side_effect=delivery.Done("full"))
        with patch.object(delivery.time, "sleep"), self.assertRaisesRegex(delivery.Done, "full"):
            self.task.dispatch()
        self.task.dispatch_best.assert_called_once_with(clean)
        self.assertEqual(self.task.capture.call_count, 4)
        self.task.act.assert_not_called()

    def test_full_notice_precedes_any_click(self):
        self.frame.text = Mock(return_value="同时派遣数量已达上限")
        with self.assertRaisesRegex(delivery.Done, "full"):
            self.frame.check_notice()
        self.task.act.assert_not_called()

    def test_only_unavailable_orders_use_one_free_refresh(self):
        self.add_stars(513, 5)
        self.img[565:578, 53:97] = 220
        self.frame.read.return_value = [("已完成", (266, 523))]
        self.frame.order_complete = Mock(return_value=None)
        self.frame.board = Mock(return_value=True)
        self.frame.active_tab = Mock(return_value=True)
        self.frame.find = Mock(return_value=(166, 573))
        self.frame.text = Mock(side_effect=["刷新：1/1", "刷新：0/1", "刷新：0/1", "刷新：0/1"])
        self.task.capture = Mock(return_value=self.frame)
        with patch.object(delivery, "PrintT"), patch.object(delivery.time, "sleep"), self.assertRaisesRegex(
            delivery.Done, "empty"
        ):
            self.task.dispatch()
        self.assertEqual(self.task.capture.call_count, 6)
        self.task.act.assert_called_once_with(self.frame, (166, 573))

    def test_unchanged_refresh_count_does_not_spend_again(self):
        self.img[565:578, 53:97] = 220
        self.frame.text = Mock(return_value="刷新：1/1")
        self.task.last_refresh = 1
        with self.assertRaisesRegex(RuntimeError, "counter"):
            self.task.refresh(self.frame)
        self.task.act.assert_not_called()

    def test_stop_before_input(self):
        self.ctx.tasker.stopping = True
        with self.assertRaises(delivery.Interrupted):
            delivery.Delivery(self.ctx).act(self.frame, (166, 573))
        self.ctx.tasker.controller.post_click.assert_not_called()


if __name__ == "__main__":
    unittest.main()
