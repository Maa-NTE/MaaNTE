import sys
import time

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context

from utils.logger import logger
from utils.maafocus import PrintT

from ..Common.utils import click_rect_random, wait_tap_interval


def _screencap(controller):
    controller.post_screencap().wait()
    return controller.cached_image


def _box_rect(box):
    """兼容 MaaFW 返回 Rect(x,y,w,h) 或 [x,y,w,h] 两种识别框。"""
    if box is None:
        return None
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        return [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
    if all(hasattr(box, key) for key in ("x", "y", "w", "h")):
        return [int(box.x), int(box.y), int(box.w), int(box.h)]
    return None


def _click_box(controller, box):
    rect = _box_rect(box)
    if rect is None:
        raise ValueError("invalid recognition box: %r" % (box,))
    x = rect[0] + rect[2] // 2
    y = rect[1] + rect[3] // 2
    wait_tap_interval(x, y)
    controller.post_touch_move(x, y).wait()
    controller.post_touch_down(x, y).wait()
    time.sleep(0.05)
    controller.post_touch_up().wait()
    time.sleep(0.05)


def _wait_recognition(context, node_name, timeout=2.0, interval=0.3):
    """等待识别节点命中（弹窗动画可能晚于固定 sleep）。"""
    deadline = time.monotonic() + timeout
    last_result = None
    while True:
        last_result = context.run_recognition(
            node_name, _screencap(context.tasker.controller)
        )
        if last_result and last_result.hit:
            return last_result
        if time.monotonic() >= deadline:
            return last_result
        time.sleep(interval)


def _dismiss_income_popup(controller):
    """关闭获得物品弹窗：在弹窗下方空白安全区内随机点击，不点固定单点。"""
    click_rect_random(controller, [560, 560, 160, 60], scale=1.0)


@AgentServer.custom_action("bidking_collect_income")
class BidKingCollectIncome(CustomAction):
    """领取即刻落槌大厅的展览柜收益。

    只在 Android 执行；Windows 直接返回成功，保持原任务行为。
    """

    def run(self, context: Context, _argv) -> CustomAction.RunResult:
        if sys.platform != "android":
            return CustomAction.RunResult(success=True)

        PrintT(context, "bidking.income_check")

        button = context.run_recognition(
            "BidKingIncomeButton", _screencap(context.tasker.controller)
        )
        if not (button and button.hit and button.box):
            logger.debug("bidking_collect_income: 当前没有可领取收益，跳过")
            PrintT(context, "bidking.income_none")
            return CustomAction.RunResult(success=True)

        PrintT(context, "bidking.income_open")
        _click_box(context.tasker.controller, button.box)
        time.sleep(1.0)

        claim = _wait_recognition(context, "BidKingIncomeClaimButton", timeout=2.5)
        if claim and claim.hit and claim.box:
            PrintT(context, "bidking.income_claim")
            _click_box(context.tasker.controller, claim.box)
            time.sleep(1.0)
        else:
            logger.warning("bidking_collect_income: 已点前往领取但未识别到领取按钮")

        popup = _wait_recognition(context, "BidKingIncomePopup", timeout=2.5)
        if popup and popup.hit:
            PrintT(context, "bidking.income_popup")
            # 与 SceneClickBlankToExit 一致：在弹窗下方空白安全区随机点击关闭获得物品弹窗
            _dismiss_income_popup(context.tasker.controller)
            time.sleep(1.0)
        else:
            logger.debug("bidking_collect_income: 未识别到获得物品弹窗（可能无需关闭）")

        PrintT(context, "bidking.income_done")
        return CustomAction.RunResult(success=True)