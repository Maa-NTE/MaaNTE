import json
import random
import sys
import time

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from utils.logger import logger

from ..Common.utils import click_rect_random

_TOP_RESET_COUNT = 1
_MAX_SCROLL_COUNT = 3
_SWIPE_DURATION_MS = 500
_SWIPE_DELAY_SEC = 0.1
# 起落横坐标在原来最左/最右 40..160 之间随机；抬手的纵向距离可随机更长
_SWIPE_X_MIN = 40.0
_SWIPE_X_MAX = 160.0
_TOP_SWIPE_Y = 170.0
_TOP_SWIPE_END_Y_MIN = 470.0
_TOP_SWIPE_END_Y_MAX = 590.0
_NEXT_SWIPE_Y = 470.0
_NEXT_SWIPE_END_Y_MIN = 50.0
_NEXT_SWIPE_END_Y_MAX = 170.0


def _screencap(controller):
    job = controller.post_screencap()
    job.wait()
    return controller.cached_image


def _box_to_rect(box):
    if isinstance(box, (list, tuple)):
        return list(box)
    return [box.x, box.y, box.w, box.h]


def _swipe(controller, begin, end):
    controller.post_swipe(
        int(round(begin[0])),
        int(round(begin[1])),
        int(round(end[0])),
        int(round(end[1])),
        duration=_SWIPE_DURATION_MS,
    ).wait()
    time.sleep(_SWIPE_DELAY_SEC)


def _swipe_top(controller) -> None:
    begin = (
        random.uniform(_SWIPE_X_MIN, _SWIPE_X_MAX),
        _TOP_SWIPE_Y,
    )
    end = (
        random.uniform(_SWIPE_X_MIN, _SWIPE_X_MAX),
        random.uniform(_TOP_SWIPE_END_Y_MIN, _TOP_SWIPE_END_Y_MAX),
    )
    _swipe(controller, begin, end)


def _swipe_next(controller) -> None:
    begin = (
        random.uniform(_SWIPE_X_MIN, _SWIPE_X_MAX),
        _NEXT_SWIPE_Y,
    )
    end = (
        random.uniform(_SWIPE_X_MIN, _SWIPE_X_MAX),
        random.uniform(_NEXT_SWIPE_END_Y_MIN, _NEXT_SWIPE_END_Y_MAX),
    )
    _swipe(controller, begin, end)


def _parse_target(custom_action_param) -> str | None:
    if not custom_action_param:
        return None

    if isinstance(custom_action_param, str):
        try:
            params = json.loads(custom_action_param)
        except json.JSONDecodeError:
            return custom_action_param.strip() or None

        if isinstance(params, str):
            return params.strip() or None
        if isinstance(params, dict):
            target = params.get("target")
            if isinstance(target, str):
                return target.strip() or None
        return None

    if isinstance(custom_action_param, dict):
        target = custom_action_param.get("target")
        if isinstance(target, str):
            return target.strip() or None

    return None


@AgentServer.custom_action("furniture_choose_property")
class FurnitureChooseProperty(CustomAction):
    def run(
        self, context: Context, argv: CustomAction.RunArg
    ) -> CustomAction.RunResult:
        target = _parse_target(getattr(argv, "custom_action_param", None))
        if not target:
            logger.warning("furniture_choose_property missing target: %s", argv)
            return CustomAction.RunResult(success=False)

        # 先识别当前屏：命中直接点击返回，不滑动
        if context.tasker.stopping:
            return CustomAction.RunResult(success=False)
        image = _screencap(context.tasker.controller)
        result = context.run_recognition(target, image)
        if result and result.hit and result.box is not None:
            rect = _box_to_rect(result.box)
            logger.debug(
                "furniture_choose_property target found on current screen: %s rect=%s",
                target,
                rect,
            )
            # 走统一触摸层：TAP_CONTACT + 点击限速 + 识别框中心安全区随机
            click_rect_random(context.tasker.controller, rect, scale=0.5)
            return CustomAction.RunResult(success=True)

        # 当前屏未命中时才回顶重置（保留原随机起落/范围/速度）
        for _ in range(_TOP_RESET_COUNT):
            if context.tasker.stopping:
                return CustomAction.RunResult(success=False)
            _swipe_top(context.tasker.controller)

        for scroll_index in range(_MAX_SCROLL_COUNT + 1):
            if context.tasker.stopping:
                return CustomAction.RunResult(success=False)

            image = _screencap(context.tasker.controller)
            result = context.run_recognition(target, image)
            if result and result.hit and result.box is not None:
                rect = _box_to_rect(result.box)
                logger.debug(
                    "furniture_choose_property target found: %s rect=%s",
                    target,
                    rect,
                )
                # 走统一触摸层：TAP_CONTACT + 点击限速 + 识别框中心安全区随机
                click_rect_random(context.tasker.controller, rect, scale=0.5)
                return CustomAction.RunResult(success=True)

            if scroll_index >= _MAX_SCROLL_COUNT:
                break

            logger.debug(
                "furniture_choose_property target not found, scroll next: %s step=%d",
                target,
                scroll_index + 1,
            )
            _swipe_next(context.tasker.controller)

        logger.warning("furniture_choose_property target not found: %s", target)
        if sys.platform == "android":
            # 手机端部分房产未解锁/不在房产列表中，而家具任务默认勾选全部 6 套。
            # 仅当当前仍停留在房产列表界面时才按「该房产不在列表」跳过，
            # 避免把界面异常或滑动失败当成未解锁房产静默吞掉。
            try:
                list_state = context.run_recognition(
                    "FurnitureChooseApartments", _screencap(context.tasker.controller)
                )
            except Exception as exc:
                logger.warning(
                    "furniture_choose_property: property list check failed: %s", exc
                )
                list_state = None
            if list_state and list_state.hit:
                logger.warning(
                    "furniture_choose_property: Android skip absent property %s "
                    "(may be locked or not listed); keep furniture loop running",
                    target,
                )
                return CustomAction.RunResult(success=True)
            logger.warning(
                "furniture_choose_property: Android property list screen not detected; "
                "treating as failure"
            )
        return CustomAction.RunResult(success=False)
