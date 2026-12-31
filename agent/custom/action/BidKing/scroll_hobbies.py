import random
import sys
import time

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context

from utils.logger import logger


@AgentServer.custom_action("bidking_scroll_hobbies")
class BidKingScrollHobbies(CustomAction):
    """都市闲趣菜单随机滑动翻页。

    活动区域：X 191..1079、Y 211..609。每次调用做一次随机滑动，直到
    pipeline 的 OCR 节点看到「即刻落槌」：

    - 区域内随机起点、随机时长，纵向随机移动并附带小范围横向移动；
    - 拖动结束后按住随机时间（<=0.25s，防止滑动加速度）再抬手；
    - 下一次起点为上一 X 附近 + 区域内随机 Y；
    - 同一方向累计 Y 移动超过 600 时，下一次 Y 方向取反。

    不用 ``post_swipe``：它只发 down/up 两个点，游戏会把它当成点击；
    这里用多次 ``post_touch_move`` 画出拖动轨迹。
    """

    AREA_X1 = 191
    AREA_X2 = 1079
    AREA_Y1 = 211
    AREA_Y2 = 609
    MAX_CUM_Y = 600
    MIN_DIST = 200
    MAX_DIST = 360
    HOLD_MAX = 0.25
    RESET_GAP = 20.0

    _direction = -1  # -1: finger moves up (scroll list down), +1: finger moves down
    _cum_y = 0
    _last_x = None
    _last_call = 0.0

    def run(self, context: Context, _argv) -> CustomAction.RunResult:
        if sys.platform != "android":
            return CustomAction.RunResult(success=True)
        controller = context.tasker.controller
        now = time.monotonic()
        cls = type(self)
        if cls._last_x is None or now - cls._last_call > cls.RESET_GAP:
            cls._direction = -1
            cls._cum_y = 0
            cls._last_x = random.uniform(cls.AREA_X1 + 20, cls.AREA_X2 - 20)
        cls._last_call = now

        try:
            direction = cls._direction
            dist = random.uniform(cls.MIN_DIST, cls.MAX_DIST)
            dist = min(dist, (cls.AREA_Y2 - cls.AREA_Y1) - 10)
            if direction < 0:
                y0 = random.uniform(cls.AREA_Y1 + dist, cls.AREA_Y2)
                y1 = y0 - dist
            else:
                y0 = random.uniform(cls.AREA_Y1, cls.AREA_Y2 - dist)
                y1 = y0 + dist
            x0 = cls._last_x + random.uniform(-60.0, 60.0)
            x0 = min(cls.AREA_X2 - 20, max(cls.AREA_X1 + 20, x0))
            x1 = x0 + random.uniform(-25.0, 25.0)
            x1 = min(cls.AREA_X2 - 10, max(cls.AREA_X1 + 10, x1))

            duration = random.uniform(0.35, 0.75)
            steps = random.randint(14, 22)
            controller.post_touch_down(int(round(x0)), int(round(y0)), 0).wait()
            time.sleep(random.uniform(0.03, 0.08))
            for i in range(1, steps + 1):
                t = i / steps
                x = x0 + (x1 - x0) * t
                y = y0 + (y1 - y0) * t
                controller.post_touch_move(int(round(x)), int(round(y)), 0).wait()
                time.sleep(duration / steps)
            # Hold briefly before lifting to avoid fling/acceleration.
            time.sleep(random.uniform(0.05, cls.HOLD_MAX))
            controller.post_touch_up(0).wait()
            time.sleep(0.4)

            cls._last_x = x1
            cls._cum_y += int(round(y1 - y0))
            if abs(cls._cum_y) > cls.MAX_CUM_Y:
                cls._direction = -cls._direction
                cls._cum_y = 0
            logger.info(
                "bidking_scroll_hobbies: (%.0f,%.0f)->(%.0f,%.0f) dur=%.2fs dir=%+d cum=%d",
                x0, y0, x1, y1, duration, direction, cls._cum_y,
            )
        except Exception as exc:  # noqa: BLE001 - report and fail the action
            logger.warning("bidking_scroll_hobbies: %s", exc)
            return CustomAction.RunResult(success=False)
        return CustomAction.RunResult(success=True)
