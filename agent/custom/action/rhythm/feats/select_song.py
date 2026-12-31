import json
import logging
import random
import time
from typing import Any

import cv2

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context

from utils.maafocus import PrintT

from ..utils.config import load_rhythm_config
from ..utils.presence import (
    STATE_SONG_SELECT,
    SceneGate,
)
from ..utils.song_selector import SongSelector

logger = logging.getLogger(__name__)

# Android 选曲列表标定区域（1280x720）：X 90..600、Y 125..600；
# 每次滑动在区域范围内随机起点和落点，且 |ΔY| >= 200。
_ANDROID_SCROLL_X_RANGE = (90, 600)
_ANDROID_SCROLL_Y_RANGE = (125, 600)
_ANDROID_SCROLL_MIN_DY = 200


def _scroll_song_list(controller, sd: int) -> None:
    """在标定列表区域内随机起落滑动一次；sd<0 上滑翻下方，sd>0 下滑翻上方。"""
    if sd == 0:
        return
    x_low, x_high = _ANDROID_SCROLL_X_RANGE
    y_low, y_high = _ANDROID_SCROLL_Y_RANGE
    min_dy = _ANDROID_SCROLL_MIN_DY
    x1 = random.randint(x_low, x_high)
    x2 = random.randint(x_low, x_high)
    if sd < 0:
        y1 = random.randint(y_low + min_dy, y_high)
        y2 = random.randint(y_low, y1 - min_dy)
    else:
        y1 = random.randint(y_low, y_high - min_dy)
        y2 = random.randint(y1 + min_dy, y_high)
    duration = random.randint(220, 320)
    controller.post_swipe(x1, y1, x2, y2, duration=duration).wait()
    logger.debug(
        "rhythm select song scroll: (%d,%d)->(%d,%d) duration=%d",
        x1,
        y1,
        x2,
        y2,
        duration,
    )
    time.sleep(0.15)


@AgentServer.custom_action("auto_rhythm_select_song")
class AutoRhythmSelectSong(CustomAction):
    def run(
        self, context: Context, argv: CustomAction.RunArg
    ) -> CustomAction.RunResult:
        controller = context.tasker.controller
        cfg = load_rhythm_config()

        params: dict[str, Any] = {}
        if argv.custom_action_param:
            try:
                params = json.loads(argv.custom_action_param)
            except Exception:
                pass

        auto_select = params.get("auto_select", False)
        if auto_select:
            cfg.setdefault("song_select", {})["auto_select"] = True

        song_selector = SongSelector(cfg)
        if not song_selector.enabled:
            PrintT(context, "rhythm.auto_select_disabled")
            return CustomAction.RunResult(success=True)

        PrintT(context, "rhythm.selecting")

        scene_gate = SceneGate(cfg)
        target_fps = int(cfg.get("run", {}).get("target_fps", 60))
        frame_interval = 1.0 / max(1, target_fps)

        max_wait_frames = target_fps * 60
        wait_count = 0

        while wait_count < max_wait_frames:
            if context.tasker.stopping:
                PrintT(context, "rhythm.stopped_while_selecting")
                return CustomAction.RunResult(success=False)

            controller.post_screencap().wait()
            frame = controller.cached_image
            if frame is None or frame.size == 0:
                time.sleep(0.1)
                continue

            if len(frame.shape) == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            state, _ = scene_gate.step(context, frame)

            if state == STATE_SONG_SELECT:
                scroll_fn = lambda _sx, _sy, sd: _scroll_song_list(controller, sd)
                sel_info = song_selector.step(
                    context, frame, controller, scroll_func=scroll_fn
                )
                sel_state = sel_info.get("state", "")
                if sel_state == "done":
                    PrintT(context, "rhythm.select_done")
                    return CustomAction.RunResult(success=True)
                elif sel_state == "failed":
                    logger.warning("自动选歌失败")
                    return CustomAction.RunResult(success=False)

            wait_count += 1
            time.sleep(frame_interval)

        logger.warning("选歌超时")
        return CustomAction.RunResult(success=False)
