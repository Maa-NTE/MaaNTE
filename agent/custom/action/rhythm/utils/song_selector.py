from __future__ import annotations

import logging
import time
from typing import Any, Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 单方向连续滑动达到该次数仍未见目标时按“到边界”处理并反向，避免只朝一个方向空滑
_MAX_SCROLLS_PER_DIRECTION = 12

_SEL_IDLE = "idle"
_SEL_CLICKING_START = "clicking_start"
_SEL_SEARCHING = "searching"
_SEL_SCROLLING = "scrolling"
_SEL_CLICKING_SONG = "clicking_song"
_SEL_DONE = "done"
_SEL_FAILED = "failed"

_START_BUTTON_NODE = "RhythmSceneStartButton"
_FIND_SONG_NODE = "RhythmSceneFindSong"


class SongSelector:

    def __init__(self, cfg: dict[str, Any]) -> None:
        sc = cfg.get("song_select") or {}
        self._song_select_enabled = bool(sc.get("enabled", False))
        self._auto_select = bool(sc.get("auto_select", False))
        song_list_roi_list = sc.get("song_list_roi", [47, 117, 550, 510])
        if isinstance(song_list_roi_list, list) and len(song_list_roi_list) == 4:
            self._song_list_roi = [int(v) for v in song_list_roi_list]
        else:
            self._song_list_roi = [47, 117, 550, 510]
        self._scroll_area_x_frac = float(sc.get("scroll_area_x_frac", 0.25))
        self._scroll_area_y_frac = float(sc.get("scroll_area_y_frac", 0.50))
        self._scroll_delta = int(sc.get("scroll_delta", -3))
        self._max_scroll_attempts = max(1, int(sc.get("max_scroll_attempts", 30)))
        self._match_threshold = float(sc.get("match_threshold", 0.75))
        self._click_delay = float(sc.get("click_delay_sec", 0.5))
        self._start_delay = float(sc.get("start_delay_sec", 0.8))
        self._start_match_threshold = float(sc.get("start_match_threshold", 0.75))
        self._max_start_retries = max(1, int(sc.get("max_start_retries", 5)))
        self._scroll_settle_delay = float(sc.get("scroll_settle_delay_sec", 0.4))
        self._click_reverify_threshold = float(sc.get("click_reverify_threshold", 0.70))
        self._max_click_reverify_retries = max(1, int(sc.get("max_click_reverify_retries", 2)))

        self._state: str = _SEL_IDLE
        self._scroll_attempts: int = 0
        self._last_action_time: float = 0.0
        self._match_loc: tuple[int, int] | None = None
        self._start_retry_count: int = 0
        self._consecutive_down_fails: int = 0
        self._one_time_ds: int | None = None
        self._post_scroll_time: float = 0.0
        self._click_reverify_retries: int = 0
        self._scroll_direction: int = self._scroll_delta if self._scroll_delta != 0 else -1
        self._pre_scroll_edges: Any | None = None
        self._last_boundary_check_attempt: int = 0
        self._boundary_hits: int = 0
        self._scrolls_in_direction: int = 0

        if self._auto_select:
            logger.info("自动选曲启用，将匹配 pipeline 默认歌曲")

        self._song_select_enabled = True

    @property
    def enabled(self) -> bool:
        return self._song_select_enabled

    def select_song(self, name: str) -> bool:
        self._song_select_enabled = True
        self.reset()
        return True

    def reset(self) -> None:
        self._state = _SEL_IDLE
        self._scroll_attempts = 0
        self._last_action_time = 0.0
        self._match_loc = None
        self._start_retry_count = 0
        self._consecutive_down_fails = 0
        self._one_time_ds = None
        self._post_scroll_time = 0.0
        self._click_reverify_retries = 0
        self._scroll_direction = self._scroll_delta if self._scroll_delta != 0 else -1
        self._pre_scroll_edges = None
        self._last_boundary_check_attempt = 0
        self._boundary_hits = 0
        self._scrolls_in_direction = 0

    @property
    def state(self) -> str:
        return self._state

    @staticmethod
    def _box_center(box) -> tuple[int, int]:
        return box.x + box.w // 2, box.y + box.h // 2

    def _find_song(self, context, frame, threshold) -> tuple[int, int] | None:
        result = context.run_recognition(_FIND_SONG_NODE, frame)
        if result and result.hit and result.box:
            return self._box_center(result.box)
        return None

    def _list_edges(self, frame):
        """取选曲列表 ROI 的边缘图，用于判断滑动后列表是否有位移。"""
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        try:
            x, y, w, h = self._song_list_roi
            frame_h, frame_w = frame.shape[:2]
            x1 = max(0, min(int(frame_w), int(x)))
            y1 = max(0, min(int(frame_h), int(y)))
            x2 = max(x1, min(int(frame_w), int(x + w)))
            y2 = max(y1, min(int(frame_h), int(y + h)))
            if x2 - x1 < 8 or y2 - y1 < 8:
                return None
            roi = frame[y1:y2, x1:x2]
            if roi.ndim == 3:
                if roi.shape[2] == 4:
                    roi = cv2.cvtColor(roi, cv2.COLOR_BGRA2BGR)
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            else:
                gray = roi
            small = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
            return cv2.Canny(small, 40, 120).astype("float32")
        except Exception as exc:
            logger.debug("选曲列表边缘提取失败: %s", exc)
            return None

    def _scroll_reached_boundary(self, frame) -> bool:
        """对比滑动前后列表 ROI 边缘图，几乎无变化认为已经到顶/到底。"""
        if self._scrolls_in_direction >= _MAX_SCROLLS_PER_DIRECTION:
            return True
        current = self._list_edges(frame)
        previous = self._pre_scroll_edges
        if current is None or previous is None or current.shape != previous.shape:
            return False
        diff = float(np.mean(np.abs(current - previous)))
        logger.debug("选曲列表滑动后边缘差: %.3f", diff)
        return diff < 2.0

    def _find_start(self, context, frame, threshold) -> tuple[int, int] | None:
        result = context.run_recognition(
            _START_BUTTON_NODE, frame,
            pipeline_override={
                _START_BUTTON_NODE: {
                    "recognition": {"param": {"threshold": threshold}}
                }
            },
        )
        if result and result.hit and result.box:
            return self._box_center(result.box)
        return None

    def step(
        self,
        context,
        frame,
        controller: Any,
        scroll_func: Callable[[int, int, int], None] | None = None,
    ) -> dict[str, Any]:
        now = time.perf_counter()

        if self._state == _SEL_IDLE:
            self._start_retry_count = 0
            self._last_action_time = time.perf_counter()
            self._state = _SEL_SEARCHING
            self._scroll_attempts = 0

        if self._state == _SEL_SEARCHING:
            if self._scroll_attempts > 0 and now - self._post_scroll_time < self._scroll_settle_delay:
                return {"state": self._state, "action": "settling", "scroll_attempts": self._scroll_attempts}
            match = self._find_song(context, frame, self._match_threshold)
            if match is not None:
                self._match_loc = match
                self._consecutive_down_fails = 0
                self._one_time_ds = None
                self._pre_scroll_edges = None
                self._boundary_hits = 0
                self._click_reverify_retries = 0
                self._state = _SEL_CLICKING_SONG
                return {"state": self._state, "scroll_attempts": self._scroll_attempts}

            # 当前屏未找到：检查上一次随机滑动是否已经到顶/到底。
            # 到边界后反向扫一遍；两个方向都到过边界仍未找到才判定失败，避免只朝一个方向空滑。
            if (
                self._scroll_attempts > 0
                and self._scroll_attempts > self._last_boundary_check_attempt
            ):
                self._last_boundary_check_attempt = self._scroll_attempts
                if self._scroll_reached_boundary(frame):
                    self._boundary_hits += 1
                    logger.debug(
                        "选曲列表到达边界: hits=%d attempt=%d direction=%+d",
                        self._boundary_hits,
                        self._scroll_attempts,
                        self._scroll_direction,
                    )
                    if self._boundary_hits >= 2:
                        self._state = _SEL_FAILED
                        logger.warning(
                            "已滚动 %d 次并到达列表两端仍未找到目标歌曲，选歌失败",
                            self._scroll_attempts,
                        )
                        return {
                            "state": self._state,
                            "scroll_attempts": self._scroll_attempts,
                        }
                    self._scroll_direction = -self._scroll_direction
                    self._scrolls_in_direction = 0
                    self._pre_scroll_edges = None

            if self._scroll_attempts < self._max_scroll_attempts:
                self._state = _SEL_SCROLLING
            else:
                self._state = _SEL_FAILED
                logger.warning(
                    "已滚动 %d 次仍未找到目标歌曲，选歌失败",
                    self._scroll_attempts,
                )
            return {"state": self._state, "scroll_attempts": self._scroll_attempts}

        if self._state == _SEL_SCROLLING:
            if now - self._last_action_time < self._click_delay:
                return {"state": self._state, "action": "waiting"}
            direction = self._scroll_direction if self._scroll_direction != 0 else self._scroll_delta
            if scroll_func is not None:
                self._pre_scroll_edges = self._list_edges(frame)
                sx = self._song_list_roi[0] + self._song_list_roi[2] // 2
                sy = self._song_list_roi[1] + self._song_list_roi[3] // 2
                scroll_func(sx, sy, direction)
            self._scroll_attempts += 1
            self._scrolls_in_direction += 1
            self._consecutive_down_fails += 1
            self._last_action_time = now
            self._post_scroll_time = time.perf_counter()
            self._state = _SEL_SEARCHING
            return {"state": self._state, "action": "scroll", "scroll_attempts": self._scroll_attempts}

        if self._state == _SEL_CLICKING_SONG:
            if now - self._last_action_time < self._click_delay:
                return {"state": self._state, "action": "waiting"}
            current_match = self._find_song(context, frame, self._click_reverify_threshold)
            if current_match is None:
                self._click_reverify_retries += 1
                if self._click_reverify_retries < self._max_click_reverify_retries:
                    logger.warning(
                        "点击前重验证失败 (%d/%d)，歌单可能已回滚，重新搜索",
                        self._click_reverify_retries, self._max_click_reverify_retries,
                    )
                    self._last_action_time = now
                    self._post_scroll_time = 0.0
                    self._state = _SEL_SEARCHING
                    return {"state": self._state, "action": "reverify_fail"}
                else:
                    logger.warning(
                        "重验证 %d 次均失败，回退到滚动搜索",
                        self._click_reverify_retries,
                    )
                    self._click_reverify_retries = 0
                    self._last_action_time = now
                    self._post_scroll_time = 0.0
                    self._state = _SEL_SEARCHING
                    return {"state": self._state, "action": "reverify_fail"}
            self._match_loc = current_match
            mx, my = current_match
            controller.post_click(mx, my).wait()
            self._last_action_time = now
            self._start_retry_count = 0
            self._state = _SEL_CLICKING_START
            return {"state": self._state, "action": "click_song"}

        if self._state == _SEL_CLICKING_START:
            if now - self._last_action_time < self._start_delay:
                return {"state": self._state, "action": "waiting"}
            start_loc = self._find_start(context, frame, self._start_match_threshold)
            if start_loc is not None:
                sx, sy = start_loc
                controller.post_click(sx, sy).wait()
                self._last_action_time = now
                self._state = _SEL_DONE
            else:
                self._start_retry_count += 1
                if self._start_retry_count < self._max_start_retries:
                    self._last_action_time = now
                else:
                    logger.warning("未匹配到「开始演奏」按钮 (已重试 %d 次)，选歌失败", self._start_retry_count)
                    self._state = _SEL_FAILED
            return {"state": self._state, "action": "click_start"}

        if self._state == _SEL_DONE:
            return {"state": self._state, "action": "done"}

        if self._state == _SEL_FAILED:
            return {"state": self._state, "action": "failed"}

        return {"state": self._state, "action": "unknown"}
