"""Map teleport flow entrypoint."""

from __future__ import annotations

import ctypes
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

try:
    from maa.agent.agent_server import AgentServer
    from maa.context import Context
    from maa.custom_action import CustomAction
    from maa.pipeline import JOCR, JRecognitionType
except ImportError:
    AgentServer = None
    Context = Any
    CustomAction = None
    JOCR = None
    JRecognitionType = None

from ..Common.logger import get_logger
from ..Common.utils import click_point, inner_rect, match_template_in_region, wait_tap_interval
from .check_teleport_required import (
    DEFAULT_COORDINATE_TYPE,
    find_named_record,
    load_json_resource,
    point_xy,
    resource_base_path,
)

logger = get_logger(__name__)

DEFAULT_TELEPORT_POINTS_FILE = "map_teleport/teleport_points.json"
MAP_INDEX_ICON_TEMPLATE = "image/map_teleport/map_index_icon.png"
AREA_NEXT_BTN_TEMPLATE = "image/map_teleport/area_next_btn.png"
SUB_SELECTION_BTN_TEMPLATE = "image/map_teleport/sub_seletion_btn.png"
ZOOM_CONTROL_BTN_TEMPLATE = "image/map_teleport/Zoom_control_button.png"
CENTER_MARKER_TEMPLATE = "image/map_teleport/MapTeleportCenterMarker.png"
ROW_ARROW_TEMPLATE = "image/map_teleport/MapTeleportRowArrow.png"
ROW_ARROW_DOWN_TEMPLATE = "image/map_teleport/MapTeleportRowArrowDown.png"
MAP_INDEX_ANDROID_TEMPLATE = "image/map_teleport/MapTeleportIndexIcon.png"
AREA_NEXT_ANDROID_TEMPLATE = "image/map_teleport/MapTeleportAreaNext.png"

# 所有 ROI 都基于 1280x720；这些区域只覆盖地图索引和传送确认流程中需要看的小块。
MAP_INDEX_ICON_ROI = [1069, 626, 89, 74]
MAP_INDEX_TITLE_ROI = [907, 66, 121, 36]
AREA_NAME_ROI = [958, 127, 235, 40]
AREA_NEXT_BTN_ROI = [1203, 126, 44, 42]
MAIN_SELECTION_ROI = [901, 176, 358, 460]
SUB_SELECTION_ROI = [1190, 180, 55, 461]
TELEPORT_CONFIRM_POINT = [639, 361]
TELEPORT_BUTTON_ROI = [933, 620, 332, 45]
ZOOM_CONTROL_BTN_ROI = [47, 258, 34, 242]

KEY_ESC = 27
KEY_M = 77

DEFAULT_TEMPLATE_THRESHOLD = 0.8
DEFAULT_OCR_THRESHOLD = 0.5
DEFAULT_MAX_AREA_SWITCHES = 15
DEFAULT_ACTION_DELAY = 0.5
DEFAULT_POST_MAP_OPEN_DELAY = 1.0
DEFAULT_FINAL_CONFIRM_DELAY = 1.0
DEFAULT_STILL_MAX_WAIT = 8.0
DEFAULT_STILL_INTERVAL = 0.25
DEFAULT_STILL_CONSECUTIVE = 2
DEFAULT_STILL_DIFF_THRESHOLD = 1.5


@dataclass(frozen=True)
class TeleportPoint:
    id: str
    name: str
    point: tuple[float, float]
    coordinate_type: str
    area_name: str
    icon_index: int
    selection_name: str
    icon_path: str
    description: str


def parse_params(custom_action_param: Any) -> dict[str, Any]:
    if not custom_action_param:
        return {}
    if isinstance(custom_action_param, dict):
        return custom_action_param
    return json.loads(custom_action_param)


def load_teleport_point(
    teleport_point_id: str,
    *,
    points_file: str = DEFAULT_TELEPORT_POINTS_FILE,
) -> TeleportPoint:
    data = load_json_resource(points_file)
    record = find_named_record(data, "teleport_points", teleport_point_id)
    return TeleportPoint(
        id=str(record.get("id", teleport_point_id)),
        name=str(record.get("name", record.get("id", teleport_point_id))),
        point=point_xy(record),
        coordinate_type=str(record.get("coordinateType", DEFAULT_COORDINATE_TYPE)),
        area_name=str(record["areaName"]),
        icon_index=int(record["iconIndex"]),
        selection_name=str(record.get("selectionName", "")),
        icon_path=str(record.get("iconPath", "")),
        description=str(record.get("description", "")),
    )


def _notify(context: Context | None, message: str) -> None:
    if context is None:
        logger.warning("%s", message)
        return

    try:
        from utils.maafocus import Print

        Print(context, message)
    except Exception as exc:
        logger.warning("MapTeleport notify failed: %s; message=%s", exc, message)


def _is_stopping(context: Context | None) -> bool:
    return bool(
        context is not None
        and getattr(getattr(context, "tasker", None), "stopping", False)
    )


def _template_path(relative_path: str) -> str:
    return str(resource_base_path() / relative_path)


def _load_template(relative_path: str) -> Any:
    template = cv2.imread(_template_path(relative_path), cv2.IMREAD_COLOR)
    if template is None:
        raise FileNotFoundError("template not found: %s" % relative_path)
    return template


def _normalize_frame(frame: Any) -> Any:
    if frame is not None and len(frame.shape) == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def _screencap(context: Context) -> Any:
    controller = context.tasker.controller
    controller.post_screencap().wait()
    return _normalize_frame(controller.cached_image)


def _click_point(controller: Any, x: int, y: int, delay: float = 0.05) -> None:
    wait_tap_interval(x, y)
    controller.post_touch_move(int(x), int(y)).wait()
    controller.post_touch_down(int(x), int(y)).wait()
    time.sleep(delay)
    controller.post_touch_up().wait()


def _click_rect(controller: Any, rect: list[int] | tuple[int, int, int, int]) -> None:
    x, y, w, h = rect
    _click_point(controller, int(x + w / 2), int(y + h / 2))


def _press_key_action(context: Context, key: int) -> bool:
    # 通过 Pipeline 的 ClickKey 发键，避免 CustomAction 内直接调用 controller 按键时的原生层异常。
    node_name = "__MapTeleportPressKey"
    try:
        result = context.run_action(
            node_name,
            pipeline_override={
                node_name: {
                    "action": {
                        "type": "ClickKey",
                        "param": {
                            "key": [
                                int(key),
                            ],
                        },
                    },
                    "pre_delay": 0,
                    "post_delay": 0,
                    "rate_limit": 0,
                }
            },
        )
    except Exception as exc:
        logger.error("MapTeleport press key failed: key=%s error=%s", key, exc)
        return False
    return result is not None


def _click_rect_action(context: Context, rect: list[int]) -> bool:
    # 关键确认点击同样交给 Pipeline Click，兼容 SeizeInput 等不同控制器实现。
    node_name = "__MapTeleportClick"
    wait_tap_interval(rect[0] + rect[2] / 2.0, rect[1] + rect[3] / 2.0)
    try:
        result = context.run_action(
            node_name,
            pipeline_override={
                node_name: {
                    "action": {
                        "type": "Click",
                        "param": {
                            "target": rect,
                        },
                    },
                    "pre_delay": 0,
                    "post_delay": 0,
                    "rate_limit": 0,
                }
            },
        )
    except Exception as exc:
        logger.error("MapTeleport click failed: rect=%s error=%s", rect, exc)
        return False
    return result is not None


def _click_recognized_rect(
    context: Context,
    rect: list[int] | tuple[int, int, int, int],
    *,
    scale: float = 0.5,
) -> bool:
    """点击识别到的 OCR/模板框：缩到中心安全区后交给 MaaFW Click 随机。"""
    safe_rect = inner_rect(list(rect), scale=scale)
    return _click_rect_action(context, safe_rect)


def _swipe_up_in_roi(context: Context, roi: list[int], *, duration: int) -> bool:
    x, y, w, h = roi
    start_x = int(x + w / 2)
    start_y = int(y + h)  # 从 ROI 最底下
    end_x = start_x
    end_y = int(y)  # 拖到 ROI 最顶上
    try:
        context.tasker.controller.post_swipe(
            start_x,
            start_y,
            end_x,
            end_y,
            duration=duration,
        ).wait()
    except Exception as exc:
        logger.error("MapTeleport swipe failed: roi=%s error=%s", roi, exc)
        return False
    return True


def _box_to_rect(box: Any) -> list[int] | None:
    if box is None:
        return None
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        return [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
    if all(hasattr(box, attr) for attr in ("x", "y", "w", "h")):
        return [int(box.x), int(box.y), int(box.w), int(box.h)]
    return None


def _detail_box(detail: Any) -> list[int] | None:
    if detail is None:
        return None

    rect = _box_to_rect(getattr(detail, "box", None))
    if rect is not None:
        return rect

    best_result = getattr(detail, "best_result", None)
    rect = _box_to_rect(getattr(best_result, "box", None))
    if rect is not None:
        return rect

    for item in getattr(detail, "filtered_results", None) or []:
        rect = _box_to_rect(getattr(item, "box", None))
        if rect is not None:
            return rect

    for item in getattr(detail, "all_results", None) or []:
        rect = _box_to_rect(getattr(item, "box", None))
        if rect is not None:
            return rect
    return None


def _wait_screen_still(
    context: Context,
    *,
    max_wait: float = DEFAULT_STILL_MAX_WAIT,
    interval: float = DEFAULT_STILL_INTERVAL,
    consecutive: int = DEFAULT_STILL_CONSECUTIVE,
    diff_threshold: float = DEFAULT_STILL_DIFF_THRESHOLD,
) -> Any | None:
    deadline = time.monotonic() + max(max_wait, interval)
    previous = _screencap(context)
    if previous is None:
        return None

    # 连续多帧变化很小时认为画面已稳定，避免动画期间误识别或误点。
    stable_count = 0
    last_frame = previous
    while time.monotonic() < deadline:
        if _is_stopping(context):
            return None

        time.sleep(max(interval, 0.05))
        current = _screencap(context)
        if current is None:
            continue
        last_frame = current

        prev_small = cv2.resize(previous, (160, 90), interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(current, (160, 90), interpolation=cv2.INTER_AREA)
        diff = float(
            np.mean(
                cv2.absdiff(
                    cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(curr_small, cv2.COLOR_BGR2GRAY),
                )
            )
        )
        if diff <= diff_threshold:
            stable_count += 1
            if stable_count >= consecutive:
                return current
        else:
            stable_count = 0
        previous = current

    return last_frame


def _match_template(
    frame: Any,
    roi: list[int],
    template: Any,
    threshold: float = DEFAULT_TEMPLATE_THRESHOLD,
) -> tuple[bool, float, int, int]:
    return match_template_in_region(frame, roi, template, threshold)


def _find_template_matches(
    frame: Any,
    roi: list[int],
    template: Any,
    *,
    threshold: float = DEFAULT_TEMPLATE_THRESHOLD,
    max_results: int = 20,
) -> list[tuple[int, int, int, int, float]]:
    if frame is None or not isinstance(frame, np.ndarray):
        return []

    x, y, w, h = roi
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + w)
    y2 = min(frame_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return []

    region = frame[y1:y2, x1:x2]
    template_h, template_w = template.shape[:2]
    if region.shape[0] < template_h or region.shape[1] < template_w:
        return []

    result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)

    # 传送点图标会有多个，逐个取最高分并抑制同一图标周围的重复响应。
    matches: list[tuple[int, int, int, int, float]] = []
    suppress_x = max(1, template_w)
    suppress_y = max(1, template_h)
    while len(matches) < max_results:
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val < threshold:
            break

        match_x = x1 + max_loc[0]
        match_y = y1 + max_loc[1]
        matches.append((match_x, match_y, template_w, template_h, float(max_val)))

        sx1 = max(0, max_loc[0] - suppress_x)
        sy1 = max(0, max_loc[1] - suppress_y)
        sx2 = min(result.shape[1], max_loc[0] + suppress_x)
        sy2 = min(result.shape[0], max_loc[1] + suppress_y)
        result[sy1:sy2, sx1:sx2] = -1.0

    matches.sort(key=lambda item: (item[1], item[0]))
    return matches


def _match_template_greenmask(
    frame: Any,
    roi: list[int],
    template: Any,
    threshold: float = 0.7,
) -> tuple[list[int], float] | None:
    if frame is None or not isinstance(frame, np.ndarray) or template is None:
        return None
    x, y, w, h = roi
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(frame_w, int(x + w))
    y2 = min(frame_h, int(y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    region = frame[y1:y2, x1:x2]
    template_h, template_w = template.shape[:2]
    if region.shape[0] < template_h or region.shape[1] < template_w:
        return None
    green = np.array([0, 255, 0], dtype=np.uint8)
    mask = cv2.bitwise_not(cv2.inRange(template, green, green))
    result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    if max_val < threshold:
        return None
    return [x1 + max_loc[0], y1 + max_loc[1], template_w, template_h], float(max_val)


def _find_template_matches_greenmask(
    frame: Any,
    roi: list[int],
    template: Any,
    *,
    threshold: float = 0.8,
    max_results: int = 12,
) -> list[tuple[int, int, int, int, float]]:
    if frame is None or not isinstance(frame, np.ndarray) or template is None:
        return []
    x, y, w, h = roi
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(frame_w, int(x + w))
    y2 = min(frame_h, int(y + h))
    if x2 <= x1 or y2 <= y1:
        return []
    region = frame[y1:y2, x1:x2]
    template_h, template_w = template.shape[:2]
    if region.shape[0] < template_h or region.shape[1] < template_w:
        return []
    green = np.array([0, 255, 0], dtype=np.uint8)
    mask = cv2.bitwise_not(cv2.inRange(template, green, green))
    result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED, mask=mask)
    result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
    matches: list[tuple[int, int, int, int, float]] = []
    suppress_x = max(1, template_w)
    suppress_y = max(1, template_h)
    while len(matches) < max_results:
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val < threshold:
            break
        match_x = x1 + max_loc[0]
        match_y = y1 + max_loc[1]
        matches.append((match_x, match_y, template_w, template_h, float(max_val)))
        sx1 = max(0, max_loc[0] - suppress_x)
        sy1 = max(0, max_loc[1] - suppress_y)
        sx2 = min(result.shape[1], max_loc[0] + suppress_x)
        sy2 = min(result.shape[0], max_loc[1] + suppress_y)
        result[sy1:sy2, sx1:sx2] = -1.0
    matches.sort(key=lambda item: (item[1], item[0]))
    return matches


def _ocr_match(
    context: Context,
    frame: Any,
    text: str,
    roi: list[int],
    *,
    threshold: float = DEFAULT_OCR_THRESHOLD,
) -> Any | None:
    if JOCR is None or JRecognitionType is None:
        raise RuntimeError("maa.pipeline OCR is unavailable")
    if frame is None:
        return None

    detail = context.run_recognition_direct(
        JRecognitionType.OCR,
        JOCR(expected=[text], roi=tuple(roi), threshold=threshold),
        frame,
    )
    if detail is not None and getattr(detail, "hit", False):
        return detail
    return None


def _ensure_in_world(context: Context) -> bool:
    context.run_task("SceneAnyEnterWorld")
    frame = _wait_screen_still(context, max_wait=5.0)
    if frame is None:
        return False
    result = context.run_recognition("InWorld", frame)
    return bool(result and result.hit)


def _click_map_index(context: Context, template: Any, threshold: float) -> bool:
    frame = _wait_screen_still(context)
    matched, score, x, y = _match_template(
        frame,
        MAP_INDEX_ICON_ROI,
        template,
        threshold=threshold,
    )
    logger.debug("MapTeleport map index icon match=%s score=%.3f", matched, score)
    if not matched:
        return False

    _click_rect(
        context.tasker.controller,
        [x, y, template.shape[1], template.shape[0]],
    )
    return True


def _wait_ocr_text(
    context: Context,
    text: str,
    roi: list[int],
    *,
    threshold: float,
    max_wait: float = 5.0,
) -> Any | None:
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        if _is_stopping(context):
            return None
        frame = _wait_screen_still(context, max_wait=2.0)
        detail = _ocr_match(context, frame, text, roi, threshold=threshold)
        if detail is not None:
            return detail
        time.sleep(0.2)
    return None


def _switch_to_area(
    context: Context,
    area_name: str,
    area_next_template: Any,
    *,
    template_threshold: float,
    ocr_threshold: float,
    max_switches: int,
    action_delay: float,
) -> bool:
    for attempt in range(max_switches):
        if _is_stopping(context):
            return False

        # 地区名没命中时点击右上角切换按钮，最多翻 15 次避免卡死。
        frame = _wait_screen_still(context, max_wait=3.0)
        if _ocr_match(context, frame, area_name, AREA_NAME_ROI, threshold=ocr_threshold):
            logger.info("MapTeleport area matched: %s", area_name)
            return True

        matched, score, x, y = _match_template(
            frame,
            AREA_NEXT_BTN_ROI,
            area_next_template,
            threshold=template_threshold,
        )
        logger.debug(
            "MapTeleport area next attempt=%s match=%s score=%.3f",
            attempt + 1,
            matched,
            score,
        )
        if not matched:
            return False

        _click_rect(
            context.tasker.controller,
            [x, y, area_next_template.shape[1], area_next_template.shape[0]],
        )
        time.sleep(action_delay)

    return False


def _get_cursor_pos() -> tuple[int, int]:
    """获取当前鼠标在游戏窗口内的坐标。"""
    pt = ctypes.wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    hwnd = ctypes.windll.user32.WindowFromPoint(pt)
    if hwnd:
        ctypes.windll.user32.ScreenToClient(hwnd, ctypes.byref(pt))
    return (pt.x, pt.y)


def _identify_new_list_nodes(
    context: Context,
    template: Any,
    *,
    template_threshold: float,
) -> tuple[int, int, int, int, float] | None:
    """识别推荐地点列表中鼠标分界线以下第一个新出现的选项。

    通过系统 API 获取鼠标 Y 坐标，在子选项列表中匹配目标图标模板，
    取 Y 严格大于鼠标 Y 的第一个匹配点。
    """
    frame = _wait_screen_still(context, max_wait=3.0)

    _, mouse_y = _get_cursor_pos()

    matches = _find_template_matches(
        frame, SUB_SELECTION_ROI, template,
        threshold=template_threshold,
    )

    for x, y, w, h, score in matches:
        if y > mouse_y:
            return (x, y, w, h, score)

    return None


def _find_closest_icon_center(
    context: Context,
    template: Any,
    *,
    template_threshold: float,
) -> tuple[int, int] | None:
    """找到离鼠标 Y 最近的选项，返回其拖动起始坐标。"""
    cursor_x, mouse_y = _get_cursor_pos()

    roi_h = 85
    search_roi = [1196, mouse_y - roi_h // 2, 47, roi_h]

    frame = _wait_screen_still(context, max_wait=1.5)
    matches = _find_template_matches(
        frame, search_roi, template,
        threshold=template_threshold,
    )
    if not matches:
        return None

    closest = min(matches, key=lambda m: abs(m[1] + m[3] // 2 - mouse_y))
    _, y, _, h, _ = closest
    return (1160, y + h // 2)


def _drag_list_upward(
    context: Context,
    template: Any,
    *,
    template_threshold: float,
) -> bool:
    """拖住列表底部图标向上移动，露出下方新图标。"""
    drag_start = _find_closest_icon_center(
        context, template, template_threshold=template_threshold,
    )
    if drag_start is None:
        return False

    roi = [drag_start[0] - 1, drag_start[1] - 17, 2, 20]
    if not _swipe_up_in_roi(context, roi, duration=200):
        return False

    # 重新定位鼠标到当前最近的图标中心
    anchor = _find_closest_icon_center(
        context, template, template_threshold=template_threshold,
    )
    if anchor is not None:
        context.tasker.controller.post_touch_move(anchor[0], anchor[1]).wait()

    return True


def _check_closest_icon(
    context: Context,
    icon_path: str,
    *,
    template_threshold: float,
) -> bool:
    """检查鼠标附近是否恰好匹配到一个目标传送图标。"""
    _, mouse_y = _get_cursor_pos()

    search_roi = [914, mouse_y - 20, 40, 41]
    template = _load_template(icon_path)

    frame = _wait_screen_still(context, max_wait=1.5)
    matches = _find_template_matches(
        frame, search_roi, template,
        threshold=template_threshold,
        max_results=2,
    )
    if len(matches) == 1:
        return True
    else:
        return False


def _drag_zoom_control(
    context: Context,
    *,
    template_threshold: float = DEFAULT_TEMPLATE_THRESHOLD,
) -> bool:
    """拖动缩放调节按钮。识别按钮后向上拖拽放大地图视图。"""
    frame = _wait_screen_still(context, max_wait=3.0)
    template = _load_template(ZOOM_CONTROL_BTN_TEMPLATE)

    matches = _find_template_matches(
        frame,
        ZOOM_CONTROL_BTN_ROI,
        template,
        threshold=template_threshold,
        max_results=1,
    )
    if not matches:
        return False

    x, y, w, h, score = matches[0]
    cx = x + w // 2
    cy = y + h // 2

    # roi 底部正好落在按钮中心 (cx, cy)，从按钮拖到上方 300px
    end_y = cy - 300
    roi = [cx - 1, end_y, 2, 300]
    if not _swipe_up_in_roi(context, roi, duration=300):
        return False

    logger.info(
        "MapTeleport zoom control dragged: from=(%s,%s) to=(%s,%s)",
        cx, cy, cx, end_y,
    )
    return True

def _click_main_selection(
    context: Context,
    selection_name: str,
    *,
    ocr_threshold: float,
) -> bool:
    frame = _wait_screen_still(context, max_wait=3.0)
    detail = _ocr_match(
        context,
        frame,
        selection_name,
        MAIN_SELECTION_ROI,
        threshold=ocr_threshold,
    )
    if detail is None:
        logger.error(
            "MapTeleport main selection OCR not found: name=%s",
            selection_name,
        )
        return False

    rect = _detail_box(detail) or MAIN_SELECTION_ROI
    _click_rect(context.tasker.controller, rect)
    return True


def _click_teleport_icon(
    context: Context,
    sub_btn_template: Any,
    icon_path: str,
    icon_index: int,
    *,
    template_threshold: float,
) -> bool:
    """在列表中逐项拖动，找到第 icon_index 个目标传送图标并点击。"""

    # 鼠标移到屏幕顶部
    context.tasker.controller.post_touch_move(1160, 50).wait()
    time.sleep(0.3)

    count = 0
    consecutive_miss = 0
    while count < icon_index and consecutive_miss < 4:
        new_node = _identify_new_list_nodes(
            context, sub_btn_template,
            template_threshold=template_threshold,
        )
        if new_node is not None:
            consecutive_miss = 0
            x, y, w, h, _ = new_node
            cy = y + h // 2
            time.sleep(0.1)
            context.tasker.controller.post_touch_move(1160, cy).wait()
            time.sleep(0.1)

            if _check_closest_icon(
                context, icon_path, template_threshold=template_threshold,
            ):
                count += 1
                logger.info(
                    "MapTeleport teleport icon match"
                )
                if count == icon_index:
                    context.tasker.controller.post_touch_down(1160, cy).wait()
                    time.sleep(0.05)
                    context.tasker.controller.post_touch_up().wait()
                    logger.info(
                        "MapTeleport teleport icon clicked: index=%s pos=(1160,%s)",
                        icon_index, cy,
                    )
                    return True

        else:
            consecutive_miss += 1
            # 没找到新选项，拖动最后识别的选项，小幅度拖两次
            _drag_list_upward(
                context, sub_btn_template,
                template_threshold=template_threshold,
            )
            _drag_list_upward(
                context, sub_btn_template,
                template_threshold=template_threshold,
            )

    logger.error(
        "MapTeleport teleport icon not found: icon_index=%s count=%s",
        icon_index, count,
    )
    return False


def _click_teleport_button(
    context: Context,
    icon_path: str,
    *,
    ocr_threshold: float,
) -> bool:
    frame = _wait_screen_still(context, max_wait=5.0)
    detail = _ocr_match(
        context,
        frame,
        "传送",
        TELEPORT_BUTTON_ROI,
        threshold=ocr_threshold,
    )
    if detail is None:#未识别到传送，可能是多个兴趣点叠加，进一步判断
        icon_template = _load_template(icon_path)
        matched, score, ix, iy = _match_template(
            frame,
            [737, 305, 43, 126],
            icon_template,
            0.5,
        )
        logger.info(
            "MapTeleport teleport button fallback: match=%s score=%.3f pos=(%s,%s)",
            matched, score, ix, iy,
        )
        if not matched:
            return False

        _click_rect(
            context.tasker.controller,
            [ix, iy, icon_template.shape[1], icon_template.shape[0]],
        )
        time.sleep(0.5)

        frame = _wait_screen_still(context, max_wait=3.0)
        detail = _ocr_match(
            context,
            frame,
            "传送",
            TELEPORT_BUTTON_ROI,
            threshold=ocr_threshold,
        )
        if detail is None:
            return False

    rect = _detail_box(detail) or TELEPORT_BUTTON_ROI
    return _click_rect_action(context, rect)


def _wait_teleport_loading(context: Context) -> bool:
    try:
        result = context.run_task("SceneLoadingType1")
    except Exception as exc:
        logger.error("MapTeleport wait loading failed: %s", exc)
        return False
    return result is not None


# Android 1280x720 地图索引/传送 UI 坐标（与桌面端布局不同，2026-12 实测）
_ANDROID_INDEX_ICON_ROI = [1040, 620, 140, 80]
_ANDROID_AREA_NEXT_ROI = [1160, 125, 100, 60]
_ANDROID_INDEX_CLOSE_X_ROI = [1150, 50, 120, 70]
# 地图索引/地图面板右上角的圆形关闭 X 图标：OCR 对这类纯图标常识别成噪声（实测返回 "8"），
# 用截图裁剪模板兜底（与全局 SceneExitDefault 共用）。
CLOSE_X_ANDROID_TEMPLATE = "image/map_teleport/MapTeleportCloseX.png"
_CLOSE_X_TEXTS = ["×", "✕", "✖", "╳", "^\\s*[xX]\\s*$", "关闭", "關閉"]
_ANDROID_MAP_ICON_CENTER = (145, 115)
_ANDROID_MAP_ICON_RADIUS = 70.0
_ANDROID_INDEX_TITLE_ROI = [860, 60, 300, 60]
_ANDROID_AREA_NAME_ROI = [925, 128, 270, 50]
_ANDROID_SELECTION_ROI = [880, 165, 350, 480]
_ANDROID_SUB_LIST_ROI = [885, 185, 340, 460]
# 地图索引折叠状态下四个主选项行顺序（OCR 识别失败时按行箭头图标兜底）
_ANDROID_SELECTION_ROW_INDEX = {
    "异象追猎": 0,
    "推荐地点": 1,
    "都市店铺": 2,
    "特殊地点": 3,
}
# 多个兴趣点重叠时，点中心会弹出右侧标签列表；OCR 该区域并只点击与目标地点匹配的标签
_ANDROID_POI_LABEL_ROI = [760, 250, 300, 320]
_ANDROID_TELEPORT_BTN_ROI = [880, 590, 360, 80]
# 右侧地点详情面板的标题区（标题 + 类别），用于传送前确认当前选中的确实是目标地点
_ANDROID_PANEL_TITLE_ROI = [890, 20, 350, 120]
_POI_NAME_STRIP_RE = re.compile(r"[\s「」『』《》〈〉()（）\[\]【】\"'“”‘’·・:：,，.。!！?？\-—_/\\]+")
# 子列表滚动：X 在 900..1200 随机起落，Y 在 205..600 内向上滚动
_ANDROID_LIST_SCROLL_X_RANGE = (900.0, 1200.0)
_ANDROID_LIST_SCROLL_Y_RANGE = (205.0, 600.0)


@dataclass(frozen=True)
class _AndroidListRow:
    row_id: int
    center_y: float
    height: float


def _row_match_tolerance(height: float) -> float:
    """同一行在滚动前后的纵向误差容忍度，按图标高度缩放而不是固定像素。"""
    return max(2.0, 0.5 * float(height))


def _estimate_row_shift(
    previous_rows: list[_AndroidListRow],
    current_rows: list[tuple[float, float]],
) -> float | None:
    """没有帧间位移时，用行位置差估算列表内容整体上移的像素数。

    向下滚动后旧行只会从顶部离开并整体上移，新行只会从底部进入；因此
    旧行对应上一帧某个后缀、当前帧某个前缀，且每对中心差应一致。返回
    所有匹配行共同的上移量，找不到可信对应关系时返回 None。
    """
    if not previous_rows or not current_rows:
        return None
    ordered = sorted(current_rows, key=lambda item: item[0])
    best_matches = 0
    best_shift: float | None = None
    for start in range(len(previous_rows)):
        diffs: list[float] = []
        max_len = min(len(previous_rows) - start, len(ordered))
        for length in range(1, max_len + 1):
            previous = previous_rows[start + length - 1]
            current_y, current_h = ordered[length - 1]
            tolerance = _row_match_tolerance(min(previous.height, current_h))
            diff = previous.center_y - current_y
            diffs.append(diff)
            if diff < -tolerance or max(diffs) - min(diffs) > 2.0 * tolerance:
                break
            if length > best_matches:
                best_matches = length
                best_shift = sum(diffs) / len(diffs)
    return best_shift


def _update_tracked_rows(
    previous_rows: list[_AndroidListRow],
    current_rows: list[tuple[float, float]],
    *,
    next_row_id: int,
    shift: float | None = None,
) -> tuple[list[_AndroidListRow], int]:
    """把当前帧识别到的行中心映射到稳定的逻辑行 id。

    shift 是相对上一帧内容整体上移的像素数。匹配上一帧对应行时复用原
    row_id，未匹配到的当前行按从上到下的顺序分配新 id（列表新增项）。
    """
    ordered = sorted(current_rows, key=lambda item: item[0])
    if shift is None and previous_rows and ordered:
        shift = _estimate_row_shift(previous_rows, ordered)
    if shift is None:
        shift = 0.0

    used_previous: set[int] = set()
    assigned_ids: dict[int, int] = {}
    if previous_rows and ordered:
        predicted = [
            (index, row.center_y - shift, row.height)
            for index, row in enumerate(previous_rows)
        ]
        for current_index, (current_y, current_h) in enumerate(ordered):
            best_index: int | None = None
            best_distance: float | None = None
            for previous_index, predicted_y, previous_h in predicted:
                if previous_index in used_previous:
                    continue
                tolerance = _row_match_tolerance(
                    min(current_h, previous_h)
                )
                distance = abs(predicted_y - current_y)
                if distance <= tolerance and (
                    best_distance is None or distance < best_distance
                ):
                    best_index = previous_index
                    best_distance = distance
            if best_index is not None:
                used_previous.add(best_index)
                assigned_ids[current_index] = previous_rows[best_index].row_id

    visible_rows: list[_AndroidListRow] = []
    for current_index, (current_y, current_h) in enumerate(ordered):
        row_id = assigned_ids.get(current_index)
        if row_id is None:
            row_id = next_row_id
            next_row_id += 1
        visible_rows.append(
            _AndroidListRow(
                row_id=row_id,
                center_y=float(current_y),
                height=float(current_h),
            )
        )
    return visible_rows, next_row_id


def _frame_roi_gray(frame: Any, roi: list[int]) -> Any | None:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        return None
    if frame.ndim not in (2, 3):
        return None
    x, y, w, h = roi
    frame_h, frame_w = frame.shape[:2]
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(frame_w, int(x + w))
    y2 = min(frame_h, int(y + h))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    region = frame[y1:y2, x1:x2]
    if region.ndim == 3:
        if region.shape[2] == 4:
            return cv2.cvtColor(region, cv2.COLOR_BGRA2GRAY)
        if region.shape[2] == 3:
            return cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        return None
    return region


def _estimate_frame_scroll(
    previous_frame: Any,
    current_frame: Any,
    roi: list[int],
    *,
    min_score: float = 0.6,
) -> float | None:
    """估算两次稳定帧之间列表内容整体上移的像素数。

    取上一帧列表 ROI 的底部条带作为模板，在当前帧中匹配其新位置；内容
    整体上移时模板会出现在更靠上的位置，差值就是滚动位移。该方式与 UI
    文案/语言无关，模板无法可靠匹配时返回 None 交回几何估算。
    """
    previous = _frame_roi_gray(previous_frame, roi)
    current = _frame_roi_gray(current_frame, roi)
    if previous is None or current is None or previous.shape != current.shape:
        return None
    height = previous.shape[0]
    band = max(8, height // 4)
    if height <= band:
        return None
    template = previous[height - band : height, :]
    if float(np.std(template)) < 1.0:
        return None
    result = cv2.matchTemplate(current, template, cv2.TM_CCOEFF_NORMED)
    result = np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    if not np.isfinite(max_val) or max_val < min_score:
        return None
    template_top = height - band
    match_y = int(max_loc[1])
    if match_y > template_top:
        return None
    return float(template_top - match_y)


def _click_android_teleport_icon(
    context: Context,
    icon_template: Any,
    target_index: int,
    *,
    target_id: str = "",
) -> bool:
    """在 Android 子列表中定位第 target_index 个目标传送图标并点击。"""
    target_row_id = target_index - 1
    tracked_rows: list[_AndroidListRow] = []
    next_row_id = 0
    previous_frame: Any = None
    for scroll_attempt in range(4):
        frame = _wait_screen_still(context, max_wait=2.5)
        matches = _find_template_matches(
            frame, _ANDROID_SUB_LIST_ROI, icon_template,
            threshold=0.8, max_results=12,
        )
        current_rows = [
            (y + h / 2.0, float(h))
            for _x, y, _w, h, _score in matches
        ]
        shift = None
        if previous_frame is not None and frame is not None:
            shift = _estimate_frame_scroll(
                previous_frame, frame, _ANDROID_SUB_LIST_ROI
            )
        tracked_rows, next_row_id = _update_tracked_rows(
            tracked_rows,
            current_rows,
            next_row_id=next_row_id,
            shift=shift,
        )
        target_row = next(
            (row for row in tracked_rows if row.row_id == target_row_id),
            None,
        )
        if target_row is not None:
            icon_match = None
            for match in matches:
                if (
                    icon_match is None
                    or abs((match[1] + match[3] / 2.0) - target_row.center_y)
                    < abs((icon_match[1] + icon_match[3] / 2.0) - target_row.center_y)
                ):
                    icon_match = match
            if icon_match is None:
                logger.warning(
                    "MapTeleport android teleport icon current box missing: "
                    "target=%s index=%s rows=%s",
                    target_id,
                    target_index,
                    target_row.center_y,
                )
                return False
            icon_box = [icon_match[0], icon_match[1], icon_match[2], icon_match[3]]
            if not _click_recognized_rect(context, icon_box, scale=0.5):
                return False
            time.sleep(0.9)
            logger.info(
                "MapTeleport android teleport icon clicked: target=%s index=%s "
                "box=%s center=(%.1f,%.1f) score=%.3f rows=%s shift=%s",
                target_id,
                target_index,
                icon_box,
                icon_box[0] + icon_box[2] / 2.0,
                icon_box[1] + icon_box[3] / 2.0,
                icon_match[4],
                next_row_id,
                shift,
            )
            return True

        logger.debug(
            "MapTeleport android teleport row scan: attempt=%s rows=%s "
            "shift=%s target_index=%s",
            scroll_attempt + 1,
            next_row_id,
            shift,
            target_index,
        )
        if scroll_attempt == 3:
            break
        previous_frame = frame
        # 列表不够长：向下滚动露出更多子项
        _android_scroll_sub_list(context)
        time.sleep(0.5)

    logger.error(
        "MapTeleport android teleport icon not found: target=%s index=%s rows=%s",
        target_id,
        target_index,
        next_row_id,
    )
    return False


def _android_scroll_sub_list(context: Context) -> None:
    """随机滚动右侧传送子列表：X 在 900..1200，Y 在 205..600 内向上滑。"""
    x_low, x_high = _ANDROID_LIST_SCROLL_X_RANGE
    y_low, y_high = _ANDROID_LIST_SCROLL_Y_RANGE
    x1 = random.uniform(x_low, x_high)
    x2 = random.uniform(x_low, x_high)
    span = y_high - y_low
    min_dist = min(180.0, span * 0.5)
    y_start = random.uniform(y_low + min_dist, y_high)
    y_end = random.uniform(y_low, min(y_start - min_dist, y_high))
    context.tasker.controller.post_swipe(
        int(round(x1)),
        int(round(y_start)),
        int(round(x2)),
        int(round(y_end)),
        300,
    ).wait()
    logger.debug(
        "MapTeleport android sub-list scroll: (%.0f,%.0f)->(%.0f,%.0f)",
        x1,
        y_start,
        x2,
        y_end,
    )


def _android_click_map_center(context: Context) -> bool:
    """模板识别地图准星/选中标记，再点击其中心安全区。

    选中传送点后准星固定在屏幕中心 (640,360) 附近；只接受中心 ±80px 内的匹配，
    避免模板偶然匹配到其它地图图标时点错位置。
    """
    template = _load_template(CENTER_MARKER_TEMPLATE)
    deadline = time.monotonic() + 2.5
    match = None
    while time.monotonic() < deadline:
        if _is_stopping(context):
            return False
        frame = _wait_screen_still(context, max_wait=1.5)
        if frame is None:
            time.sleep(0.2)
            continue
        candidate = _match_template_greenmask(
            frame,
            [0, 0, 1280, 720],
            template,
            threshold=0.7,
        )
        if candidate is not None:
            box, score = candidate
            cx = box[0] + box[2] / 2.0
            cy = box[1] + box[3] / 2.0
            if abs(cx - 640.0) <= 80.0 and abs(cy - 360.0) <= 80.0:
                match = (box, score)
                break
            logger.warning(
                "MapTeleport android center marker far from screen center: "
                "box=%s center=(%.1f,%.1f) score=%.3f",
                box,
                cx,
                cy,
                score,
            )
        time.sleep(0.2)
    if match is None:
        logger.warning("MapTeleport android center marker not found near center")
        return False
    box, score = match
    logger.info(
        "MapTeleport android center marker matched: box=%s score=%.3f",
        box,
        score,
    )
    return _click_recognized_rect(context, box, scale=0.5)


def _android_click_selection_row(
    context: Context,
    selection_name: str,
    frame: Any | None = None,
) -> bool:
    """OCR 失败时用行箭头图标定位主选项行；collapse/expand 两种箭头都识别。"""
    row_index = _ANDROID_SELECTION_ROW_INDEX.get(selection_name)
    if row_index is None:
        logger.warning(
            "MapTeleport android selection row index unknown: %s",
            selection_name,
        )
        return False
    if frame is None:
        frame = _wait_screen_still(context, max_wait=3.0)
    if frame is None:
        return False
    right_tpl = _load_template(ROW_ARROW_TEMPLATE)
    down_tpl = _load_template(ROW_ARROW_DOWN_TEMPLATE)
    matches = _find_template_matches_greenmask(
        frame,
        _ANDROID_SELECTION_ROI,
        right_tpl,
        threshold=0.8,
        max_results=8,
    )
    matches += _find_template_matches_greenmask(
        frame,
        _ANDROID_SELECTION_ROI,
        down_tpl,
        threshold=0.8,
        max_results=8,
    )
    rows: list[tuple[float, tuple[int, int, int, int, float]]] = []
    for item in sorted(matches, key=lambda m: m[1] + m[3] / 2.0):
        center_y = item[1] + item[3] / 2.0
        if rows and abs(center_y - rows[-1][0]) < 15.0:
            continue
        rows.append((center_y, item))
    if row_index >= len(rows):
        logger.warning(
            "MapTeleport android selection arrows insufficient: name=%s need=%d found=%d",
            selection_name,
            row_index,
            len(rows),
        )
        return False
    _, item = rows[row_index]
    box = [item[0], item[1], item[2], item[3]]
    logger.info(
        "MapTeleport android selection arrow matched: name=%s row=%d box=%s score=%.3f",
        selection_name,
        row_index,
        box,
        item[4],
    )
    return _click_recognized_rect(context, box, scale=0.5)


def _normalize_poi_label(text: str) -> str:
    return _POI_NAME_STRIP_RE.sub("", str(text or "")).lower()


def _poi_target_names(teleport_point: TeleportPoint | None) -> list[str]:
    """目标地点在游戏地图上可能显示的名称（配置名不总与游戏内简称一致）。"""
    if teleport_point is None:
        return []
    names: list[str] = []

    def add(value: str) -> None:
        normalized = _normalize_poi_label(value)
        if normalized and normalized not in names:
            names.append(normalized)

    add(teleport_point.name)
    icon_name = teleport_point.icon_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if icon_name == "tower.png":
        add("维特海默塔")
    elif icon_name == "phone_booth.png":
        add("ReroRero电话亭")
        add("电话亭")
    return names


def _poi_name_matches(text: str, target_names: list[str]) -> bool:
    normalized = _normalize_poi_label(text)
    if len(normalized) < 2:
        return False
    for name in target_names:
        if normalized == name:
            return True
        if len(normalized) >= 3 and (normalized in name or name in normalized):
            return True
    return False


def _ocr_detail_items(detail: Any) -> list[tuple[list[int], str]]:
    items: list[tuple[list[int], str]] = []
    seen: set[tuple[int, ...]] = set()
    for attr in ("filtered_results", "all_results"):
        for item in getattr(detail, attr, None) or []:
            rect = _box_to_rect(getattr(item, "box", None))
            text = str(getattr(item, "text", "") or "").strip()
            if rect is None or not text:
                continue
            key = tuple(rect)
            if key in seen:
                continue
            seen.add(key)
            items.append((rect, text))
    items.sort(key=lambda pair: (pair[0][1], pair[0][0]))
    return items


def _android_poi_label_box(
    context: Context,
    frame: Any,
    teleport_point: TeleportPoint | None = None,
) -> list[int] | None:
    """OCR 重叠兴趣点弹出的标签列表，只返回与目标地点名称匹配的标签框。

    列表附近有地图图标（如「音霸魔王」的方形图标），OCR 在低阈值下可能把图标
    误认成文本且排序在标签之上；绝不能盲目点击最上方结果，否则会传送到错误地点。
    """
    if frame is None:
        return None
    try:
        detail = context.run_recognition_direct(
            JRecognitionType.OCR,
            JOCR(roi=tuple(_ANDROID_POI_LABEL_ROI), threshold=0.3),
            frame,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("MapTeleport android poi label OCR failed: %s", exc)
        return None
    if detail is None or not getattr(detail, "hit", False):
        return None
    items = _ocr_detail_items(detail)
    if not items:
        return None

    target_names = _poi_target_names(teleport_point)
    best: tuple[tuple[Any, ...], list[int], str] | None = None
    for rect, text in items:
        width, height = rect[2], rect[3]
        # 标签是横向文字条；方形/近方形框多为地图图标误识别
        is_label_shape = width >= max(24, int(height * 1.4)) and height <= 36
        if not is_label_shape:
            continue
        if target_names and not _poi_name_matches(text, target_names):
            continue
        normalized = _normalize_poi_label(text)
        exact = normalized in target_names
        rank = (0 if exact else 1, -len(normalized), rect[1], rect[0])
        if best is None or rank < best[0]:
            best = (rank, rect, text)

    if best is not None:
        _, rect, text = best
        logger.info(
            "MapTeleport android poi label matched: target=%s text=%s box=%s",
            teleport_point.name if teleport_point else "",
            text,
            rect,
        )
        return rect

    logger.warning(
        "MapTeleport android poi label target not matched: target=%s names=%s candidates=%s",
        teleport_point.name if teleport_point else "",
        target_names,
        [(rect, text) for rect, text in items[:8]],
    )
    if not target_names:
        # 兼容没有传入目标地点的旧调用：只接受横向文字标签，绝不点方形图标框
        labels = [
            (rect, text)
            for rect, text in items
            if rect[2] >= max(24, int(rect[3] * 1.4)) and rect[3] <= 36
        ]
        if labels:
            return labels[0][0]
    return None


def _android_click_poi_label(
    context: Context,
    frame: Any | None = None,
    teleport_point: TeleportPoint | None = None,
) -> bool:
    if frame is None:
        frame = _wait_screen_still(context, max_wait=2.0)
    box = _android_poi_label_box(context, frame, teleport_point)
    if box is None:
        logger.warning("MapTeleport android poi label OCR missed")
        return False
    return _click_recognized_rect(context, box, scale=0.5)


def _android_panel_title_matches(
    context: Context,
    frame: Any,
    teleport_point: TeleportPoint | None,
) -> bool:
    """点击传送前确认右侧详情面板标题是目标地点，防止停留在错误兴趣点面板。"""
    target_names = _poi_target_names(teleport_point)
    if not target_names or frame is None:
        return True
    try:
        detail = context.run_recognition_direct(
            JRecognitionType.OCR,
            JOCR(roi=tuple(_ANDROID_PANEL_TITLE_ROI), threshold=0.3),
            frame,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("MapTeleport android panel title OCR failed: %s", exc)
        return False
    if detail is None or not getattr(detail, "hit", False):
        logger.warning(
            "MapTeleport android panel title OCR missed: target=%s",
            teleport_point.name if teleport_point else "",
        )
        return False
    texts = [text for _rect, text in _ocr_detail_items(detail)]
    if any(_poi_name_matches(text, target_names) for text in texts):
        return True
    logger.warning(
        "MapTeleport android panel title mismatch: target=%s names=%s texts=%s",
        teleport_point.name if teleport_point else "",
        target_names,
        texts[:8],
    )
    return False


def _android_click_map_icon(context: Context) -> bool:
    """在小地图圆形区域（中心 145,115，半径 70）内随机取点点击打开地图。"""
    angle = random.uniform(0.0, math.tau)
    distance = math.sqrt(random.random()) * _ANDROID_MAP_ICON_RADIUS
    x = _ANDROID_MAP_ICON_CENTER[0] + math.cos(angle) * distance
    y = _ANDROID_MAP_ICON_CENTER[1] + math.sin(angle) * distance
    try:
        click_point(context.tasker.controller, x, y, delay=0.01)
    except Exception as exc:  # noqa: BLE001
        logger.error("MapTeleport android map icon click failed: %s", exc)
        return False
    logger.info(
        "MapTeleport android map icon clicked: center=%s radius=%.1f point=(%.1f,%.1f)",
        _ANDROID_MAP_ICON_CENTER,
        _ANDROID_MAP_ICON_RADIUS,
        x,
        y,
    )
    return True


def _android_click_map_index_button(context: Context) -> bool:
    """模板识别右下角地图索引按钮（地图+放大镜图标）并点击。"""
    frame = _wait_screen_still(context, max_wait=3.0)
    if frame is None:
        return False
    template = _load_template(MAP_INDEX_ANDROID_TEMPLATE)
    match = _match_template_greenmask(
        frame,
        _ANDROID_INDEX_ICON_ROI,
        template,
        threshold=0.7,
    )
    if match is None:
        logger.warning("MapTeleport android map index icon not found")
        return False
    box, score = match
    logger.info(
        "MapTeleport android map index icon matched: box=%s score=%.3f",
        box,
        score,
    )
    return _click_recognized_rect(context, box, scale=0.5)


def _android_click_area_next(
    context: Context,
    frame: Any | None = None,
) -> bool:
    """模板识别切换地区按钮的向右三角（排除向左的折叠箭头）。"""
    if frame is None:
        frame = _wait_screen_still(context, max_wait=3.0)
    if frame is None:
        return False
    template = _load_template(AREA_NEXT_ANDROID_TEMPLATE)
    match = _match_template_greenmask(
        frame,
        _ANDROID_AREA_NEXT_ROI,
        template,
        threshold=0.75,
    )
    if match is None:
        logger.warning("MapTeleport android area next triangle not found")
        return False
    box, score = match
    logger.info(
        "MapTeleport android area next triangle matched: box=%s score=%.3f",
        box,
        score,
    )
    return _click_recognized_rect(context, box, scale=0.5)


def _android_click_index_close_x(context: Context) -> bool:
    """地图索引面板右上角关闭「×」：优先 OCR，失败后用圆形 X 模板兜底。"""
    frame = _wait_screen_still(context, max_wait=2.0)
    if frame is None:
        return False
    rect = None
    try:
        detail = context.run_recognition_direct(
            JRecognitionType.OCR,
            JOCR(
                roi=tuple(_ANDROID_INDEX_CLOSE_X_ROI),
                expected=_CLOSE_X_TEXTS,
                threshold=0.3,
            ),
            frame,
        )
        if detail is not None and getattr(detail, "hit", False):
            rect = _detail_box(detail)
        else:
            logger.debug("MapTeleport android index close X OCR missed, try template")
    except Exception as exc:  # noqa: BLE001
        logger.warning("MapTeleport android index close X OCR failed: %s", exc)

    if rect is not None:
        logger.info("MapTeleport android index close X OCR box=%s", rect)
        return _click_recognized_rect(context, rect, scale=0.5)

    template = _load_template(CLOSE_X_ANDROID_TEMPLATE)
    matched, score, x, y = _match_template(
        frame,
        _ANDROID_INDEX_CLOSE_X_ROI,
        template,
        threshold=0.9,
    )
    if not matched:
        logger.warning(
            "MapTeleport android index close X OCR missed and template missed: score=%.3f",
            score,
        )
        return False
    box = [x, y, int(template.shape[1]), int(template.shape[0])]
    logger.info(
        "MapTeleport android index close X template matched: box=%s score=%.3f",
        box,
        score,
    )
    return _click_recognized_rect(context, box, scale=0.5)


def _run_android_map_teleport_flow(
    context: Context,
    teleport_point: TeleportPoint,
    *,
    ocr_threshold: float = DEFAULT_OCR_THRESHOLD,
    action_delay: float = DEFAULT_ACTION_DELAY,
    max_area_switches: int = DEFAULT_MAX_AREA_SWITCHES,
) -> bool:
    """Android 端地图传送：手动点击式布局（右侧地图索引面板 + 居中准星 + 传送按钮）。"""
    if not _ensure_in_world(context):
        _notify(context, "地图传送失败：当前未确认处于大世界界面")
        return False

    if not _android_click_map_icon(context):
        _notify(context, "地图传送失败：点击地图图标失败")
        return False
    time.sleep(1.2)
    _wait_screen_still(context, max_wait=4.0)

    if not _android_click_map_index_button(context):
        _notify(context, "地图传送失败：点击地图索引失败")
        return False
    time.sleep(0.9)
    if (
        _wait_ocr_text(
            context,
            "地图索引",
            _ANDROID_INDEX_TITLE_ROI,
            threshold=ocr_threshold,
            max_wait=4.0,
        )
        is None
    ):
        _notify(context, "地图传送失败：未进入地图索引")
        return False

    area_found = False
    for _attempt in range(max_area_switches):
        if _is_stopping(context):
            return False
        frame = _wait_screen_still(context, max_wait=2.5)
        if _ocr_match(
            context, frame, teleport_point.area_name, _ANDROID_AREA_NAME_ROI,
            threshold=ocr_threshold,
        ) is not None:
            area_found = True
            break
        if not _android_click_area_next(context, frame):
            _notify(context, "地图传送失败：未识别到切换地区按钮")
            return False
        time.sleep(action_delay)
    if not area_found:
        _notify(context, "地图传送失败：未找到地区 %s" % teleport_point.area_name)
        return False
    logger.info("MapTeleport android area matched: %s", teleport_point.area_name)

    frame = _wait_screen_still(context, max_wait=3.0)
    detail = _ocr_match(
        context, frame, teleport_point.selection_name, _ANDROID_SELECTION_ROI,
        threshold=min(ocr_threshold, 0.35),
    )
    selection_clicked = False
    if detail is not None:
        rect = _detail_box(detail)
        if rect is not None:
            selection_clicked = _click_recognized_rect(context, rect, scale=0.5)
        else:
            logger.warning(
                "MapTeleport android selection OCR box missing: %s",
                teleport_point.selection_name,
            )
    if not selection_clicked:
        logger.warning(
            "MapTeleport android selection OCR missed, use row arrow recognition: %s",
            teleport_point.selection_name,
        )
        if not _android_click_selection_row(
            context,
            teleport_point.selection_name,
            frame,
        ):
            _notify(context, "地图传送失败：未找到主选项")
            return False
    time.sleep(0.9)

    icon_template = _load_template(teleport_point.icon_path)
    target_index = max(1, int(teleport_point.icon_index))
    if not _click_android_teleport_icon(
        context,
        icon_template,
        target_index,
        target_id=teleport_point.id,
    ):
        _notify(context, "地图传送失败：未找到第 %s 个传送图标" % target_index)
        return False

    if not _android_click_index_close_x(context):
        _notify(context, "地图传送失败：未识别到关闭地图索引按钮")
        return False
    time.sleep(0.7)
    if not _android_click_map_center(context):
        _notify(context, "地图传送失败：未识别到地图中心标记")
        return False
    time.sleep(0.8)
    detail = _wait_ocr_text(
        context, "传送", _ANDROID_TELEPORT_BTN_ROI,
        threshold=ocr_threshold, max_wait=1.8,
    )
    if detail is None:
        # 重叠兴趣点：从弹出的标签列表中选择与目标地点匹配的标签（不能盲点最上方，
        # 否则低阈值 OCR 会把旁边的地图图标当文本点中，传送到「音霸魔王」等错误地点）
        if not _android_click_poi_label(context, teleport_point=teleport_point):
            _notify(context, "地图传送失败：未识别到右侧兴趣点标签")
            return False
        time.sleep(0.8)
        detail = _wait_ocr_text(
            context, "传送", _ANDROID_TELEPORT_BTN_ROI,
            threshold=ocr_threshold, max_wait=2.5,
        )
    if detail is None:
        if not _android_click_map_center(context):
            _notify(context, "地图传送失败：未识别到地图中心标记")
            return False
        time.sleep(0.5)
        if not _android_click_poi_label(context, teleport_point=teleport_point):
            _notify(context, "地图传送失败：未识别到右侧兴趣点标签")
            return False
        time.sleep(0.8)
        detail = _wait_ocr_text(
            context, "传送", _ANDROID_TELEPORT_BTN_ROI,
            threshold=ocr_threshold, max_wait=2.5,
        )
    if detail is None:
        detail = _wait_ocr_text(
            context, "傳送", _ANDROID_TELEPORT_BTN_ROI,
            threshold=ocr_threshold, max_wait=1.0,
        )
    if detail is None:
        _notify(context, "地图传送失败：未找到传送按钮")
        return False

    rect = _detail_box(detail)
    if rect is None:
        frame = _wait_screen_still(context, max_wait=2.0)
        if frame is not None:
            for text_candidate in ("传送", "傳送"):
                retry = _ocr_match(
                    context,
                    frame,
                    text_candidate,
                    _ANDROID_TELEPORT_BTN_ROI,
                    threshold=min(ocr_threshold, 0.3),
                )
                if retry is not None:
                    rect = _detail_box(retry)
                    if rect is not None:
                        break
    if rect is None:
        _notify(context, "地图传送失败：未获取到传送按钮识别框")
        return False
    title_frame = _wait_screen_still(context, max_wait=1.5)
    if title_frame is not None and not _android_panel_title_matches(
        context, title_frame, teleport_point
    ):
        _notify(context, "地图传送失败：目标地点校验不一致")
        return False
    if not _click_recognized_rect(context, rect, scale=0.5):
        _notify(context, "地图传送失败：点击传送按钮失败")
        return False
    time.sleep(1.2)
    _notify(context, "地图传送已触发：%s" % teleport_point.name)
    return True


def run_map_teleport_flow(
    context: Context | None,
    teleport_point_id: str,
    *,
    points_file: str = DEFAULT_TELEPORT_POINTS_FILE,
    template_threshold: float = DEFAULT_TEMPLATE_THRESHOLD,
    ocr_threshold: float = DEFAULT_OCR_THRESHOLD,
    max_area_switches: int = DEFAULT_MAX_AREA_SWITCHES,
    action_delay: float = DEFAULT_ACTION_DELAY,
) -> bool:
    teleport_point = load_teleport_point(
        teleport_point_id,
        points_file=points_file,
    )
    logger.info(
        "MapTeleport flow resolved: id=%s name=%s area=%s icon_index=%s point=%s",
        teleport_point.id,
        teleport_point.name,
        teleport_point.area_name,
        teleport_point.icon_index,
        teleport_point.point,
    )

    message = (
        "准备使用地图传送：%s（%s，第 %s 个）"
        % (teleport_point.name, teleport_point.area_name, teleport_point.icon_index)
    )
    _notify(context, message)

    if context is None:
        logger.error("MapTeleport needs Maa context to operate UI")
        return False

    if sys.platform == "android":
        ok = _run_android_map_teleport_flow(
            context,
            teleport_point,
            ocr_threshold=ocr_threshold,
            action_delay=action_delay,
            max_area_switches=max_area_switches,
        )
        if not ok and not _is_stopping(context):
            # 失败时不要停留在打开的地图/索引/列表界面，交给公共场景退出流程
            # （SceneExitDefault 已支持圆形 X 模板）退回大世界，避免后续任务卡死。
            logger.warning("MapTeleport android flow failed, recovering to world")
            try:
                _ensure_in_world(context)
            except Exception as exc:  # noqa: BLE001
                logger.warning("MapTeleport android recovery failed: %s", exc)
        return ok

    controller = context.tasker.controller
    map_index_icon_template = _load_template(MAP_INDEX_ICON_TEMPLATE)
    area_next_template = _load_template(AREA_NEXT_BTN_TEMPLATE)
    sub_selection_btn_template = _load_template(SUB_SELECTION_BTN_TEMPLATE)

    if not _ensure_in_world(context):
        _notify(context, "地图传送失败：当前未确认处于大世界界面")
        return False

    if not _press_key_action(context, KEY_M):
        _notify(context, "地图传送失败：打开地图按键失败")
        return False
    time.sleep(DEFAULT_POST_MAP_OPEN_DELAY)

    if not _drag_zoom_control(context):
        _notify(context, "地图传送失败：缩放调节失败")
        return False
    
    if not _click_map_index(context, map_index_icon_template, template_threshold):
        _notify(context, "地图传送失败：未找到地图索引按钮")
        return False

    if (
        _wait_ocr_text(
            context,
            "地图索引",
            MAP_INDEX_TITLE_ROI,
            threshold=ocr_threshold,
        )
        is None
    ):
        _notify(context, "地图传送失败：未进入地图索引")
        return False

    if not _switch_to_area(
        context,
        teleport_point.area_name,
        area_next_template,
        template_threshold=template_threshold,
        ocr_threshold=ocr_threshold,
        max_switches=max_area_switches,
        action_delay=action_delay,
    ):
        _notify(context, "地图传送失败：未找到地区 %s" % teleport_point.area_name)
        return False

    if not _click_main_selection(
        context,
        teleport_point.selection_name,
        ocr_threshold=ocr_threshold,
    ):
        _notify(context, "地图传送失败：未找到主选项")
        return False

    time.sleep(action_delay)

    if not _click_teleport_icon(
        context,
        sub_selection_btn_template,
        teleport_point.icon_path,
        teleport_point.icon_index,
        template_threshold=template_threshold,
    ):
        _notify(
            context,
            "地图传送失败：未找到第 %s 个传送图标" % teleport_point.icon_index,
        )
        return False

    # 选中传送点后先退出地图指引，再点屏幕中央附近打开最终传送确认框。
    _wait_screen_still(context, max_wait=5.0)
    if not _press_key_action(context, KEY_ESC):
        _notify(context, "地图传送失败：退出地图按键失败")
        return False
    time.sleep(DEFAULT_FINAL_CONFIRM_DELAY)
    if not _click_rect_action(
        context,
        [TELEPORT_CONFIRM_POINT[0] - 1, TELEPORT_CONFIRM_POINT[1] - 1, 2, 2],
    ):
        _notify(context, "地图传送失败：确认传送点击失败")
        return False

    if not _click_teleport_button(context, teleport_point.icon_path, ocr_threshold=ocr_threshold):
        _notify(context, "地图传送失败：未找到传送按钮")
        return False

    # 点击“传送”后交给通用加载节点等待，加载图消失即返回。
    time.sleep(action_delay)
    if not _wait_teleport_loading(context):
        _notify(context, "地图传送失败：等待传送加载结束失败")
        return False

    _notify(context, "地图传送流程已完成：%s" % teleport_point.name)
    return True


if AgentServer is not None and CustomAction is not None:

    @AgentServer.custom_action("map_teleport_to_point")
    class MapTeleportToPointAction(CustomAction):
        def run(
            self, context: Context, argv: CustomAction.RunArg
        ) -> CustomAction.RunResult:
            try:
                params = parse_params(argv.custom_action_param)
                teleport_point_id = str(
                    params.get("teleport_point_id", params.get("teleport_id", ""))
                ).strip()
                if not teleport_point_id:
                    raise ValueError("teleport_point_id is required")
                points_file = str(
                    params.get("teleport_points_file", DEFAULT_TELEPORT_POINTS_FILE)
                ).strip()
                template_threshold = float(
                    params.get("template_threshold", DEFAULT_TEMPLATE_THRESHOLD)
                )
                ocr_threshold = float(
                    params.get("ocr_threshold", DEFAULT_OCR_THRESHOLD)
                )
                max_area_switches = int(
                    params.get("max_area_switches", DEFAULT_MAX_AREA_SWITCHES)
                )
                action_delay = float(params.get("action_delay", DEFAULT_ACTION_DELAY))
            except Exception as exc:
                logger.error("MapTeleportToPoint param invalid: %s", exc)
                _notify(context, "地图传送失败：参数无效（%s）" % exc)
                return CustomAction.RunResult(success=False)

            try:
                success = run_map_teleport_flow(
                    context,
                    teleport_point_id,
                    points_file=points_file,
                    template_threshold=template_threshold,
                    ocr_threshold=ocr_threshold,
                    max_area_switches=max_area_switches,
                    action_delay=action_delay,
                )
            except Exception as exc:
                logger.exception("MapTeleportToPoint failed: %s", exc)
                _notify(context, "地图传送失败：%s" % exc)
                return CustomAction.RunResult(success=False)
            return CustomAction.RunResult(success=success)
