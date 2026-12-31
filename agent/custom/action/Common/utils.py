"""Shared input helpers.

Input classification used across the Android port:

* point / absolute target (OCR box, Click target, Alt+Click) -> tap:
  :func:`click_rect` / :func:`click_rect_multiple`.
* camera / view relative movement (dx, dy) -> one-finger drag:
  :func:`look_relative` (Android, contact 7, random start in X 640..1000 / Y 120..390, ±5px between starts).
* drag / scroll / slider -> ``post_swipe`` or the ``android_scroll`` action.
* long press -> ``post_touch_down``, sleep(duration), ``post_touch_up``.

Never send a point move as a camera drag, and never send a camera move as a
tap: the mobile client ignores mouse movement but reacts to both taps and
drags differently.
"""

import cv2
import json
import math
import random
import sys
import time
import numpy as np


def load_params(custom_action_param) -> dict:
    """兼容 None / dict / JSON 字符串（含 "null"、"{}"）的 custom_action_param 解析。

    统一收敛为 dict：无论 MaaFramework 传入的是 None、dict、JSON 字符串
    还是非法字符串，返回值永远是 dict，下游 .get() 不会崩溃。
    """
    if not custom_action_param:
        return {}
    if isinstance(custom_action_param, dict):
        return custom_action_param
    try:
        params = json.loads(custom_action_param)
    except Exception:
        return {}
    return params if isinstance(params, dict) else {}


def get_image(controller):
    job = controller.post_screencap()
    job.wait()
    img = controller.cached_image
    return img


# Dedicated contact for point taps.  Contact 0 is the joystick, 1-4 are the
# rhythm lanes, 5-6 fishing, 7 camera look, 8-15 keyboard taps.  Contact 4 is
# only used by rhythm lane 3, which never runs at the same time as a UI tap.
TAP_CONTACT = 4

# Human-like tap rate limit: minimum interval >= 0.1s and average movement
# speed <= 1500 px/s between consecutive taps (prevents fast large jumps).
MIN_TAP_INTERVAL_SEC = 0.1
MAX_TAP_SPEED_PX_PER_SEC = 1500.0
_last_tap_monotonic = 0.0
_last_tap_pos = None


def wait_tap_interval(x=None, y=None) -> None:
    """Enforce human-like 0.1s + 1500px/s speed limit before a tap at (x, y)."""
    global _last_tap_monotonic, _last_tap_pos
    required = MIN_TAP_INTERVAL_SEC
    if x is not None and y is not None and _last_tap_pos is not None:
        dist = math.hypot(x - _last_tap_pos[0], y - _last_tap_pos[1])
        required = max(required, dist / MAX_TAP_SPEED_PX_PER_SEC)
    elapsed = time.monotonic() - _last_tap_monotonic
    if elapsed < required:
        time.sleep(required - elapsed)
    _last_tap_monotonic = time.monotonic()
    _last_tap_pos = (x, y) if x is not None and y is not None else None


def inner_rect(rect, scale=0.5):
    """把矩形缩到中心 scale 比例（默认一半）：[x+w/4, y+h/4, w/2, h/2]。"""
    x, y, w, h = [int(round(float(v))) for v in rect]
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    nx = x + (w - nw) // 2
    ny = y + (h - nh) // 2
    return [nx, ny, nw, nh]


def random_point_in_rect(rect):
    """矩形内随机取点（X、Y 分别独立随机）；用于 Python 自定义动作内部点击。"""
    x, y, w, h = [float(v) for v in rect]
    rx = random.random()
    ry = random.random()
    px = int(round(x + rx * max(0.0, w - 1)))
    py = int(round(y + ry * max(0.0, h - 1)))
    return px, py


def click_point(controller, cx, cy, delay=0.001):
    cx = int(round(cx))
    cy = int(round(cy))
    wait_tap_interval(cx, cy)
    if sys.platform == "android":
        # Point tap: do not use contact 0 (joystick) and do not send a relative
        # move.  The down/up pair under its own contact keeps taps independent
        # from a held joystick or camera drag.
        controller.post_touch_down(cx, cy, TAP_CONTACT).wait()
        time.sleep(delay)
        controller.post_touch_up(TAP_CONTACT).wait()
        return
    controller.post_touch_move(cx, cy).wait()  # 先移动鼠标位置到目标点，再执行点击
    time.sleep(delay)
    controller.post_touch_down(cx, cy).wait()
    time.sleep(delay)
    controller.post_touch_up().wait()


def click_rect(controller, rect, delay=0.001):
    """点击 rect 中心（MaaFW 流水线 Click 对矩形目标自带随机，这里只给自定义动作使用）。"""
    x, y, w, h = rect
    cx = x + w // 2
    cy = y + h // 2
    click_point(controller, cx, cy, delay)


def click_rect_random(controller, rect, delay=0.001, scale=0.5):
    """Python 自定义动作内部固定矩形点击：缩到中心一半安全区 + 矩形内随机。"""
    safe = inner_rect(rect, scale)
    cx, cy = random_point_in_rect(safe)
    click_point(controller, cx, cy, delay)


def log_fallback_click(source: str, detail: str = "") -> None:
    """记录一次 Python 自定义动作里的兜底点击（统一 FALLBACK_CLICK 日志标记）。"""
    try:
        from utils.logger import logger

        logger.info("FALLBACK_CLICK source=%s detail=%s", source, detail)
    except Exception:
        pass


# Android 视角拖动起点允许区域：X 640..1000、Y 120..390；相邻两次起点随机偏移 ±5px
_LOOK_START_MIN_X = 640
_LOOK_START_MAX_X = 1000
_LOOK_START_MIN_Y = 120
_LOOK_START_MAX_Y = 390
_LOOK_START_STEP = 5
_last_look_start = None


def _next_look_start():
    """返回 Android 视角拖动起点：首次在区域内随机，之后相对上次随机 ±5px。"""
    global _last_look_start
    if _last_look_start is None:
        x = random.randint(_LOOK_START_MIN_X, _LOOK_START_MAX_X)
        y = random.randint(_LOOK_START_MIN_Y, _LOOK_START_MAX_Y)
    else:
        px, py = _last_look_start
        x = max(
            _LOOK_START_MIN_X,
            min(_LOOK_START_MAX_X, px + random.randint(-_LOOK_START_STEP, _LOOK_START_STEP)),
        )
        y = max(
            _LOOK_START_MIN_Y,
            min(_LOOK_START_MAX_Y, py + random.randint(-_LOOK_START_STEP, _LOOK_START_STEP)),
        )
    _last_look_start = (x, y)
    return x, y


def look_relative(controller, dx: int, dy: int, steps: int = 16,
                  duration: float = 0.25, contact: int = 7) -> None:
    """Rotate the camera.

    Desktop: relative mouse move, exactly as the Windows pipeline expects.
    Android: the mobile client has no mouse-look, so drag a finger starting in
    X 640..1000 / Y 120..390 (random start; each next start jitters ±5px from
    the previous one); gesture points are clipped to the 1280x720 display.
    Contact 7 is reserved for the camera so it can run while the joystick
    (contact 0) or fishing A/D (5/6) is held.
    """
    if sys.platform != "android":
        controller.post_relative_move(int(dx), int(dy)).wait()
        return
    dx = int(dx)
    dy = int(dy)
    if dx == 0 and dy == 0:
        return
    steps = max(1, int(steps))
    x0, y0 = _next_look_start()
    controller.post_touch_down(x0, y0, contact).wait()
    time.sleep(0.03)
    for i in range(1, steps + 1):
        # 拖动轨迹逐点裁切到 1280x720 内，越界时贴边不发送非法坐标
        x = max(0, min(1279, x0 + int(round(dx * i / steps))))
        y = max(0, min(719, y0 + int(round(dy * i / steps))))
        controller.post_touch_move(x, y, contact).wait()
        time.sleep(duration / steps)
    controller.post_touch_up(contact).wait()


def click_rect_multiple(controller, rect, repeat=3):
    """点击多次以确保可靠性（Android 仍走独立触点；受 0.1s 全局点击间隔限制）"""
    x, y, w, h = rect
    cx = x + w // 2
    cy = y + h // 2
    for _ in range(repeat):
        click_point(controller, cx, cy, 0.05)


def match_template_in_region(
    img, region, template, min_similarity=0.8, green_mask=False
):
    if img is None or not isinstance(img, np.ndarray):
        return False, 0.0, 0, 0

    x1, y1, w, h = region
    x2, y2 = x1 + w, y1 + h

    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return False, 0.0, 0, 0

    roi = img[y1:y2, x1:x2]

    if len(roi.shape) == 3 and roi.shape[2] == 4:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGRA2BGR)

    if green_mask:
        lower_green = np.array([0, 255, 0], dtype=np.uint8)
        upper_green = np.array([0, 255, 0], dtype=np.uint8)
        mask = cv2.bitwise_not(cv2.inRange(template, lower_green, upper_green))
        res = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED, mask=mask)

    else:
        res = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)

    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    res[(res < -1e-6) | (res > 1.0 + 1e-6)] = -1.0
    np.clip(res, 0.0, 1.0, out=res)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

    if max_val >= min_similarity:
        return True, max_val, x1 + max_loc[0], y1 + max_loc[1]
    return False, max_val, 0, 0
