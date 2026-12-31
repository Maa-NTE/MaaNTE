"""Android 游戏内时间调整工具。

界面：手机菜单 -> 时间系统。时间系统是 24 小时制圆盘：顶部 12:00，右侧 18:00，
底部 0:00，左侧 6:00；圆心约 (639, 340)，滑块轨道半径约 161px。
当前时间用白色圆点表示，目标时间用黄色圆点 / 粉色弧线表示，调整后点右下角「确认」。

重要经验：
- 只能沿圆环轨迹拖动滑块（手指必须贴着轨道），直线拖动或偏离轨道会拖不动；
- 点击「确认」后游戏会播放数秒昼夜快进动画（标题栏/底栏隐藏），要等动画结束再读时间并关闭；
- MaaFramework 的 tasker.controller 代理在每次访问后会被替换，任何 controller 都必须在
  使用前即时获取并只在一次连续调用内使用，跨函数持有旧 controller 会崩溃（SIGSEGV）。
"""

from __future__ import annotations

import math
import random
import re
import sys
import time

import cv2
import numpy as np

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context
from maa.pipeline import JOCR, JRecognitionType

from utils.logger import logger
from utils.maafocus import PrintT

from .utils import (
    click_rect,
    click_rect_random,
    get_image,
    inner_rect,
    load_params,
    log_fallback_click,
    match_template_in_region,
    wait_tap_interval,
)
from ..Navi.resource_paths import resource_base_path

# 时间系统界面中央的「当前时间 > 目标时间」文本
TIME_ROI = [560, 310, 160, 60]
# 左上角「时间系统」标题
TIME_SCREEN_ROI = [45, 20, 240, 60]
# 手机菜单里「时间系统」图标和文字所在的小块区域（OCR 兜底）
PHONE_TIME_APP_ROI = [1115, 375, 105, 95]
# 手机菜单里「时间系统」应用图标模板
PHONE_APP_TEMPLATE = "image/Common/Button/TimeSystemApp.png"
PHONE_APP_SEARCH_ROI = (1040, 340, 240, 200)
# 右下角「确认」按钮
CONFIRM_ROI = [960, 635, 300, 80]
PHONE_ICON = (1219, 44)
PHONE_ICON_TEMPLATE = "image/Common/Button/InWorld/PhoneAndroid.png"
PHONE_ICON_SEARCH_ROI = [1160, 15, 120, 70]
PHONE_ICON_THRESHOLD = 0.75
TIME_APP_ICON = (1164, 409)
TIME_CLOSE_X = (1196, 47)
# 右上角圆形关闭 X：OCR 优先，失败后模板兜底（与 SceneExitDefault / MapTeleport 共用）
CLOSE_X_ROI = [1150, 0, 130, 140]
CLOSE_X_TEXTS = ["×", "✕", "✖", "╳", "^\\s*[xX]\\s*$", "关闭", "關閉"]
CLOSE_X_TEMPLATE_REL = "image/map_teleport/MapTeleportCloseX.png"
# 手机面板占右侧，面板外左侧任意位置（X < 850、Y 任意）都能点掉手机菜单
PHONE_OUTSIDE_RECT = [0, 0, 850, 720]
# 表盘圆心/默认半径（实测 1280x720：圆心 y=340，滑块轨道半径约 161.5px）
DIAL_CENTER = (639, 340)
DIAL_DEFAULT_RADIUS = 161.5
# 确认后等待时间快进动画结束、中央时间数字稳定的最长采样时间与采样间隔
CONFIRM_STABLE_TIMEOUT = 14.0
CONFIRM_READ_INTERVAL = 0.5
# 关闭时间系统/手机菜单：低帧率下点击生效慢，放宽步数并连续两次确认已回大世界
CLOSE_MAX_STEPS = 10
CLOSE_CLEAN_CONFIRM = 2
CLOSE_SETTLE_DELAY = 1.6
# 任务追踪会锁定游戏内时间：拖动滑块时提示「当前任务时间已锁定，如需变更，请先取消任务追踪」
LOCK_TOAST_ROI = [200, 320, 880, 90]
LOCK_TOAST_EXPECTED = [
    "当前任务时间已锁定",
    "當前任務時間已鎖定",
    "任务时间已锁定",
    "任務時間已鎖定",
]
# 世界 HUD 任务按钮（打开任务面板取消追踪）与面板右上角关闭 X
QUEST_ICON = (45, 155)
QUEST_ICON_TEMPLATE = "image/Common/Button/InWorld/QuestAndroid.png"
QUEST_ICON_SEARCH_ROI = [0, 110, 100, 90]
QUEST_ICON_THRESHOLD = 0.8
QUEST_CLOSE_X = (1200, 47)
# 任务面板右下角的「取消追踪 / 任务追踪」按钮
QUEST_UNTRACK_ROI = [940, 620, 320, 90]
QUEST_UNTRACK_EXPECTED = ["取消追踪", "取消追蹤", "停止追踪", "停止追蹤"]
PLAYABLE_START_HOUR = 3
# 游戏内时间流速约 1 游戏小时/分钟，寻路到鼓台约需 2 分钟；开始时间晚于 11:00 时
# 到达时可能已过 15:00 打烊，因此安全窗口取 03:00-11:00，默认调到 08:00
PLAYABLE_END_HOUR = 11
TARGET_HOUR = 8

_phone_app_template_cache = None
_template_cache = {}


def _load_template(relative_path: str):
    if relative_path not in _template_cache:
        path = resource_base_path() / relative_path
        template = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if template is None:
            logger.warning("adjust_game_time: template not found: %s", path)
        _template_cache[relative_path] = template
    return _template_cache[relative_path]


def _load_phone_app_template():
    global _phone_app_template_cache
    if _phone_app_template_cache is None:
        _phone_app_template_cache = _load_template(PHONE_APP_TEMPLATE)
    return _phone_app_template_cache


def _fresh_controller(context: Context):
    """即时获取 controller 代理：Maa Agent 每次访问都会替换原生代理，不能长期缓存。"""
    return context.tasker.controller


def _fresh_image(context: Context):
    return get_image(_fresh_controller(context))


def _tap(context: Context, x: int, y: int) -> None:
    click_rect(_fresh_controller(context), [int(x) - 1, int(y) - 1, 2, 2], 0.005)


def _click_rect_maafw(context: Context, rect) -> bool:
    """把识别框安全区交给 MaaFW Click（矩形内随机），带统一点击限速。"""
    rect = [int(v) for v in rect]
    wait_tap_interval(rect[0] + rect[2] / 2.0, rect[1] + rect[3] / 2.0)
    node_name = "__GameTimeClick"
    try:
        result = context.run_action(
            node_name,
            pipeline_override={
                node_name: {
                    "action": {"type": "Click", "param": {"target": rect}},
                    "pre_delay": 0,
                    "post_delay": 0,
                    "rate_limit": 0,
                }
            },
        )
    except Exception as exc:
        logger.warning("adjust_game_time click action failed: rect=%s error=%s", rect, exc)
        return False
    return result is not None


def _match_box(img, roi, template, threshold, green_mask=False):
    if img is None or img.size == 0 or template is None:
        return None
    try:
        found, score, x, y = match_template_in_region(
            img,
            list(roi),
            template,
            min_similarity=threshold,
            green_mask=green_mask,
        )
    except Exception as exc:
        logger.debug("adjust_game_time template match failed: %s", exc)
        return None
    if not found:
        return None
    return [int(x), int(y), int(template.shape[1]), int(template.shape[0])], float(score)


def _click_recognized(context: Context, box, fallback_xy, source: str) -> bool:
    """识别框命中 → 中心一半安全区 MaaFW Click 随机；未命中/失败才固定点不随机兜底并记日志。"""
    if box is not None:
        if _click_rect_maafw(context, inner_rect(box, scale=0.5)):
            return True
        logger.warning(
            "adjust_game_time click recognized failed: source=%s box=%s, fallback fixed tap",
            source,
            box,
        )
    log_fallback_click(
        source,
        "recognition missed/failed, fallback fixed tap (%s,%s)" % tuple(fallback_xy),
    )
    _tap(context, *fallback_xy)
    return False


def _ocr_detail(context: Context, img, roi, expected=None, threshold=0.4):
    if img is None or img.size == 0:
        return None
    try:
        kwargs = {"roi": [int(v) for v in roi]}
        if expected:
            kwargs["expected"] = expected
            kwargs["threshold"] = threshold
        detail = context.run_recognition_direct(
            JRecognitionType.OCR, JOCR(**kwargs), img
        )
    except Exception as exc:
        logger.debug("time OCR failed: %s", exc)
        return None
    if detail is None or not detail.hit or detail.best_result is None:
        return None
    return detail.best_result


def _ocr_text(context: Context, img, roi) -> str:
    best = _ocr_detail(context, img, roi)
    if best is None:
        return ""
    return getattr(best, "text", "") or ""


def _box_xywh(box):
    if box is None:
        return None
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        return [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
    if all(hasattr(box, k) for k in ("x", "y", "w", "h")):
        return [int(box.x), int(box.y), int(box.w), int(box.h)]
    return None


def read_game_time(context: Context, img):
    best = _ocr_detail(context, img, TIME_ROI)
    if best is None:
        return None
    text = getattr(best, "text", "") or ""
    m = re.search(r"(\d{1,2})\s*[:：]\s*(\d{2})", text)
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2))
    if 0 <= hour <= 24 and 0 <= minute <= 59:
        return hour % 24, minute
    return None


def is_time_screen(context: Context, img) -> bool:
    return (
        _ocr_detail(
            context,
            img,
            TIME_SCREEN_ROI,
            expected=["时间系统", "時間系統", "Time System"],
            threshold=0.45,
        )
        is not None
    )


def is_phone_menu(context: Context, img) -> bool:
    if img is None or img.size == 0:
        return False
    if (
        _ocr_detail(
            context,
            img,
            PHONE_TIME_APP_ROI,
            expected=["时间系统", "時間系統", "Time System"],
            threshold=0.35,
        )
        is not None
    ):
        return True
    template = _load_phone_app_template()
    if template is None:
        return False
    x, y, w, h = PHONE_APP_SEARCH_ROI
    H, W = img.shape[:2]
    x1 = min(W, x + w)
    y1 = min(H, y + h)
    if x1 - x < template.shape[1] or y1 - y < template.shape[0]:
        return False
    try:
        res = cv2.matchTemplate(
            img[y:y1, x:x1], template, cv2.TM_CCOEFF_NORMED
        )
        _, max_val, _, _ = cv2.minMaxLoc(res)
    except Exception as exc:
        logger.debug("adjust_game_time: phone template match failed: %s", exc)
        return False
    return float(max_val) >= 0.78


def _time_app_box(context: Context, img):
    """手机菜单「时间系统」图标框：模板优先，其次 OCR 文字框，均未命中返回 None。"""
    template = _load_phone_app_template()
    matched = _match_box(img, PHONE_APP_SEARCH_ROI, template, 0.78)
    if matched is not None:
        return matched[0]
    best = _ocr_detail(
        context,
        img,
        PHONE_TIME_APP_ROI,
        expected=["时间系统", "時間系統", "Time System"],
        threshold=0.35,
    )
    if best is not None:
        return _box_xywh(getattr(best, "box", None))
    return None


def _click_time_app(context: Context, img=None) -> None:
    if img is None:
        img = _fresh_image(context)
    _click_recognized(
        context,
        _time_app_box(context, img),
        TIME_APP_ICON,
        "game_time.time_app_icon",
    )


def _click_phone_icon(context: Context) -> None:
    img = _fresh_image(context)
    matched = _match_box(
        img,
        PHONE_ICON_SEARCH_ROI,
        _load_template(PHONE_ICON_TEMPLATE),
        PHONE_ICON_THRESHOLD,
        green_mask=True,
    )
    _click_recognized(
        context,
        matched[0] if matched is not None else None,
        PHONE_ICON,
        "game_time.phone_icon",
    )


def _click_quest_icon(context: Context) -> None:
    img = _fresh_image(context)
    matched = _match_box(
        img,
        QUEST_ICON_SEARCH_ROI,
        _load_template(QUEST_ICON_TEMPLATE),
        QUEST_ICON_THRESHOLD,
    )
    _click_recognized(
        context,
        matched[0] if matched is not None else None,
        QUEST_ICON,
        "game_time.quest_icon",
    )


def _close_x_box(context: Context, img):
    """右上角关闭 X：OCR 优先，失败后圆形 X 模板兜底。"""
    best = _ocr_detail(context, img, CLOSE_X_ROI, expected=CLOSE_X_TEXTS, threshold=0.3)
    if best is not None:
        box = _box_xywh(getattr(best, "box", None))
        if box is not None:
            return box
    matched = _match_box(
        img,
        CLOSE_X_ROI,
        _load_template(CLOSE_X_TEMPLATE_REL),
        0.78,
    )
    return matched[0] if matched is not None else None


def _click_close_x_android(context: Context, fallback_xy, source: str) -> None:
    img = _fresh_image(context)
    _click_recognized(
        context,
        _close_x_box(context, img),
        fallback_xy,
        source,
    )


def find_time_knob(img):
    if img is None or img.size == 0:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r = rgb[:, :, 0].astype(int)
    g = rgb[:, :, 1].astype(int)
    b = rgb[:, :, 2].astype(int)
    mask = ((r > 180) & (g > 160) & (b < 130)).astype(np.uint8)
    zone = np.zeros_like(mask)
    zone[120:600, 380:900] = mask[120:600, 380:900]
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(zone, 8)
    best = None
    best_dist = 1e9
    cx0, cy0 = DIAL_CENTER
    for i in range(1, n):
        _x, _y, w, h, area = stats[i]
        if area < 80 or w < 12 or h < 12:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        dist = math.hypot(cx - cx0, cy - cy0)
        if 110 <= dist <= 230 and dist < best_dist:
            best = (cx, cy)
            best_dist = dist
    return best


def ensure_time_screen(context: Context) -> bool:
    img = _fresh_image(context)
    for attempt in range(5):
        if context.tasker.stopping:
            return False
        if is_time_screen(context, img):
            return True
        if is_phone_menu(context, img):
            _click_time_app(context, img)
            time.sleep(2.0)
            img = _fresh_image(context)
            if is_time_screen(context, img):
                return True
            # 手机菜单已打开但没切进时间系统（可能点在动画中），再点一次
            if is_phone_menu(context, img):
                _click_time_app(context, img)
                time.sleep(1.8)
                img = _fresh_image(context)
                if is_time_screen(context, img):
                    return True
            logger.warning(
                "adjust_game_time: phone menu visible but time screen did not open (attempt=%d)",
                attempt + 1,
            )
            continue
        # 手机菜单未打开：点右上角手机图标打开；若之前处于其它全屏界面则先被这次点击关掉
        _click_phone_icon(context)
        time.sleep(1.8)
        img = _fresh_image(context)
        if is_time_screen(context, img):
            return True
    logger.warning("adjust_game_time: phone menu / time system not detected")
    return False


def close_time_system(context: Context) -> bool:
    """关闭时间系统/手机菜单直到确认回到大世界。

    低帧率下点击关闭可能要过几帧才生效，固定 5 步会在刚点完手机菜单外时
    循环耗尽而误报「未关干净」；这里放宽步数，并要求连续两次检测都不在
    时间系统/手机菜单才判定关闭完成。
    """
    clean_checks = 0
    for step in range(CLOSE_MAX_STEPS):
        if context.tasker.stopping:
            return False
        img = _fresh_image(context)
        on_time = is_time_screen(context, img)
        on_phone = False if on_time else is_phone_menu(context, img)
        logger.info(
            "adjust_game_time: close step=%d time_screen=%s phone_menu=%s",
            step + 1,
            on_time,
            on_phone,
        )
        if on_time:
            clean_checks = 0
            _click_close_x_android(context, TIME_CLOSE_X, "game_time.time_close_x")
            time.sleep(CLOSE_SETTLE_DELAY)
            continue
        if on_phone:
            clean_checks = 0
            # 面板外 X < 850、Y 任意整块区域随机，不固定单点
            click_rect_random(
                _fresh_controller(context), PHONE_OUTSIDE_RECT, scale=1.0
            )
            time.sleep(CLOSE_SETTLE_DELAY)
            continue
        # 既不是时间系统也不是手机菜单：已回到大世界；连续确认两次避免过渡帧误判
        clean_checks += 1
        if clean_checks >= CLOSE_CLEAN_CONFIRM:
            return True
        time.sleep(0.4)
    logger.warning("adjust_game_time: failed to close time system cleanly")
    return False


def is_time_locked(context: Context, img) -> bool:
    """时间系统是否提示「当前任务时间已锁定」（有任务在追踪时无法拨动时间盘）。"""
    return (
        _ocr_detail(
            context,
            img,
            LOCK_TOAST_ROI,
            expected=LOCK_TOAST_EXPECTED,
            threshold=0.4,
        )
        is not None
    )


def cancel_quest_tracking(context: Context) -> bool:
    """取消任务追踪：任务追踪会锁定游戏内时间，需要先在任务面板点「取消追踪」。"""
    img = _fresh_image(context)
    if is_time_screen(context, img) or is_phone_menu(context, img):
        close_time_system(context)
    _click_quest_icon(context)
    time.sleep(1.3)
    img = _fresh_image(context)
    detail = _ocr_detail(
        context,
        img,
        QUEST_UNTRACK_ROI,
        expected=QUEST_UNTRACK_EXPECTED,
        threshold=0.4,
    )
    if detail is None:
        logger.warning("adjust_game_time: quest untrack button not found")
        _click_close_x_android(context, QUEST_CLOSE_X, "game_time.quest_close_x")
        time.sleep(0.8)
        return False
    box = _box_xywh(getattr(detail, "box", None))
    if box is not None:
        click_rect(_fresh_controller(context), box, 0.005)
    else:
        log_fallback_click(
            "game_time.cancel_quest_tracking", "OCR box missing, fallback fixed tap (1097,663)"
        )
        _tap(context, 1097, 663)
    time.sleep(1.2)
    _click_close_x_android(context, QUEST_CLOSE_X, "game_time.quest_close_x")
    time.sleep(1.0)
    logger.info("adjust_game_time: quest tracking cancelled")
    return True


def _drag_knob_arc(
    context: Context,
    cx: float,
    cy: float,
    ccx: float,
    ccy: float,
    radius: float,
    start_angle: float,
    target_angle: float,
    *,
    step_deg: float = 7.0,
    swipe_ms: int = 120,
    pause_sec: float = 0.035,
) -> None:
    """沿表盘圆环画弧线拖动黄色滑块（分段短弧 swipe 链）。

    时间系统只接受手指贴着圆环轨道的拖动，起点到终点的直线/一次性长弧都可能失效。
    这里把弧线拆成每段约 7° 的短 swipe（短弦几乎贴着圆环），每段终点作为下一段起点重新按下，
    相当于连续多次沿圆环把滑块往前拨，实测最稳定。
    步长/每段 swipe 时长/停顿只做小幅随机抖动，仍严格沿圆环顺时针并收束到目标角度。
    """
    two_pi = 2.0 * math.pi
    # 实测表盘只响应顺时针（角度增大、时间向后拨）的圆环拖动：逆时针拖动时目标会停在当前时间。
    # 所以一律顺时针从当前角度绕到目标角度，必要时多绕一圈。
    delta = (target_angle - start_angle) % two_pi
    if delta < math.radians(0.5):
        delta = 0.0 if delta < math.radians(0.2) else delta + two_pi
    if delta == 0.0:
        return
    # 步长在基准值附近小幅随机（约 ±0.8°），最终一段用 min(delta, ...) 保证落点精确等于目标角度
    step_deg_jitter = max(3.0, min(9.0, abs(float(step_deg)) + random.uniform(-0.8, 0.8)))
    step = math.radians(step_deg_jitter)
    count = max(1, int(math.ceil(delta / step)))
    swipe_base = int(swipe_ms)
    pause_base = float(pause_sec)
    controller = _fresh_controller(context)
    px = int(round(ccx + radius * math.cos(start_angle)))
    py = int(round(ccy + radius * math.sin(start_angle)))
    for i in range(1, count + 1):
        ang = start_angle + min(delta, i * step)
        nx = int(round(ccx + radius * math.cos(ang)))
        ny = int(round(ccy + radius * math.sin(ang)))
        if nx == px and ny == py:
            continue
        seg_swipe_ms = max(70, min(240, int(round(swipe_base + random.uniform(-18.0, 18.0)))))
        seg_pause_sec = max(
            0.015, min(0.08, pause_base + random.uniform(-0.01, 0.01))
        )
        controller.post_swipe(px, py, nx, ny, seg_swipe_ms).wait()
        time.sleep(seg_pause_sec)
        px, py = nx, ny
    time.sleep(0.3)


def set_time_target(
    context: Context, hour: int, minute: int = 0
) -> bool:
    ccx, ccy = DIAL_CENTER
    hour %= 24
    # 24h 圆盘：0:00 在下，6:00 在左，12:00 在上，18:00 在右
    target_angle = math.radians(90.0 + hour * 15.0 + minute * 0.25)

    confirm = None
    img = None
    attempts = 3
    attempt = 0
    while attempt < attempts:
        img = _fresh_image(context)
        knob = find_time_knob(img)
        if knob is None:
            logger.warning("adjust_game_time: time dial knob not found")
            return False
        cx, cy = knob
        dist = math.hypot(cx - ccx, cy - ccy)
        # 以实测轨道半径为准（滑块中心到表盘圆心的距离），避免沿错误的圆拖动
        radius = dist if 140.0 <= dist <= 185.0 else DIAL_DEFAULT_RADIUS
        start_angle = math.atan2(cy - ccy, cx - ccx)
        logger.info(
            "adjust_game_time: drag arc attempt=%d knob=(%.1f,%.1f) r=%.1f start=%.1fdeg target=%.1fdeg",
            attempt + 1,
            cx,
            cy,
            radius,
            math.degrees(start_angle) % 360.0,
            math.degrees(target_angle) % 360.0,
        )
        _drag_knob_arc(
            context,
            cx,
            cy,
            ccx,
            ccy,
            radius,
            start_angle,
            target_angle,
            step_deg=7.0 if attempt == 0 else 5.0,
            swipe_ms=120 if attempt == 0 else 150,
            pause_sec=0.035,
        )
        time.sleep(1.0)
        img = _fresh_image(context)
        logger.info(
            "adjust_game_time: after drag time_text=%r", _ocr_text(context, img, TIME_ROI)
        )
        confirm = _ocr_detail(
            context, img, CONFIRM_ROI, expected=["确认", "確認", "確定"], threshold=0.4
        )
        if confirm is not None:
            break
        # 拖不动且出现「当前任务时间已锁定」提示：任务追踪会锁时间，先取消追踪再重开时间系统
        if is_time_locked(context, img):
            logger.info(
                "adjust_game_time: time dial locked by quest tracking, cancelling tracking"
            )
            cancel_quest_tracking(context)
            if not ensure_time_screen(context):
                logger.warning(
                    "adjust_game_time: failed to reopen time system after untracking"
                )
                return False
            attempt += 1
            continue
        # 可能已经在目标时间（拖动同一位置不会出现确认按钮）
        now = read_game_time(context, img)
        if now is not None and now[0] == hour and abs(now[1] - minute) <= 3:
            logger.info("adjust_game_time: already at target time %02d:%02d", hour, minute)
            return True
        attempt += 1

    if confirm is None:
        now = read_game_time(context, img) if img is not None else None
        logger.warning(
            "adjust_game_time: confirm button not found after arc drag (now=%s target=%02d:%02d text=%r)",
            now,
            hour,
            minute,
            _ocr_text(context, img, TIME_ROI) if img is not None else "",
        )
        return False

    box = _box_xywh(getattr(confirm, "box", None))
    if box is not None:
        click_rect(_fresh_controller(context), box, 0.005)
    else:
        log_fallback_click(
            "game_time.adjust_time_confirm", "OCR box missing, fallback fixed tap (1125,675)"
        )
        _tap(context, 1125, 675)
    # 点击「确认」后游戏会播放数秒的昼夜快进动画（期间标题栏/底栏隐藏、时间数字滚动），
    # 必须等动画结束回到时间系统界面后再读取时间并关闭界面。
    time.sleep(1.0)
    deadline = time.monotonic() + 14.0
    settled = False
    while time.monotonic() < deadline:
        if context.tasker.stopping:
            return False
        img = _fresh_image(context)
        if is_time_screen(context, img):
            settled = True
            break
        time.sleep(0.5)
    if not settled:
        logger.warning(
            "adjust_game_time: time-lapse animation did not settle in time after confirm"
        )
        return False
    # 标题栏恢复后中央时间数字可能仍在快进动画里滚动：单次 OCR 会把中间值
    # 当成最终时间（例如目标 08:00 却读到 17:35）。持续采样，直到连续两次
    # 读到目标容差内的时间（或超时后按最后一次读数判定失败）。
    stable_deadline = time.monotonic() + CONFIRM_STABLE_TIMEOUT
    now = None
    target_hits = 0
    readings: list[str] = []
    while time.monotonic() < stable_deadline:
        if context.tasker.stopping:
            return False
        img = _fresh_image(context)
        current = read_game_time(context, img)
        if current is not None:
            label = "%02d:%02d" % current
            if not readings or readings[-1] != label:
                readings.append(label)
        if current is not None and current[0] == hour and abs(current[1] - minute) <= 5:
            now = current
            target_hits += 1
            if target_hits >= 2:
                break
        else:
            target_hits = 0
            if current is not None:
                now = current
        time.sleep(CONFIRM_READ_INTERVAL)
    if now is None:
        logger.warning(
            "adjust_game_time: failed to read time after confirm (settled=%s)",
            settled,
        )
        return False
    logger.info(
        "adjust_game_time: applied (settled=%s), now=%02d:%02d readings=%s",
        settled,
        now[0],
        now[1],
        ",".join(readings),
    )
    if now[0] != hour or abs(now[1] - minute) > 5:
        logger.warning(
            "adjust_game_time: time after confirm=%02d:%02d target=%02d:%02d",
            now[0],
            now[1],
            hour,
            minute,
        )
        return False
    return True


def ensure_playable_time(
    context: Context,
    start_hour: int = PLAYABLE_START_HOUR,
    end_hour: int = PLAYABLE_END_HOUR,
    target_hour: int = TARGET_HOUR,
) -> bool:
    if not ensure_time_screen(context):
        logger.warning("ensure_playable_time: failed to open time system")
        # 可能停在手机菜单或其它界面，先清掉残留 UI，避免后续地图传送被挡住
        close_time_system(context)
        return False

    img = _fresh_image(context)
    now = read_game_time(context, img)
    if now is not None and start_hour <= now[0] < end_hour:
        PrintT(context, "rhythm.android_time_already", now[0], now[1])
        close_time_system(context)
        return True

    if now is None:
        logger.warning("ensure_playable_time: failed to read current time, adjust anyway")
    else:
        logger.info(
            "ensure_playable_time: current time %02d:%02d outside playable window",
            now[0],
            now[1],
        )
    PrintT(context, "rhythm.android_adjust_time", target_hour)
    ok = set_time_target(context, target_hour, 0)
    if ok:
        PrintT(context, "rhythm.android_time_done")
    close_time_system(context)
    return ok


@AgentServer.custom_action("adjust_game_time")
class AdjustGameTime(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if sys.platform != "android":
            return CustomAction.RunResult(success=True)
        params = load_params(argv.custom_action_param)
        hour = int(params.get("hour", 10))
        minute = int(params.get("minute", 0))
        if not ensure_time_screen(context):
            return CustomAction.RunResult(success=False)
        ok = set_time_target(context, hour, minute)
        close_time_system(context)
        return CustomAction.RunResult(success=ok)
