"""物流派遣：按订单星数从高到低自动派司机。

界面特征（1280x720 虚拟屏，Android 同城派送地图）：
* 左侧「今日派送」列表可上下滚动，每行一张订单卡片；
* 卡片内固定位置有 5 颗星：黄色为已点亮星数，灰色为未点亮；
* 已派遣/已完成订单在卡片右侧有头像和绿色倒计时/已完成文字；
  未派遣订单右侧为空；
* 点订单行 -> 切「派遣司机」页签 -> 点右上角「+」选司机（默认选中第一名
  空闲司机）-> 点右下角「派遣」；
* 同时派遣数量满时点「派遣」会出现「同时派遣数量已达上限」提示；
* 列表里没有未派遣订单时，尝试点左下角「刷新」。
"""

from __future__ import annotations

import hashlib
import random
import time

import cv2
import numpy as np

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context
from utils.logger import logger
from utils.maafocus import PrintT

from ..Common.utils import click_rect_random, get_image

# 1280x720 同城派送地图布局
LIST_GRAY_X0, LIST_GRAY_X1 = 58, 332
LIST_GRAY_Y0, LIST_GRAY_Y1 = 114, 538
# 今日派送列表可滑动区域（约 7 个项目，每项高约 100px）：随机起点/落点，纵向位移 >=100px
LIST_SWIPE_RECT = (55, 120, 320, 525)  # X0, Y0, X1, Y1
LIST_SWIPE_MIN_DY = 100
STAR_OFFSET_Y = 55  # 行顶 -> 星星中心 y
MAX_ORDER_STARS = 5  # 每张订单卡片 5 颗星
SIG_X0, SIG_X1 = 70, 305
SIG_DY0, SIG_DY1 = 5, 45  # 行顶 -> 识别签名裁剪
# 固定按钮标定范围 → Python 自定义动作内用中心一半安全区随机（click_rect_random）
DISPATCH_TAB_RECT = [1105, 45, 50, 15]       # 标定 [1080,38]~(1180,68)
# 切换司机圆形区域：X 1155..1215, Y 90..150（圆心(1185,120)，半径30）
# 交给 MaaFW Click：用内接安全矩形 [1170,105,30,30]（四角距中心约21px < 半径30）
DRIVER_PLUS_SAFE_RECT = [1170, 105, 30, 30]
DISPATCH_BUTTON_RECT = [971, 619, 142, 14]   # 标定 [900,612]~(1185,640)
REFRESH_BUTTON_RECT = [140, 562, 110, 13]    # 标定 [85,555]~(305,582)
MAP_CLOSE_X_RECT = [1207, 32, 24, 24]        # 圆形 r15，中心(1219,44)
TAB_ACTIVE_ROI = (1062, 34, 1180, 68)  # 「派遣司机」页签内部，选中时整块高亮黄色
PICKER_CLOSE_POINT_RECT = [1125, 275, 50, 50]  # 司机面板外空白区 [1100,250]~(1200,350)
LIMIT_TOAST_NODE = "LogisticsDispatchLimitToast"
PERSONAL_ONLY_NODE = "LogisticsDispatchPersonalOnlyToast"
DRIVER_PICKER_NODE = "LogisticsDispatchDriverPickerOpen"
DISPATCHED_NODE = "LogisticsDispatchOrderDispatched"
REFRESH_AVAILABLE_NODE = "LogisticsDispatchRefreshAvailable"


def _click_rect_action(context: Context, rect: list[int]) -> bool:
    """通过 MaaFW Click 动作点击安全矩形（矩形内由 MaaFW 随机取点）。"""
    node_name = "__LogisticsClick"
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
    except Exception as exc:  # noqa: BLE001
        logger.warning("logistics click action failed: rect=%s error=%s", rect, exc)
        return False
    return result is not None


def _swipe(controller, x1: int, y1: int, x2: int, y2: int, duration: int = 600) -> None:
    controller.post_swipe(x1, y1, x2, y2, duration).wait()
    time.sleep(0.55)


def _random_list_swipe(controller, finger_down: bool, duration: int = 600) -> None:
    """今日派送列表随机滑动：起落点在 [55,120]~(320,525) 内，|ΔY| >= 100px。"""
    x0, y0, x1, y1 = LIST_SWIPE_RECT
    if finger_down:
        # 手指向下拖（列表回顶）：起点在上、落点在下
        start_y = random.randint(y0, y1 - LIST_SWIPE_MIN_DY)
        end_y = random.randint(start_y + LIST_SWIPE_MIN_DY, y1)
    else:
        # 手指向上拖（列表下滚）：起点在下、落点在上
        start_y = random.randint(y0 + LIST_SWIPE_MIN_DY, y1)
        end_y = random.randint(y0, start_y - LIST_SWIPE_MIN_DY)
    start_x = random.randint(x0, x1)
    end_x = random.randint(x0, x1)
    _swipe(controller, start_x, start_y, end_x, end_y, duration)


def _list_gray(img) -> np.ndarray:
    crop = img[LIST_GRAY_Y0:LIST_GRAY_Y1, LIST_GRAY_X0:LIST_GRAY_X1]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


def _changed(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return True
    diff = cv2.absdiff(a, b)
    return int(np.count_nonzero(diff > 15)) > 300


def _timer_green(rgb: np.ndarray, star_y: int) -> float:
    y0 = max(0, star_y - 10)
    y1 = min(720, star_y + 8)
    if y1 <= y0:
        return 0.0
    roi = rgb[y0:y1, 252:330].astype(int)
    if roi.size == 0:
        return 0.0
    g, r, b = roi[:, :, 1], roi[:, :, 0], roi[:, :, 2]
    return float(((g > 100) & (g > r + 25) & (g > b + 5)).mean())


def _find_rows(img) -> list[dict]:
    """识别列表里完整可见的订单行。

    返回元素: {star_y, stars, dispatchable, sig}
    """
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r = rgb[:, :, 0].astype(int)
    g = rgb[:, :, 1].astype(int)
    b = rgb[:, :, 2].astype(int)
    yellow = ((r > 170) & (g > 110) & (b < 100)).astype(np.uint8)
    zone = np.zeros_like(yellow)
    zone[108:545, 108:248] = yellow[108:545, 108:248]
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(zone, 8)
    comps = []
    for i in range(1, n):
        _x, _y, w, h, area = stats[i]
        if 40 <= area <= 160 and 8 <= w <= 18 and 8 <= h <= 18:
            comps.append((float(cents[i][0]), float(cents[i][1])))
    comps.sort(key=lambda c: c[1])
    bands: list[dict] = []
    for cx, cy in comps:
        if bands and abs(cy - bands[-1]["y"]) < 14:
            bands[-1]["pts"].append((cx, cy))
            bands[-1]["y"] = sum(p[1] for p in bands[-1]["pts"]) / len(bands[-1]["pts"])
        else:
            bands.append({"y": cy, "pts": [(cx, cy)]})

    rows = []
    for band in bands:
        sy = int(round(band["y"]))
        # 只处理完整可见的行：行顶 = sy - 55，行底 = sy + 22
        if sy < 167 or sy > 518:
            continue
        stars = len(band["pts"])
        if stars < 1 or stars > 5:
            continue
        top = sy - STAR_OFFSET_Y
        sig = img[top + SIG_DY0 : top + SIG_DY1, SIG_X0:SIG_X1].copy()
        if sig.shape[0] <= 0 or sig.shape[1] <= 0:
            continue
        rows.append(
            {
                "star_y": sy,
                "stars": stars,
                "dispatchable": _timer_green(rgb, sy) < 0.01,
                "sig": sig,
            }
        )
    return rows


def _scroll_to_top(controller, img):
    for _ in range(8):
        before = _list_gray(img)
        _random_list_swipe(controller, finger_down=True, duration=500)
        img = _wait_stable(controller)
        if not _changed(before, _list_gray(img)):
            break
    return img


def _locate_signature(img, sig):
    search = img[110:540, 60:320]
    if search.shape[0] < sig.shape[0] or search.shape[1] < sig.shape[1]:
        return None
    res = cv2.matchTemplate(search, sig, cv2.TM_CCOEFF_NORMED)
    _mn, mx, _mnl, loc = cv2.minMaxLoc(res)
    if mx < 0.80:
        return None
    # loc 对应 sig 左上角；sig 左上角 = 行顶 + SIG_DY0
    row_top = 110 + loc[1] - SIG_DY0
    return float(mx), 60 + loc[0], row_top


def _scroll_find_order(controller, sig):
    img = get_image(controller)
    # 当前屏先识别目标行；找到就直接返回，不先滑动/回顶
    found = _locate_signature(img, sig)
    if found is not None:
        return img, found
    # 当前屏找不到才回顶，再从顶部逐屏向下查找
    img = _scroll_to_top(controller, img)
    for _ in range(10):
        found = _locate_signature(img, sig)
        if found is not None:
            return img, found
        before = _list_gray(img)
        _random_list_swipe(controller, finger_down=False, duration=700)
        img2 = _wait_stable(controller)
        if not _changed(before, _list_gray(img2)):
            found = _locate_signature(img2, sig)
            return (img2, found) if found is not None else (None, None)
        img = img2
    return None, None


def _row_selected(img, row_top: int) -> bool:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r = rgb[:, :, 0].astype(int)
    g = rgb[:, :, 1].astype(int)
    b = rgb[:, :, 2].astype(int)
    pink = (r > 195) & (g < 115) & (b > 85) & (b < 185)
    # 只检查本行卡片顶部边框，避免相邻行的底边框误判
    y0 = max(0, row_top)
    y1 = min(720, row_top + 8)
    if y1 <= y0:
        return False
    return int(pink[y0:y1, 62:316].sum()) > 150


def _wait_stable(
    controller,
    max_wait: float = 3.0,
    interval: float = 0.25,
    stable_frames: int = 2,
):
    """等待选单后的地图平移/缩放/渐隐动画结束，避免点击被动画吞掉。"""
    img = get_image(controller)
    prev = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA).astype(np.int16)
    deadline = time.monotonic() + max_wait
    stable = 0
    while time.monotonic() < deadline:
        time.sleep(interval)
        nxt = get_image(controller)
        small = cv2.resize(nxt, (160, 90), interpolation=cv2.INTER_AREA).astype(np.int16)
        diff = float(np.abs(small - prev).mean())
        img = nxt
        prev = small
        if diff < 1.2:
            stable += 1
            if stable >= stable_frames:
                return img
        else:
            stable = 0
    return img


def _dispatch_tab_active(img) -> bool:
    x0, y0, x1, y1 = TAB_ACTIVE_ROI
    roi = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB).astype(int)
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    yellow = (r > 180) & (g > 120) & (b < 110) & (r - b > 90)
    return float(yellow.mean()) > 0.25


def _ensure_dispatch_tab(controller) -> bool:
    """切到「派遣司机」页签并确认高亮生效，未生效时重试。"""
    for attempt in range(3):
        img = _wait_stable(controller)
        if _dispatch_tab_active(img):
            return True
        click_rect_random(controller, DISPATCH_TAB_RECT)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            time.sleep(0.3)
            if _dispatch_tab_active(get_image(controller)):
                return True
        logger.warning(
            "logistics_auto_dispatch: dispatch tab not active after tap (attempt %s)",
            attempt + 1,
        )
    return False


def _update_best_from_frame(img, best, skip_keys):
    for row in _find_rows(img):
        if not row["dispatchable"]:
            continue
        sig = row["sig"].copy()
        if hashlib.md5(sig.tobytes()).hexdigest() in skip_keys:
            continue
        if best is None or row["stars"] > best["stars"]:
            best = {
                "stars": row["stars"],
                "sig": sig,
            }
    return best


def _scan_best_order(controller, context, round_no: int, skip_keys=None):
    PrintT(context, "logistics.dispatch_scan", round_no)
    skip_keys = skip_keys or set()
    img = get_image(controller)
    best = None
    # 当前屏先识别，不先无条件回顶；找到最高星（5 星）订单即可直接返回
    best = _update_best_from_frame(img, best, skip_keys)
    if best is not None and best["stars"] >= MAX_ORDER_STARS:
        return best
    # 当前屏未找到最高星目标时才回顶，再逐屏扫描全列表比较星数
    img = _scroll_to_top(controller, img)
    for _ in range(10):
        best = _update_best_from_frame(img, best, skip_keys)
        if best is not None and best["stars"] >= MAX_ORDER_STARS:
            break
        before = _list_gray(img)
        _random_list_swipe(controller, finger_down=False, duration=700)
        img2 = _wait_stable(controller)
        if not _changed(before, _list_gray(img2)):
            break
        img = img2
    return best


@AgentServer.custom_action("logistics_auto_dispatch")
class LogisticsAutoDispatch(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        controller = context.tasker.controller
        attempted: set[str] = set()
        skipped: set[str] = set()  # 需亲自派送等无法派司机的订单签名
        refreshed = 0
        successful = 0

        for round_no in range(1, 17):
            if context.tasker.stopping:
                return CustomAction.RunResult(success=False)

            best = _scan_best_order(controller, context, round_no, skipped)
            if best is None:
                img = get_image(controller)
                refresh = context.run_recognition(REFRESH_AVAILABLE_NODE, img)
                if refresh and refresh.hit and refreshed < 2:
                    PrintT(context, "logistics.dispatch_refresh")
                    click_rect_random(controller, REFRESH_BUTTON_RECT)
                    time.sleep(2.0)
                    refreshed += 1
                    continue
                break

            sig = best["sig"]
            key = hashlib.md5(sig.tobytes()).hexdigest()
            if key in attempted:
                logger.warning(
                    "logistics_auto_dispatch: order still dispatchable after dispatch, stop"
                )
                break
            attempted.add(key)

            PrintT(context, "logistics.dispatch_pick", best["stars"])
            img, found = _scroll_find_order(controller, sig)
            if found is None:
                logger.warning("logistics_auto_dispatch: best order not found while scrolling")
                return CustomAction.RunResult(success=False)
            _score, _mx, row_top = found

            # 选中订单
            click_rect_random(controller, [145, row_top + 29, 90, 17])
            time.sleep(0.8)
            img = get_image(controller)
            if not _row_selected(img, row_top):
                click_rect_random(controller, [145, row_top + 29, 90, 17])
                time.sleep(0.8)
                img = get_image(controller)
                if not _row_selected(img, row_top):
                    logger.warning("logistics_auto_dispatch: failed to select order row")
                    return CustomAction.RunResult(success=False)

            # 切到派遣司机页签；选单后地图会平移/缩放，点击前先等画面稳定并确认页签高亮
            if not _ensure_dispatch_tab(controller):
                logger.warning(
                    "logistics_auto_dispatch: failed to switch to dispatch driver tab"
                )
                return CustomAction.RunResult(success=False)

            # 打开司机选择面板，并用 OCR 确认「司机列表」已出现
            opened = False
            for attempt in range(3):
                _wait_stable(controller)
                _click_rect_action(context, DRIVER_PLUS_SAFE_RECT)
                time.sleep(1.0)
                img = get_image(controller)
                picker = context.run_recognition(DRIVER_PICKER_NODE, img)
                if picker and picker.hit:
                    opened = True
                    break
                logger.warning(
                    "logistics_auto_dispatch: driver picker not open after tap (attempt %s)",
                    attempt + 1,
                )
            if not opened:
                logger.warning("logistics_auto_dispatch: driver picker did not open")
                return CustomAction.RunResult(success=False)

            # 点派遣后轮询右侧面板是否变成「派遣中」或出现同时派遣上限提示。
            # 列表在派遣后会重排/播放动画，不能只看点击后瞬间的列表截图。
            click_rect_random(controller, DISPATCH_BUTTON_RECT)
            dispatched = False
            limited = False
            personal_only = False
            img = get_image(controller)
            deadline = time.monotonic() + 4.5
            while True:
                toast = context.run_recognition(LIMIT_TOAST_NODE, img)
                if toast and toast.hit:
                    PrintT(context, "logistics.dispatch_limit")
                    click_rect_random(controller, MAP_CLOSE_X_RECT)
                    time.sleep(1.2)
                    limited = True
                    break
                personal = context.run_recognition(PERSONAL_ONLY_NODE, img)
                if personal and personal.hit:
                    PrintT(context, "logistics.dispatch_personal_only")
                    skipped.add(key)
                    # 关闭司机选择面板，回到列表继续找其他可派遣订单
                    click_rect_random(controller, PICKER_CLOSE_POINT_RECT)
                    time.sleep(0.8)
                    _wait_stable(controller)
                    personal_only = True
                    break
                status = context.run_recognition(DISPATCHED_NODE, img)
                if status and status.hit:
                    dispatched = True
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.5)
                img = get_image(controller)

            if limited:
                break
            if personal_only:
                continue
            if not dispatched:
                logger.warning(
                    "logistics_auto_dispatch: order did not enter dispatched state"
                )
                return CustomAction.RunResult(success=False)

            successful += 1
            PrintT(context, "logistics.dispatch_done")

        PrintT(context, "logistics.dispatch_finished", successful)
        return CustomAction.RunResult(success=True)
