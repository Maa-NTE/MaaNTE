"""超强音 Android 进入准备与退出。

进入流程（rhythm_prepare_android）：
1. 已处于选曲界面 → 直接成功。
2. 打开手机「时间系统」把游戏时间调整到 LiveHouse 可游玩时段（03:00-15:00）。
3. 在当前视角寻找鼓台交互入口「超强音」，找到后点击进入选曲。
4. 不在鼓台附近时：通过地图传送（喷泉 / ReroRero 电话亭）到 LiveHouse 附近，
   沿实际走通的路线（电话亭广场 -> 楼梯 -> LiveHouse 门口窄门 -> 大厅 -> 鼓台）
   寻路到鼓台，再转动镜头找到交互入口并进入。

退出（rhythm_exit_android）：演奏结束后若仍在选曲界面，点右上角 X 回到大世界。

注意：MaaFramework 每次访问 tasker.controller 都会替换原生代理，controller 必须在
每次使用前即时获取；长时间持有旧 controller 再调用会触发 SIGSEGV。
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context
from maa.pipeline import JOCR, JRecognitionType

from utils.logger import logger
from utils.maafocus import PrintT

from ...Common.game_time import ensure_playable_time
from ...Common.utils import (
    click_rect,
    get_image,
    inner_rect,
    log_fallback_click,
    look_relative,
    match_template_in_region,
    wait_tap_interval,
)
from ...MapTeleport.teleport_to_point import run_map_teleport_flow
from ...Navi.coordinate_position import raw_coordinate_to_map
from ...Navi.local_route_navigation import LocalRouteNavigation, resolve_route_json_path
from ...Navi.map_locator import MapLocator
from ...Navi.resource_paths import resource_base_path

PROMPT_ROI = [730, 345, 330, 95]
PROMPT_EXPECTED = ["超强音", "超強音"]

TELEPORT_POINT_ID = "fountain"
NAV_ROUTE_FILE = "RhythmNavigation.json"
NAV_ROUTE_NAME = "超强音"
# 3.5px：单帧位移约 3~5px，容差小于它会在目标格点周围绕圈；鼓台距离差一点时改用
# 到达后的「向前小步补进 + 重试提示」处理
NAV_TOLERANCE = 3.5
NAV_MAX_DURATION = 35.0
# 到达后沿镜头方向小步补进/搜索的脉冲（秒）：0.32s 避免低帧率下短按丢帧
APPROACH_PULSE_HOLD = 0.32
# 到达点周围小步搜索：按 左→后→右→前 折返覆盖鼓台交互区
# 键码：87=W 前，83=S 后，65=A 左，68=D 右
APPROACH_SEARCH_PATH: list[tuple[int, float]] = [
    (65, APPROACH_PULSE_HOLD),
    (65, APPROACH_PULSE_HOLD),
    (83, APPROACH_PULSE_HOLD),
    (83, APPROACH_PULSE_HOLD),
    (68, APPROACH_PULSE_HOLD),
    (68, APPROACH_PULSE_HOLD),
    (68, APPROACH_PULSE_HOLD),
    (68, APPROACH_PULSE_HOLD),
    (87, APPROACH_PULSE_HOLD),
    (87, APPROACH_PULSE_HOLD),
    (87, APPROACH_PULSE_HOLD),
    (87, APPROACH_PULSE_HOLD),
    (65, APPROACH_PULSE_HOLD),
    (65, APPROACH_PULSE_HOLD),
    (65, APPROACH_PULSE_HOLD),
    (65, APPROACH_PULSE_HOLD),
]
# 传送落地后确认定位点与路线起点一致的最大允许距离（大地图像素）
TELEPORT_START_MAX_DIST = 35.0
TELEPORT_READY_TIMEOUT = 45.0
# 室内（LiveHouse 大厅/鼓台）最后 8 个路径点密集且转向角度大：改为精细步进
# （每帧只前进一小步就松开），避免移动太快导致识别和转向跟不上。
# 0.34s 脉冲：低帧率下更短的按键（如 0.16s）可能整帧丢失，角色完全不动。
PRECISE_TAIL_WAYPOINTS = 8
PRECISE_PULSE_SECONDS = 0.34
# 传送落地后的前 15 秒：落地镜头方向取决于传送前视角，附近又有电话亭/绿篱/墙，
# 起步先慢速脉冲前进（每帧只走一小步），降低贴墙/爬墙概率；之后恢复正常步速。
PRECISE_HEAD_SECONDS = 15.0
PRECISE_HEAD_PULSE_SECONDS = 0.25

# 世界 HUD 左下角聊天按钮（与 MapLocator 的 Android BUTTON_ROI 一致）
HUD_CHAT_ROI = (30, 640, 50, 60)
# 镜头水平扫动：拖动 120px ≈ 31.6°，12 次足够转满一圈（步幅小避免漏掉较窄的交互朝向）
SCAN_DRAG_PX = 120
SCAN_STEPS = 12
SONG_SELECT_CLOSE_X = (1197, 47)
# 右上角圆形关闭 X：OCR 优先，失败后模板兜底（与 SceneExitDefault / MapTeleport 共用）
CLOSE_X_ROI = [1150, 0, 130, 140]
CLOSE_X_TEXTS = ["×", "✕", "✖", "╳", "^\\s*[xX]\\s*$", "关闭", "關閉"]
CLOSE_X_TEMPLATE_REL = "image/map_teleport/MapTeleportCloseX.png"
_close_x_template_cache = None


def _load_close_x_template():
    global _close_x_template_cache
    if _close_x_template_cache is None:
        try:
            path = resource_base_path() / CLOSE_X_TEMPLATE_REL
            _close_x_template_cache = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if _close_x_template_cache is None:
                logger.warning("rhythm close X template load failed: %s", path)
        except Exception as exc:
            logger.warning("rhythm close X template load error: %s", exc)
    return _close_x_template_cache


def _fresh_controller(context: Context):
    return context.tasker.controller


def _fresh_image(context: Context):
    return get_image(_fresh_controller(context))


def _tap(context: Context, x: float, y: float) -> None:
    click_rect(
        _fresh_controller(context),
        [int(round(x)) - 1, int(round(y)) - 1, 2, 2],
        0.005,
    )


def _click_rect_maafw(context: Context, rect) -> bool:
    """把识别框安全区交给 MaaFW Click（矩形内随机），带统一点击限速。"""
    rect = [int(v) for v in rect]
    wait_tap_interval(rect[0] + rect[2] / 2.0, rect[1] + rect[3] / 2.0)
    node_name = "__RhythmClick"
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
        logger.warning("rhythm click action failed: rect=%s error=%s", rect, exc)
        return False
    return result is not None


def _close_x_box(context: Context, frame):
    """OCR/模板识别右上角关闭 X，返回识别框（未命中返回 None）。"""
    if frame is not None and frame.size > 0:
        try:
            detail = context.run_recognition_direct(
                JRecognitionType.OCR,
                JOCR(roi=CLOSE_X_ROI, expected=CLOSE_X_TEXTS, threshold=0.3),
                frame,
            )
            if detail is not None and getattr(detail, "hit", False):
                box = _box_xywh(
                    getattr(getattr(detail, "best_result", None), "box", None)
                ) or _box_xywh(getattr(detail, "box", None))
                if box is not None:
                    logger.debug("rhythm close X OCR box=%s", box)
                    return box
        except Exception as exc:
            logger.debug("rhythm close X OCR failed: %s", exc)

        template = _load_close_x_template()
        if template is not None:
            found, score, x, y = match_template_in_region(
                frame,
                CLOSE_X_ROI,
                template,
                min_similarity=0.78,
                green_mask=False,
            )
            if found:
                box = [int(x), int(y), int(template.shape[1]), int(template.shape[0])]
                logger.debug("rhythm close X template box=%s score=%.3f", box, score)
                return box
    return None


def _click_close_x_android(context: Context) -> None:
    """关闭选曲/演奏界面右上角 X：OCR → 模板安全区随机；都失败才固定点不随机兜底。"""
    frame = _fresh_image(context)
    box = _close_x_box(context, frame)
    if box is not None:
        if _click_rect_maafw(context, inner_rect(box, scale=0.5)):
            return
        logger.warning("rhythm click close X failed box=%s, fallback fixed tap", box)
    log_fallback_click(
        "rhythm.close_x",
        "OCR/template missed, fallback fixed tap (%s,%s)" % SONG_SELECT_CLOSE_X,
    )
    _tap(context, *SONG_SELECT_CLOSE_X)


def _box_xywh(box):
    if box is None:
        return None
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        return [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
    if all(hasattr(box, k) for k in ("x", "y", "w", "h")):
        return [int(box.x), int(box.y), int(box.w), int(box.h)]
    return None


def _prompt_box(context: Context, img):
    if img is None or img.size == 0:
        return None
    try:
        detail = context.run_recognition_direct(
            JRecognitionType.OCR,
            JOCR(roi=PROMPT_ROI, expected=PROMPT_EXPECTED, threshold=0.45),
            img,
        )
    except Exception as exc:
        logger.debug("rhythm prompt OCR failed: %s", exc)
        return None
    if detail is None or not detail.hit or detail.best_result is None:
        return None
    return _box_xywh(getattr(detail.best_result, "box", None))


def _is_song_select(context: Context) -> bool:
    img = _fresh_image(context)
    res = context.run_recognition("RhythmSceneOnSongSelect", img)
    return bool(res and res.hit)


def _wait_song_select(context: Context, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if context.tasker.stopping:
            return False
        if _is_song_select(context):
            return True
        time.sleep(0.4)
    return False


def _try_enter_prompt(context: Context) -> bool:
    img = _fresh_image(context)
    box = _prompt_box(context, img)
    if box is None:
        return False
    PrintT(context, "rhythm.android_enter_prompt")
    click_rect(_fresh_controller(context), box, 0.005)
    time.sleep(0.6)
    return _wait_song_select(context, 15.0)


def _press_key(context: Context, key_code: int, hold: float = APPROACH_PULSE_HOLD) -> None:
    """按一次方向键对应的触摸摇杆小步（W/A/S/D），用于从到达点补进到鼓台交互范围。"""
    controller = _fresh_controller(context)
    controller.post_key_down(key_code).wait()
    try:
        time.sleep(hold)
    finally:
        controller.post_key_up(key_code).wait()


def _scan_for_prompt(context: Context) -> bool:
    """水平转一圈寻找鼓台交互入口（调用前应先检查当前视角）。"""
    PrintT(context, "rhythm.android_search_prompt")
    for _ in range(SCAN_STEPS):
        if context.tasker.stopping:
            return False
        look_relative(
            _fresh_controller(context),
            SCAN_DRAG_PX,
            0,
            steps=10,
            duration=0.22,
            contact=7,
        )
        time.sleep(0.45)
        if _try_enter_prompt(context):
            return True
    return False


def _is_world_hud(context: Context) -> bool:
    img = _fresh_image(context)
    if img is None or img.size == 0:
        return False
    try:
        assets = MapLocator.shared_assets()
        found, _prob, _x, _y = match_template_in_region(
            img,
            HUD_CHAT_ROI,
            assets["chat_template"],
            min_similarity=0.2,
            green_mask=True,
        )
        return bool(found)
    except Exception as exc:
        logger.debug("rhythm world HUD check failed: %s", exc)
        return False


def _ensure_world_view(context: Context) -> None:
    """尽量从地图/其它全屏界面退回大世界（手机菜单/时间系统留给时间流程处理）。

    通过公共 SceneAnyEnterWorld 退出（其 SceneExitDefault 已支持圆形关闭 X 模板），
    不再固定点右上角 (1219,44)；地图索引/列表面板的关闭 X 在 (1197,87)，固定点会点空。
    """
    if _is_world_hud(context):
        return
    for _ in range(2):
        if context.tasker.stopping:
            return
        try:
            context.run_task("SceneAnyEnterWorld")
        except Exception:
            logger.exception("rhythm: SceneAnyEnterWorld failed")
        time.sleep(0.8)
        if _is_world_hud(context):
            return


def _route_start_map_point():
    """读取路线第一点的地图坐标，用于确认传送落地后的初始定位是否正确。"""
    try:
        route_path = resolve_route_json_path(NAV_ROUTE_FILE)
        data = json.loads(Path(route_path).read_text(encoding="utf-8"))
        routes = data.get("routes") or []
        route = None
        for item in routes:
            if isinstance(item, dict) and NAV_ROUTE_NAME in (
                str(item.get("name", "")),
                str(item.get("id", "")),
            ):
                route = item
                break
        if route is None and routes:
            route = routes[0]
        segments = (route or {}).get("segments") or []
        points = (segments[0] if segments else route or {}).get("points") or []
        first = points[0]
        if "x" in first and "y" in first:
            return raw_coordinate_to_map(float(first["x"]), float(first["y"]))
        if "pixelX" in first and "pixelY" in first:
            return int(round(first["pixelX"])), int(round(first["pixelY"]))
    except Exception:
        logger.exception("rhythm: failed to read route start point")
    return None


def _wait_teleport_arrival(context: Context, expected_xy, timeout: float = TELEPORT_READY_TIMEOUT) -> bool:
    """等待传送加载完成，并确认定位点已落在路线起点附近。

    传送后游戏有加载画面和淡入过程；淡入时 HUD 可能先出现而小地图尚未恢复，
    此时 NCC 全局匹配可能落到远处相似的暗色街区，导致寻路一开始就朝错误方向跑。
    这里先持续定位，连续两次匹配到路线起点附近后才开始正式寻路。
    """
    if expected_xy is None:
        return True
    deadline = time.monotonic() + timeout
    locator = MapLocator(debug=False)
    confirmed = 0
    try:
        while time.monotonic() < deadline:
            if context.tasker.stopping:
                return False
            img = _fresh_image(context)
            if img is None or img.size == 0:
                time.sleep(0.3)
                continue
            res = locator.locate(img)
            if res.found and res.point is not None:
                dist = math.hypot(
                    res.point[0] - expected_xy[0], res.point[1] - expected_xy[1]
                )
                logger.info(
                    "rhythm: teleport arrival locate point=%s score=%.3f dist=%.1f mode=%s",
                    res.point,
                    res.score,
                    dist,
                    res.mode,
                )
                if dist <= TELEPORT_START_MAX_DIST:
                    confirmed += 1
                    if confirmed >= 2:
                        return True
                else:
                    # 位置不对（多为淡入残帧误匹配），清掉历史位置，下一帧重新全局定位
                    confirmed = 0
                    locator.last_center = None
                    locator.smoothed_center = None
            else:
                confirmed = 0
            time.sleep(0.35)
    finally:
        locator.close()
    logger.warning("rhythm: teleport arrival not confirmed within %.0fs", timeout)
    return False


def _navigate_to_livehouse(context: Context) -> bool:
    try:
        PrintT(context, "rhythm.android_nav_start")
        ok = run_map_teleport_flow(context, TELEPORT_POINT_ID)
        if not ok:
            logger.warning("rhythm: map teleport to %s failed", TELEPORT_POINT_ID)
            return False
        expected = _route_start_map_point()
        if not _wait_teleport_arrival(context, expected):
            return False
        time.sleep(0.5)
        with LocalRouteNavigation(
            context,
            NAV_ROUTE_FILE,
            tolerance=NAV_TOLERANCE,
            angle_backend="auto",
            position_backend="map",
            frame_interval=0.1,
            max_duration=NAV_MAX_DURATION,
            periodic_jump=False,
        ) as navigator:
            navigator.runner.start()
            impl = navigator.runner.navigator
            if impl is not None:
                # 传送落地后小地图箭头还是旧朝向，且落地镜头方向取决于传送前的视角：
                # 视觉模式下先打一个短前进脉冲刷新箭头，再原地对齐目标方向；大角度
                # 转向时先转镜头再迈步，避免朝墙盲走/爬墙（曾因此扒上电话亭旁的墙）。
                impl.vision_align_before_move = True
                # 卡住时不跳跃：部分场景跳跃会让角色扒上墙/翻出路线，反而彻底迷路；
                # 仅末段（最后 3 个路径点，LiveHouse 台阶/鼓台附近）允许卡住时跳跃上台阶。
                impl.stuck_jump_enabled = False
            ok = navigator.run_route(
                route_name=NAV_ROUTE_NAME,
                segment_index=1,
                stuck_jump_at_end=True,
                precise_tail_waypoints=PRECISE_TAIL_WAYPOINTS,
                precise_pulse_seconds=PRECISE_PULSE_SECONDS,
                precise_head_seconds=PRECISE_HEAD_SECONDS,
                precise_head_pulse_seconds=PRECISE_HEAD_PULSE_SECONDS,
            )
            if not ok and not context.tasker.stopping:
                logger.warning(
                    "rhythm: route timed out, retrying from nearest waypoint with end jump"
                )
                time.sleep(0.5)
                ok = navigator.run_route(
                    route_name=NAV_ROUTE_NAME,
                    segment_index=1,
                    stuck_jump_at_end=True,
                    precise_tail_waypoints=PRECISE_TAIL_WAYPOINTS,
                    precise_pulse_seconds=PRECISE_PULSE_SECONDS,
                    precise_head_seconds=PRECISE_HEAD_SECONDS,
                    precise_head_pulse_seconds=PRECISE_HEAD_PULSE_SECONDS,
                )
            return bool(ok)
    except Exception:
        logger.exception("rhythm navigation failed")
        return False


@AgentServer.custom_action("rhythm_prepare_android")
class RhythmPrepareAndroid(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if sys.platform != "android":
            # 桌面端保持上游行为：假设玩家已经在歌曲选择界面
            return CustomAction.RunResult(success=True)

        if _is_song_select(context):
            return CustomAction.RunResult(success=True)

        reenter = False
        raw_params = getattr(argv, "custom_action_param", None)
        if raw_params:
            try:
                params = (
                    raw_params
                    if isinstance(raw_params, dict)
                    else json.loads(raw_params)
                )
                reenter = bool(params.get("reenter", False))
            except Exception:
                reenter = False

        if reenter:
            PrintT(context, "rhythm.android_reenter")
            if _try_enter_prompt(context):
                PrintT(context, "rhythm.android_enter_done")
                return CustomAction.RunResult(success=True)
            # 兜底：按完整流程重新调时间 / 寻路

        _ensure_world_view(context)

        # 1) 自动调整游戏时间到 LiveHouse 可游玩时段（03:00-15:00）
        if not ensure_playable_time(context):
            PrintT(context, "rhythm.android_time_failed")
            return CustomAction.RunResult(success=False)

        # 2) 只检查当前视角一次：能看到交互入口就直接进；看不到就传送+寻路，不原地转圈
        if _try_enter_prompt(context):
            PrintT(context, "rhythm.android_enter_done")
            return CustomAction.RunResult(success=True)

        # 3) 传送到 LiveHouse 附近并沿实走路线寻路到鼓台
        PrintT(context, "rhythm.android_teleport")
        if _navigate_to_livehouse(context):
            PrintT(context, "rhythm.android_nav_done")
        else:
            PrintT(context, "rhythm.android_nav_failed")

        # 4) 到达鼓台后寻找交互入口：先看当前视角；没看到就在到达点周围小步搜索
        #    （寻路容差 3.5px 时可能停在鼓台交互范围边缘，且停稳后面向可能是墙），
        #    最后再转镜头找一圈
        if _try_enter_prompt(context):
            PrintT(context, "rhythm.android_enter_done")
            return CustomAction.RunResult(success=True)
        for key_code, hold in APPROACH_SEARCH_PATH:
            if context.tasker.stopping:
                break
            _press_key(context, key_code, hold)
            time.sleep(0.3)
            if _try_enter_prompt(context):
                PrintT(context, "rhythm.android_enter_done")
                return CustomAction.RunResult(success=True)
        if _scan_for_prompt(context):
            PrintT(context, "rhythm.android_enter_done")
            return CustomAction.RunResult(success=True)

        PrintT(context, "rhythm.android_enter_failed")
        return CustomAction.RunResult(success=False)


@AgentServer.custom_action("rhythm_exit_android")
class RhythmExitAndroid(CustomAction):
    """演奏结束后若仍在歌曲选择界面，点右上角 X 退回大世界。桌面端不做任何事。"""

    def run(self, context: Context, _argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if sys.platform != "android":
            return CustomAction.RunResult(success=True)
        for _ in range(3):
            if context.tasker.stopping:
                break
            if not _is_song_select(context):
                break
            _click_close_x_android(context)
            time.sleep(1.5)
        return CustomAction.RunResult(success=True)


@AgentServer.custom_action("rhythm_fail_android")
class RhythmFailAndroid(CustomAction):
    """超强音失败收尾：尽量关闭残留的选曲界面，并返回失败让 App 上报任务失败。

    MaaFramework 里动作失败后若 on_error 指向一个成功的节点（例如 RhythmExit），
    error_handling 会被清除、任务最终会被算作「完成」。失败路径必须落在一个
    返回 success=False 且没有后续 on_error 的节点上，任务状态才会是 Failed。
    """

    def run(self, context: Context, _argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if sys.platform == "android":
            try:
                for _ in range(2):
                    if context.tasker.stopping:
                        break
                    if not _is_song_select(context):
                        break
                    _click_close_x_android(context)
                    time.sleep(1.2)
            except Exception:
                logger.exception("rhythm: fail cleanup failed")
        return CustomAction.RunResult(success=False)
