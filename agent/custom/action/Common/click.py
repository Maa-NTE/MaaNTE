"""Generic touch adapters for Windows-shaped pipeline actions.

* ``click_override``: absolute / OCR-box click -> tap (point move, not look).
* ``close_button_click``: top-right X -> tap on the inner edge.
* ``android_scroll``: mouse wheel -> vertical swipe (down/move/up).
* ``phone_menu_exit``: mobile phone panel has no X -> tap outside it.
* ``scene_click_blank_to_exit``: "点击空白区域关闭" -> tap blank instead of Esc.
"""

import json
import sys
import time

import cv2

from .utils import (
    click_rect,
    click_rect_random,
    inner_rect,
    load_params,
    log_fallback_click,
    match_template_in_region,
)
from ..Navi.resource_paths import resource_base_path

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context
from maa.pipeline import JOCR, JRecognitionType
from utils.logger import logger

_CLOSE_X_EXPECTED = ["×", "✕", "✖", "╳", "^\\s*[xX]\\s*$", "关闭", "關閉"]
# 收入/货币计数与调试角标在 x1120..1150 内可能被 OCR 误认成 ×，ROI 右移到真正关闭按钮区域
_TOP_RIGHT_CLOSE_X_ROI = (1150, 0, 130, 140)
# 右上角圆形关闭 X 有多种样式：地图/索引深色圆底白 X、拍照预览/相机深色圆 X、贝果/商铺浅色圆底灰 X。
# 模板匹配顺序按覆盖范围从通用到专用；阈值均经截图实测（命中 ≥0.94，非目标画面 ≤0.40）。
_CLOSE_X_TEMPLATE_SPECS = (
    ("image/map_teleport/MapTeleportCloseX.png", 0.78, False),
    ("image/BagelSpam/close_dark_x.png", 0.85, True),
    ("image/BagelSpam/bagel_close.png", 0.85, True),
)
_CLOSE_X_TEMPLATES = None


def _load_close_x_templates():
    """加载右上角圆形关闭 X 模板列表（OCR 对纯图标 X 经常识别成噪声，模板兜底）。"""
    global _CLOSE_X_TEMPLATES
    if _CLOSE_X_TEMPLATES is None:
        loaded = []
        try:
            base = resource_base_path()
        except Exception as exc:  # noqa: BLE001
            logger.warning("SceneExitDefault: close X template base path error: %s", exc)
            base = None
        if base is not None:
            for rel, threshold, green_mask in _CLOSE_X_TEMPLATE_SPECS:
                try:
                    path = base / rel
                    template = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if template is None:
                        logger.warning(
                            "SceneExitDefault: close X template load failed: %s", path
                        )
                        continue
                    loaded.append(
                        (rel.rsplit("/", 1)[-1], template, threshold, green_mask)
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "SceneExitDefault: close X template load error (%s): %s",
                        rel,
                        exc,
                    )
        _CLOSE_X_TEMPLATES = loaded
    return _CLOSE_X_TEMPLATES


def _ocr_box(detail):
    if detail is None:
        return None
    for candidate in (detail, getattr(detail, "best_result", None)):
        if candidate is None:
            continue
        box = getattr(candidate, "box", None)
        if box is not None:
            if isinstance(box, (list, tuple)) and len(box) >= 4:
                return [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
            if all(hasattr(box, key) for key in ("x", "y", "w", "h")):
                return [int(box.x), int(box.y), int(box.w), int(box.h)]
    for attr in ("filtered_results", "all_results"):
        for item in getattr(detail, attr, None) or []:
            box = getattr(item, "box", None)
            if box is None:
                continue
            if isinstance(box, (list, tuple)) and len(box) >= 4:
                return [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
            if all(hasattr(box, key) for key in ("x", "y", "w", "h")):
                return [int(box.x), int(box.y), int(box.w), int(box.h)]
    return None


def _run_control_action(context: Context, node_name: str, action: dict) -> bool:
    try:
        result = context.run_action(
            node_name,
            pipeline_override={
                node_name: {
                    "action": action,
                    "pre_delay": 0,
                    "post_delay": 0,
                    "rate_limit": 0,
                }
            },
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("SceneExitDefault action %s failed: %s", node_name, exc)
        return False
    return result is not None


def _press_esc_action(context: Context) -> bool:
    return _run_control_action(
        context,
        "__SceneExitEsc",
        {"type": "ClickKey", "param": {"key": [27]}},
    )


@AgentServer.custom_action("fallback_click")
class FallbackClick(CustomAction):
    """记录一次兜底点击并执行原 MaaFW 动作（统一日志标记 FALLBACK_CLICK）。

    custom_action_param 示例：
      {"action": {"type": "Click", "param": {"target": [x, y]}}}
      {"action": {"type": "Click", "param": {"target": [x, y, w, h]}}}
      {"action": {"type": "LongPress", "param": {"target": [x, y], "duration": 100}}}
      {"target": [x, y]}  # 省略 action 时默认 Click，带 duration 视为 LongPress
    """

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        params = load_params(getattr(argv, "custom_action_param", None))
        source = str(params.get("source") or "").strip()
        action_spec = params.get("action")
        if isinstance(action_spec, dict) and isinstance(action_spec.get("type"), str):
            action_spec = {
                "type": action_spec["type"],
                "param": dict(action_spec.get("param") or {}),
            }
        elif isinstance(params.get("type"), str):
            action_spec = {
                "type": params["type"],
                "param": dict(params.get("param") or {}),
            }
        else:
            param = {
                k: v
                for k, v in params.items()
                if k not in ("source", "reason", "desc")
            }
            atype = "LongPress" if "duration" in param else "Click"
            action_spec = {"type": atype, "param": param}

        node_name = str(getattr(argv, "node_name", "") or source or "?")
        try:
            param_text = json.dumps(
                action_spec.get("param", {}), ensure_ascii=False, sort_keys=True
            )
        except Exception:
            param_text = str(action_spec.get("param", {}))
        logger.info(
            "FALLBACK_CLICK source=pipeline_node node=%s action=%s param=%s",
            node_name,
            action_spec.get("type"),
            param_text,
        )
        ok = _run_control_action(context, "__FallbackClickExec", action_spec)
        if not ok:
            logger.warning("FALLBACK_CLICK action failed node=%s", node_name)
        return CustomAction.RunResult(success=ok)


@AgentServer.custom_action("click_override")
class ClickOverride(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        controller = context.tasker.controller

        # Absolute target / OCR box = point tap.  This is not a camera move;
        # camera look must go through Common.utils.look_relative().
        params = load_params(argv.custom_action_param)
        target = params.get("target")
        # Android's login screen advances on a tap in the middle of the
        # screen; the OCR text sits too low to be a reliable hit target.
        if sys.platform == "android" and params.get("android_target"):
            target = params.get("android_target")

        if isinstance(target, (list, tuple)) and len(target) == 4:
            click_rect(controller, target, 0.005)
            return CustomAction.RunResult(success=True)

        if argv.reco_detail is not None:
            click_rect(controller, argv.box, 0.005)
            return CustomAction.RunResult(success=True)

        logger.warning(
            "ClickOverride: no valid click target. "
            "custom_action_param=%r, target=%r",
            argv.custom_action_param,
            target,
        )
        return CustomAction.RunResult(success=False)


@AgentServer.custom_action("close_button_click")
class CloseButtonClick(CustomAction):
    """Click the top-right X.

    On Android the reliable touch point is inside the circle at its upper-right
    near the boundary, not the glyph center.  Desktop keeps the template-center
    click.
    """

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        controller = context.tasker.controller
        if argv.box is None:
            logger.warning("CloseButtonClick: no recognition box")
            return CustomAction.RunResult(success=False)
        box = argv.box
        if sys.platform == "android":
            cx = box.x + box.w // 2 + 11
            cy = box.y + box.h // 2 - 13
            cx = max(0, min(1279, cx))
            cy = max(0, min(719, cy))
            click_rect(controller, [cx - 2, cy - 2, 4, 4])
        else:
            click_rect(controller, [box.x, box.y, box.w, box.h])
        return CustomAction.RunResult(success=True)


@AgentServer.custom_action("android_scroll")
class AndroidScroll(CustomAction):
    """Mouse wheel -> touch swipe on Android.

    Windows pipeline Scroll nodes carry a target point and a dy value.  Android
    has no wheel event, so drag vertically at the target: dy > 0 (wheel up)
    swipes the finger down, dy < 0 swipes up.  Desktop keeps post_scroll.
    """

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        controller = context.tasker.controller
        params = load_params(argv.custom_action_param)
        target = params.get("target") or [640, 360]
        try:
            dy = int(params.get("dy", 0))
        except (TypeError, ValueError):
            dy = 0
        if sys.platform == "android":
            if dy == 0:
                # A zero wheel delta is not a gesture; do not send a stray
                # swipe that could pan a map or drag a slider.
                return CustomAction.RunResult(success=True)
            x = int(target[0]) + (int(target[2]) // 2 if len(target) >= 4 else 0)
            y = int(target[1]) + (int(target[3]) // 2 if len(target) >= 4 else 0)
            distance = min(420, max(150, abs(dy) // 4 or 180))
            if dy >= 0:
                y1, y2 = y - distance, y + distance
            else:
                y1, y2 = y + distance, y - distance
            # Keep the drag inside the 1280x720 virtual display.
            x = max(0, min(1279, x))
            y1 = max(0, min(719, y1))
            y2 = max(0, min(719, y2))
            controller.post_swipe(x, y1, x, y2, 300).wait()
        else:
            scroll = getattr(controller, "post_scroll", None)
            if scroll is not None:
                scroll(0, dy).wait()
            else:
                logger.warning("AndroidScroll: controller has no post_scroll")
        return CustomAction.RunResult(success=True)


@AgentServer.custom_action("scene_exit_default")
class SceneExitDefault(CustomAction):
    """全局退出默认：Android 先 OCR 识别右上角「×」并点击；识别不到才回退 Esc。

    Esc 仅作为兜底（宿主映射为固定关闭点），避免全局退出继续依赖固定坐标。
    桌面端保持原有 Esc 按键行为。
    """

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if sys.platform != "android":
            _press_esc_action(context)
            return CustomAction.RunResult(success=True)

        controller = context.tasker.controller
        frame = None
        rect = None
        source = ""
        # 界面切换/弹窗关闭后的过渡帧可能短暂没有 X：多截几帧等待稳定再判断，
        # 避免刚点完上层 X 立刻对下一帧误判“无 X”走 Esc 兜底（实机偶发）。
        wait_attempts = 3
        wait_interval = 0.35
        for attempt in range(wait_attempts):
            if getattr(context.tasker, "stopping", False):
                return CustomAction.RunResult(success=False)
            try:
                controller.post_screencap().wait()
                frame = controller.cached_image
            except Exception as exc:  # noqa: BLE001
                logger.warning("SceneExitDefault screencap failed: %s", exc)
                frame = None
            rect = None
            if frame is not None and frame.size > 0:
                try:
                    detail = context.run_recognition_direct(
                        JRecognitionType.OCR,
                        JOCR(
                            roi=_TOP_RIGHT_CLOSE_X_ROI,
                            expected=_CLOSE_X_EXPECTED,
                            threshold=0.3,
                        ),
                        frame,
                    )
                    if detail is not None and getattr(detail, "hit", False):
                        rect = _ocr_box(detail)
                        source = "OCR"
                except Exception as exc:  # noqa: BLE001
                    logger.warning("SceneExitDefault OCR close X failed: %s", exc)
                if rect is None:
                    # OCR 对圆形关闭 X 图标常识别成噪声（地图索引实测返回 "8"），
                    # 按优先级尝试模板匹配右上角圆形 X（覆盖深色/浅色多种样式）。
                    best_miss = 0.0
                    for name, template, threshold, green_mask in _load_close_x_templates():
                        try:
                            found, score, x, y = match_template_in_region(
                                frame,
                                list(_TOP_RIGHT_CLOSE_X_ROI),
                                template,
                                min_similarity=threshold,
                                green_mask=green_mask,
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "SceneExitDefault template close X failed (%s): %s",
                                name,
                                exc,
                            )
                            continue
                        if found:
                            rect = [
                                int(x),
                                int(y),
                                int(template.shape[1]),
                                int(template.shape[0]),
                            ]
                            source = "template %s score=%.3f" % (name, score)
                            break
                        if score > best_miss:
                            best_miss = float(score)
                    if rect is None:
                        logger.debug(
                            "SceneExitDefault: close X template miss attempt=%d best=%.3f",
                            attempt + 1,
                            best_miss,
                        )
            if rect is not None:
                break
            if attempt + 1 < wait_attempts:
                logger.debug(
                    "SceneExitDefault: close X not found attempt=%d, wait %.2fs",
                    attempt + 1,
                    wait_interval,
                )
                time.sleep(wait_interval)

        if rect is not None:
            safe_rect = inner_rect(rect, scale=0.5)
            if _run_control_action(
                context,
                "__SceneExitClickX",
                {"type": "Click", "param": {"target": safe_rect}},
            ):
                logger.debug(
                    "SceneExitDefault: clicked %s close X box=%s", source, rect
                )
                return CustomAction.RunResult(success=True)
            logger.warning(
                "SceneExitDefault: click %s close X failed box=%s", source, rect
            )
        else:
            # 启动阶段黑屏/Logo/健康忠告过渡帧 OCR 识别不到任何场景时会落到这里。
            # 近全黑画面不执行 Esc 兜底（宿主把 Esc 映射为右上角固定点），
            # 否则启动时会每隔约 2 秒点一次右上角；继续下一轮识别即可。
            try:
                if frame is not None and frame.size > 0:
                    mean = float(frame.mean())
                    if mean < 12.0:
                        logger.debug(
                            "SceneExitDefault: near-black frame mean=%.2f, skip Esc fallback",
                            mean,
                        )
                        return CustomAction.RunResult(success=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("SceneExitDefault brightness check failed: %s", exc)
            # 已在大世界时没有可关闭的面板；不要按 Esc（(1219,44) 会打开手机菜单并产生一次
            # 无意义的 FALLBACK_CLICK）。交给上层 SceneAnyEnterWorld 的 InWorld 判定即可。
            try:
                if frame is not None and frame.size > 0:
                    world = context.run_recognition("InWorld", frame)
                    if world is not None and getattr(world, "hit", False):
                        logger.debug(
                            "SceneExitDefault: already in world (InWorld hit), skip exit click"
                        )
                        return CustomAction.RunResult(success=True)
            except Exception as exc:  # noqa: BLE001
                logger.warning("SceneExitDefault InWorld check failed: %s", exc)
            logger.debug("SceneExitDefault: OCR/template close X not found, fallback Esc")

        log_fallback_click(
            "SceneExitDefault", "OCR/template close X unavailable, fallback Esc -> host tap (1219,44)"
        )
        _press_esc_action(context)
        return CustomAction.RunResult(success=True)


@AgentServer.custom_action("scene_click_blank_to_exit")
class SceneClickBlankToExit(CustomAction):
    """Dismiss a "点击空白区域关闭" popup with a touch.

    The desktop pipeline sent Esc.  On Android Esc is the top-right phone-menu
    button, so it re-opened a panel instead of closing the reward popup.  Tap a
    random point in the harmless blank area below the popup instead; desktop
    keeps the Esc key.
    """

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        controller = context.tasker.controller
        if sys.platform == "android":
            # 奖励/购买成功弹窗占屏幕中部（约 x240..1040, y230..460），
            # 下方 [560,560,160,60] 为实测可关闭的空白安全区；整块区域随机，不点固定单点。
            click_rect_random(controller, [560, 560, 160, 60], scale=1.0)
        else:
            controller.post_key_down(27).wait()
            controller.post_key_up(27).wait()
        return CustomAction.RunResult(success=True)


# 手机面板占右侧，左侧任意位置（X < 850、Y 任意）都能点掉手机菜单。
_PHONE_MENU_EXIT_RECT = [0, 0, 850, 720]


@AgentServer.custom_action("phone_menu_exit")
class PhoneMenuExit(CustomAction):
    """Close the Android phone/side menu by tapping outside its panel.

    The desktop menu is the Esc menu, so keep sending Esc there.  On Android
    the phone panel occupies the right side and has no close button; tapping
    anywhere on the left (X < 850, any Y) is the reliable way back.
    """

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        if sys.platform == "android":
            # 手机面板占右侧，面板外左侧（X < 850、Y 任意）都能点；
            # 交给 MaaFW Click 在 [0,0,850,720] 内随机，避免固定单点。
            # 失败时退回 Python 全区域随机（同样不点固定单点）。
            if not _run_control_action(
                context,
                "__PhoneMenuExitClick",
                {"type": "Click", "param": {"target": _PHONE_MENU_EXIT_RECT}},
            ):
                logger.warning(
                    "PhoneMenuExit: MaaFW Click failed, fallback random tap"
                )
                log_fallback_click(
                    "phone_menu_exit", "MaaFW Click failed, fallback random tap [0,0,850,720]"
                )
                click_rect_random(
                    context.tasker.controller, _PHONE_MENU_EXIT_RECT, scale=1.0
                )
            return CustomAction.RunResult(success=True)
        controller = context.tasker.controller
        controller.post_key_down(27).wait()
        controller.post_key_up(27).wait()
        return CustomAction.RunResult(success=True)
