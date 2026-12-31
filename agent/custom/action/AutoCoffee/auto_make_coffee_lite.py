import sys
import time
import json
import random

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context

from utils.maafocus import PrintT
from utils.logger import logger

from ..Common.utils import (
    click_rect,
    click_rect_multiple,
    click_rect_random,
    get_image,
    log_fallback_click,
    look_relative,
)
from .utils import wait_and_claim, press_key_f, make_croissant, make_cake, make_bread

# 营业界面左上角退出按钮：Android 1280x720 后台图标在 x43..68,y21..50，
# 桌面版 [11,12,38,37] 在 Android 上点不到图标。
EXIT_ROI = [41, 19, 30, 34] if sys.platform == "android" else [11, 12, 38, 37]
# Android 退出按钮模板识别节点（由 platform_overrides.json 的 make_coffee_lite profile 注入）
EXIT_BUTTON_NODE = "MakeCoffeeAndroidExitButton"
# 选关列表滚动：Android 上 context.run_action("MakeCoffeeScrollToTop") 会因节点
# 没有识别结果（reco_id=0）被 AgentServer 回调直接判失败且不执行，改为直接滑动。
# 标定区域：X 40..240、Y 280..675；每次随机起落点并保证向下拖拽 ΔY >= 100（回顶方向）。
ANDROID_SCROLL_X_RANGE = (40, 240)
ANDROID_SCROLL_Y_RANGE = (280, 675)
ANDROID_SCROLL_MIN_DY = 100
ANDROID_SCROLL_DURATION_MS = 300


def _android_scroll_stage_list(controller):
    """在标定区域内随机起落点向下拖动选关列表，保证 ΔY >= 100。"""
    x1 = random.uniform(*ANDROID_SCROLL_X_RANGE)
    x2 = random.uniform(*ANDROID_SCROLL_X_RANGE)
    y_low, y_high = ANDROID_SCROLL_Y_RANGE
    y1 = random.randint(y_low, y_high - ANDROID_SCROLL_MIN_DY)
    y2 = random.randint(y1 + ANDROID_SCROLL_MIN_DY, y_high)
    x1 = int(round(x1))
    x2 = int(round(x2))
    controller.post_swipe(
        x1,
        y1,
        x2,
        y2,
        ANDROID_SCROLL_DURATION_MS,
    ).wait()
    logger.debug(
        "AutoCoffeeLite android stage scroll: (%d,%d)->(%d,%d)",
        x1,
        y1,
        x2,
        y2,
    )


def click_exit_button(context, controller, img, exit_roi):
    """Android 优先模板识别退出按钮并点击识别框安全区随机；识别失败回退固定中心（不随机）。"""
    if sys.platform != "android":
        click_rect_multiple(controller, exit_roi)
        return
    try:
        result = context.run_recognition(EXIT_BUTTON_NODE, img)
    except Exception as exc:  # noqa: BLE001 - 识别节点缺失/异常时回退固定兜底
        logger.warning("AutoCoffeeLite exit button recognition failed: %s", exc)
        result = None
    if result and result.hit and result.box is not None:
        box = [result.box.x, result.box.y, result.box.w, result.box.h]
        logger.debug("AutoCoffeeLite exit button matched box=%s", box)
        for _ in range(3):
            click_rect_random(controller, box, delay=0.05, scale=0.5)
        return
    logger.warning(
        "AutoCoffeeLite exit button not recognized, fallback fixed center roi=%s",
        exit_roi,
    )
    # 退出类按钮兜底必须固定中心、不随机
    cx = exit_roi[0] + exit_roi[2] // 2
    cy = exit_roi[1] + exit_roi[3] // 2
    log_fallback_click(
        "auto_make_coffee_lite.exit_fallback",
        "click_rect rect=%s center=(%d,%d) reason=exit_button_not_recognized"
        % (exit_roi, cx, cy),
    )
    click_rect(controller, exit_roi)


@AgentServer.custom_action("coffee_fail_android")
class AutoMakeCoffeeLiteFail(CustomAction):
    """平民版失败收尾：保持 success=False，让 MaaFramework 将任务标为 Failed。"""

    def run(
        self, context: Context, argv: CustomAction.RunArg
    ) -> CustomAction.RunResult:
        return CustomAction.RunResult(success=False)


@AgentServer.custom_action("coffee_vault_counter_android")
class AutoMakeCoffeeLiteVaultCounter(CustomAction):
    """到达一咖舍店内后，沿到达朝向小步靠近柜台，直到看到「店长特供」提示。

    实测（2026-12-31/2027-01-01 虚拟屏逐帧抓图）：
    - CoffeeNavigation 末点 (3576,5207) 到达时角色就在店内柜台顾客侧、镜头朝向
      柜台，屏幕已有白色交互气泡；只是距离稍差一点（约 1m），提示文字尚未出现；
    - 旧版每 45° 前进一步 0.55s 的搜索会累积位移走出店外（round3）；
    - #0 临时版 W 2×0.55s + S 2×0.55s 回退在顶到柜台时反向漂移，且 0.55s 才检查
      一次容易冲过提示范围（round4）；
    - 环形绕点搜索会在店门口/玻璃墙边被 W 带出店外或爬墙（round6）。
    现方案：先检查当前帧；再保持到达朝向做 0.15s 小步前进、每步后立即 OCR（最远
    1.8s，避免冲过/撞墙）；若仍未出现则用「W 前进 + 点跳跃安全区」再靠近几步
    （翻上柜台/跨过门槛，每步后 OCR）；仍未出现才原地转一圈（只转镜头不移动）检查，
    最后再补一小段前进（8×0.15s=1.2s）并复查。全程只在到达朝向上前进，不按 S 回退、
    不绕圈漂移，不能再把角色带出店外。
    """

    PROMPT_NODE = "MakeCoffeeAndroidEnterShop"
    # 120px ≈ 31.6°；170px ≈ 45°，8 个方向一圈
    TURN_DRAG_PX = 170
    TURN_STEPS = 8
    TURN_DURATION_SECONDS = 0.2
    # 小步前进：每 0.15s 检查一次，避免跨过约 1m 的交互提示范围
    APPROACH_PULSE_SECONDS = 0.15
    APPROACH_STAGE_1_PULSES = 12  # 最多 1.8s
    APPROACH_STAGE_2_PULSES = 8   # 原地转一圈后最多再补 1.2s
    # 跳跃按钮：Android 1280x720 右上跳跃键安全区（旧翻柜台方案同一标定）
    JUMP_RECT = [1119, 509, 17, 17]
    APPROACH_JUMP_PULSES = 4
    APPROACH_JUMP_SECONDS = 0.45
    MAX_SEARCH_SECONDS = 35.0

    def run(
        self, context: Context, argv: CustomAction.RunArg
    ) -> CustomAction.RunResult:
        if sys.platform != "android":
            return CustomAction.RunResult(success=True)
        controller = context.tasker.controller
        deadline = time.monotonic() + self.MAX_SEARCH_SECONDS
        logger.info(
            "coffee_vault_counter_android: search start timeout=%.0fs pulse=%.2fs s1=%d s2=%d jump=%d",
            self.MAX_SEARCH_SECONDS,
            self.APPROACH_PULSE_SECONDS,
            self.APPROACH_STAGE_1_PULSES,
            self.APPROACH_STAGE_2_PULSES,
            self.APPROACH_JUMP_PULSES,
        )

        def prompt_visible() -> bool:
            img = get_image(controller)
            if img is None or getattr(img, "size", 0) == 0:
                return False
            try:
                result = context.run_recognition(self.PROMPT_NODE, img)
            except Exception:
                return False
            return bool(result and result.hit)

        def walk_forward(seconds: float) -> None:
            controller.post_key_down(87).wait()  # W：前进（浮动摇杆）
            try:
                time.sleep(seconds)
            finally:
                try:
                    controller.post_key_up(87).wait()
                except Exception:
                    pass

        def walk_forward_jump(seconds: float) -> None:
            """W 前进同时点击右上跳跃键安全区。"""
            controller.post_key_down(87).wait()
            try:
                time.sleep(0.12)
                click_rect(controller, self.JUMP_RECT, delay=0.05)
                remaining = max(0.0, seconds - 0.17)
                if remaining > 0:
                    time.sleep(remaining)
            finally:
                try:
                    controller.post_key_up(87).wait()
                except Exception:
                    pass

        def turn_45() -> None:
            look_relative(
                controller,
                self.TURN_DRAG_PX,
                0,
                steps=self.TURN_STEPS,
                duration=self.TURN_DURATION_SECONDS,
                contact=7,
            )
            time.sleep(0.25)

        def should_abort(tag: str) -> bool:
            if context.tasker.stopping:
                return True
            if time.monotonic() >= deadline:
                logger.warning(
                    "coffee_vault_counter_android: search timeout tag=%s", tag
                )
                return True
            return False

        def approach(tag: str, max_pulses: int) -> bool:
            for step in range(max_pulses):
                if should_abort("%s_step_%d" % (tag, step + 1)):
                    return False
                walk_forward(self.APPROACH_PULSE_SECONDS)
                time.sleep(0.10)
                if prompt_visible():
                    logger.info(
                        "coffee_vault_counter_android: prompt found tag=%s step=%d",
                        tag,
                        step + 1,
                    )
                    return True
            return False

        def approach_jump(tag: str, max_pulses: int) -> bool:
            for step in range(max_pulses):
                if should_abort("%s_step_%d" % (tag, step + 1)):
                    return False
                walk_forward_jump(self.APPROACH_JUMP_SECONDS)
                time.sleep(0.10)
                if prompt_visible():
                    logger.info(
                        "coffee_vault_counter_android: prompt found tag=%s step=%d",
                        tag,
                        step + 1,
                    )
                    return True
            return False

        def scan_in_place(tag: str) -> bool:
            for i in range(self.TURN_STEPS):
                if should_abort("%s_turn_%d" % (tag, i)):
                    return False
                if prompt_visible():
                    logger.info(
                        "coffee_vault_counter_android: prompt found tag=%s turn=%d",
                        tag,
                        i,
                    )
                    return True
                turn_45()
            if prompt_visible():
                logger.info("coffee_vault_counter_android: prompt found tag=%s end", tag)
                return True
            return False

        # 0) 先看当前到达帧是否已经能识别到提示。
        if prompt_visible():
            logger.info("coffee_vault_counter_android: prompt found tag=arrival")
            return CustomAction.RunResult(success=True)

        # 1) 保持到达朝向，小步靠近柜台（每步 OCR，命中立即停，避免冲过提示范围）。
        if approach("approach_1", self.APPROACH_STAGE_1_PULSES):
            return CustomAction.RunResult(success=True)
        if should_abort("after_approach_1"):
            return CustomAction.RunResult(success=False)
        logger.debug("coffee_vault_counter_android: approach_1 miss, try forward+jump")

        # 1b) 前进 + 跳（点右上跳跃键安全区），翻上柜台/跨过门槛再检查。
        if approach_jump("approach_jump", self.APPROACH_JUMP_PULSES):
            return CustomAction.RunResult(success=True)
        if should_abort("after_approach_jump"):
            return CustomAction.RunResult(success=False)
        logger.debug("coffee_vault_counter_android: approach_jump miss, scan in place")

        # 2) 原地转一圈（只转镜头不位移），排除朝向/镜头角度因素。
        if scan_in_place("in_place_after_approach_1"):
            return CustomAction.RunResult(success=True)
        if should_abort("after_scan"):
            return CustomAction.RunResult(success=False)

        # 3) 仍未出现，转一圈回到原朝向后，再补一小段前进并复查。
        if approach("approach_2", self.APPROACH_STAGE_2_PULSES):
            return CustomAction.RunResult(success=True)
        if should_abort("after_approach_2"):
            return CustomAction.RunResult(success=False)
        if scan_in_place("in_place_after_approach_2"):
            return CustomAction.RunResult(success=True)

        found = bool(prompt_visible())
        if not found:
            logger.warning(
                "coffee_vault_counter_android: prompt not found after approach(%d+%d+jump%d) + in-place scans",
                self.APPROACH_STAGE_1_PULSES,
                self.APPROACH_STAGE_2_PULSES,
                self.APPROACH_JUMP_PULSES,
            )
        return CustomAction.RunResult(success=found)


@AgentServer.custom_action("auto_make_coffee_lite")
class AutoMakeCoffeeLite(CustomAction):

    def run(
        self, context: Context, argv: CustomAction.RunArg
    ) -> CustomAction.RunResult:
        PrintT(context, "coffee.started")
        controller = context.tasker.controller
        make_count = 10
        check_freq = 0.5
        timeout = 5
        if argv.custom_action_param:
            try:
                params = json.loads(argv.custom_action_param)
                make_count = params.get("count", 10)
                check_freq = params.get("freq", 0.5)
                timeout = params.get("timeout", 5)
            except json.JSONDecodeError as e:  
                PrintT(context,  
                    f"[AutoCoffeeLite] Failed to parse custom_action_param as JSON: {e}. "  
                    f"Raw value: {argv.custom_action_param!r}"  
                )  

        for count in range(make_count):
            if context.tasker.stopping:
                return CustomAction.RunResult(success=False)
            PrintT(context, "coffee.making", count + 1, make_count)

            # Step 1: 选择关卡
            PrintT(context, "coffee.step_wait_start")
            while True:
                if context.tasker.stopping:
                    return CustomAction.RunResult(success=False)
                img = get_image(controller)
                start_result = context.run_recognition("MakeCoffeeStart", img)
                if start_result and start_result.hit:
                    while True:
                        if context.tasker.stopping:
                            return CustomAction.RunResult(success=False)
                        target_result = context.run_recognition(
                            "MakeCoffeeTargetCoffeeMaster", img
                        )
                        if target_result and target_result.hit:
                            break
                        if sys.platform == "android":
                            _android_scroll_stage_list(controller)
                        else:
                            context.run_action("MakeCoffeeScrollToTop")
                        time.sleep(1)
                        if context.tasker.stopping:
                            return CustomAction.RunResult(success=False)
                        img = get_image(controller)

                    click_rect_multiple(
                        controller,
                        [
                            target_result.box.x,
                            target_result.box.y,
                            target_result.box.w,
                            target_result.box.h,
                        ],
                    )
                    img = get_image(controller)
                    start_result = context.run_recognition("MakeCoffeeStart", img)
                    if not (start_result and start_result.hit):
                        time.sleep(check_freq)
                        continue

                    PrintT(context, "coffee.step_start_click")
                    click_rect_multiple(
                        controller,
                        [
                            start_result.box.x,
                            start_result.box.y,
                            start_result.box.w,
                            start_result.box.h,
                        ],
                    )
                    time.sleep(3)
                    break
                time.sleep(check_freq)
            

            # Step 2: 制作三道菜
            PrintT(context, "coffee.step_making_dishes")

            make_croissant(context)
            make_cake(context)
            make_bread(context)

            # Step 3: 达成营业额
            PrintT(context, "coffee.step_wait_star")
            start_time = time.time()
            exit_roi = EXIT_ROI
            while True:
                if context.tasker.stopping:
                    return CustomAction.RunResult(success=False)
                if time.time() - start_time > timeout:
                    return CustomAction.RunResult(success=False)
                img = get_image(controller)
                star_result = context.run_recognition("MakeCoffeeStar", img)
                if star_result and star_result.hit:
                    PrintT(context, "coffee.step_star_click")
                    click_exit_button(context, controller, img, exit_roi)
                    time.sleep(1)
                    break
                time.sleep(2)

            # Step 4: 点击领取
            PrintT(context, "coffee.step_wait_claim")
            if not wait_and_claim(context, controller, check_freq, timeout=timeout):
                logger.warning("AutoCoffeeLite wait_and_claim failed or timed out")
                return CustomAction.RunResult(success=False)

            PrintT(context, "coffee.round_finished")
            if sys.platform != "android":
                # Android 领取后直接回到选择关卡页面；不发送 F（TouchKeyMap 会把 F
                # 映射成世界交互点 (885,389)，在选关页上会误点）。
                press_key_f(controller)

            time.sleep(2)
            PrintT(context, "coffee.iteration_done")

        PrintT(context, "coffee.all_done")
        return CustomAction.RunResult(success=True)
