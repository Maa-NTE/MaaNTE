import json
import math
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

from maa.context import Context

from utils.maafocus import PrintT

from ..Common.logger import get_logger
from ..Common.utils import look_relative
from .angle_predictor import AnglePredictionResult, AnglePredictor
from .coordinate_position import CoordinatePositionProvider
from .debug_windows import close_debug_windows, pump_debug_windows
from .map_locator import MapLocator

logger = get_logger(__name__)

_KEY_W = 87
_KEY_A = 65
_KEY_D = 68
_KEY_S = 83
_KEY_SPACE = 0x20
_NETWORK_FRAME_INTERVAL = 1.0 / 60.0
# 单次 update（截图+定位+朝向）耗时超过该值时，按低性能模式每帧只前进一个短脉冲，
# 避免感知更新期间 W 一直按住导致低帧率下盲走/冲过路径点或撞墙。
_SLOW_UPDATE_SECONDS = 0.40
# 安卓视觉模式实测：look_relative 水平拖拽 100px ≈ 37°（约 2.7 px/°）。
# 仅用于视觉模式原地对齐转向；正常行走转向仍用 turn_pixels_per_degree 的保守换算，
# 避免改动已跑通的其他路线的手感。
_ANDROID_VISION_ALIGN_PPD = 2.7
# 视觉模式下距目标很近时，若朝向偏差仍很大，继续按住 W 边转边前进会绕目标兜圈
# （小地图坐标量化 + 箭头朝向反馈慢，实测在 (3524,5223) 连续 33 次 moving 不收敛）。
# 此距离内大偏差先松开 W 原地对正 + 短脉冲刷新箭头，再继续走。
_VISUAL_CLOSE_ALIGN_DISTANCE = 12.0
# 持续卡住多久后执行一次绕障动作（后退 + 侧向斜走），替代单纯后退。
_STUCK_ESCAPE_SECONDS = 3.0
_STUCK_ESCAPE_INTERVAL = 3.0

# 单次截图的最长等待时间：截图卡住时也必须回到循环顶部，让寻路超时和
# 任务停止信号有机会生效，避免整个路径点被一次卡死的截图拖住。
_CAPTURE_TIMEOUT = 10.0
_CAPTURE_POLL_INTERVAL = 0.02

# 空格键按住的时长，用于「按下」与「松开」之间留出一点游戏输入间隔。
_JUMP_HOLD = 0.05
# 以导航底图像素计，进入到达范围前留出一段落地距离。
_JUMP_APPROACH_MARGIN = 12.0
# 前进时允许坐标在 2 个底图像素内抖动，持续 2 秒才判定卡住。
_STALL_RADIUS = 2.0
_STALL_SECONDS = 2.0


@dataclass
class AnglePidController:
    """PID 输出角速度，按采样间隔换算成鼠标本次需要转过的角度。"""

    kp: float = 2.5
    ki: float = 0.15
    kd: float = 0.15
    output_limit: float = 35.0
    max_speed: float = 220.0  # 度/秒
    integral_limit: float = 60.0
    deadband: float = 4.0
    restart_margin: float = 2.0
    sample_interval: float = 0.12
    max_dt: float = 0.25
    derivative_filter_time: float = 0.18
    _integral: float = 0.0
    _last_error: float | None = None
    _last_heading: float | None = None
    _angular_speed: float = 0.0
    _last_time: float | None = None

    def reset(self) -> None:
        self._integral = 0.0
        self._last_error = None
        self._last_heading = None
        self._angular_speed = 0.0
        self._last_time = None

    def update(
        self, error: float, now: float, *, heading: float | None = None
    ) -> float:
        threshold = self.deadband
        if self._last_time is None:
            threshold += self.restart_margin
        if abs(error) <= threshold:
            self.reset()
            return 0.0

        elapsed = (
            self.sample_interval if self._last_time is None else now - self._last_time
        )
        if elapsed <= 0:
            return 0.0
        dt = min(elapsed, self.max_dt)

        # 目标在正后方时，细微噪声即可使 +179° 变成 -179°。沿已选方向掉头。
        if self._last_error is not None and error * self._last_error < 0:
            if abs(error) >= 170.0 and abs(self._last_error) >= 170.0:
                error += math.copysign(360.0, self._last_error)
            else:
                self._integral = 0.0

        # 只对实测朝向求导，路点或整数坐标引起的目标方向突变不会产生微分冲击。
        if heading is not None and self._last_heading is not None:
            rotation = (heading - self._last_heading + 180.0) % 360.0 - 180.0
            weight = elapsed / (self.derivative_filter_time + elapsed)
            self._angular_speed += weight * (rotation / elapsed - self._angular_speed)
        else:
            self._angular_speed = 0.0

        integral = max(
            -self.integral_limit, min(self.integral_limit, self._integral + error * dt)
        )
        speed = self.kp * error + self.ki * integral - self.kd * self._angular_speed
        direction = math.copysign(1.0, error)
        requested = direction * speed * dt
        # 给下一帧朝向反馈留出余量，制动时可停下等待，单帧不反打鼠标。
        limit = min(self.output_limit, self.max_speed * dt, abs(error) * 0.3)
        if 0.0 < requested < limit:
            self._integral = integral
        self._last_error = error
        self._last_heading = heading
        self._last_time = now
        return direction * max(0.0, min(requested, limit))


class WaypointNavigator:
    """根据实时位置和朝向，将角色移动到单个地图路径点。"""

    def __init__(
        self,
        context: Context,
        *,
        angle_backend: str = "auto",
        position_backend: str = "map",
        position_provider: CoordinatePositionProvider | None = None,
        tolerance: float = 80.0,
        max_duration: float | None = None,
        frame_interval: float = 0.1,
        debug: bool = False,
        on_frame: Callable[[Any, Any], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        self.context = context
        # Maa Agent 每次从同一个 Tasker 取 controller 都会替换原生代理。
        # 用独立的 Context 持有导航控制器，避免传送或拾取截图使它失效。
        self._controller_context = context.clone()
        self.controller = self._controller_context.tasker.controller
        self.tolerance = tolerance
        self.max_duration = max_duration
        self.debug = debug
        self.on_frame = on_frame
        self.should_cancel = should_cancel
        self.frame_interval = max(0.05, float(frame_interval))
        # 安卓触摸拖拽实测约 0.26°/px（≈3.8 px/°），桌面鼠标为 10 px/°。
        self.turn_pixels_per_degree = 3.8 if sys.platform == "android" else 10.0
        self.max_turn_degrees = 35.0
        self.resume_forward_degrees = 25.0

        self.align_threshold = 4.0
        self.move_pulse = 0.12
        self.key_refresh_interval = 0.5
        self.turn_pid = AnglePidController(
            output_limit=self.max_turn_degrees,
            deadband=self.align_threshold,
            sample_interval=self.move_pulse,
        )
        self.w_down = False
        self.space_down = False
        self._last_w_down_at = 0.0
        # 传送落地后的初始朝向读数可能不可靠；为 True 时跳过第一次相机转向直接前进，
        # 交给下一帧的朝向反馈纠偏（由超强音 Android 进入流程按需开启）。
        self.skip_initial_turn = False
        # 视觉模式原地对齐：小地图箭头是角色朝向，只有在按前进（W）时才会刷新为
        # 当前镜头朝向。传送落地后箭头可能还停在传送前的旧朝向；另外边走边转在
        # 镜头大角度偏转时会沿弧线撞墙甚至爬墙。开启后：
        #   1) 首次移动前先打一个短前进脉冲刷新箭头，再按真实朝向计算转向；
        #   2) 朝向偏差超过 vision_align_threshold 时松开前进、原地拖镜头，再用
        #      短脉冲刷新箭头供下一帧确认，不持续按住 W。
        self.vision_align_before_move = False
        self.vision_align_threshold = 45.0
        self.vision_align_pulse = 0.25
        self.vision_align_settle = 0.12
        self._vision_heading_synced = False
        # 卡住时是否用跳跃尝试脱困。部分场景跳跃会让角色扒上墙/翻出路线，反而彻底迷路，
        # 需要稳妥步行时由调用方关闭（只保留后退脱困）。
        self.stuck_jump_enabled = True
        # 精细步进：>0 时前进键不再持续按住，而是每帧只按这么久的短脉冲（走一小步就松开），
        # 让截图定位、朝向识别和转镜头在角色停下时完成。室内/窄小空间路径点密集且转向
        # 角度大，连续按 W 会在一帧感知间隔内冲过头，识别和转向都跟不上。
        # 脉冲至少 0.3s：低帧率下更短的按键可能整帧丢失（角色原地不动，误判卡死）。
        self.pulse_forward_seconds = 0.0

        # 周期性跳跃参数
        self.jump_interval = 3.0
        self.jump_hold = _JUMP_HOLD
        self.jump_enabled = False
        self._next_jump_at: float | None = None

        # 接近目标点时用当前帧判断交互提示是否已出现（如「钓鱼」），出现则提前停止寻路，
        # 避免已经可以交互还继续往前走导致跑过头。
        self.stop_predicate: Callable[[Any], bool] | None = None
        self.stop_check_radius = 30.0
        self.stop_check_interval = 0.5
        self._last_stop_check_at = 0.0
        self.last_frame: Any = None

        # move_to() 结束原因：arrived / timeout / cancelled / stopped。
        # RouteRunner 依据它区分「寻路超时」与「路线被停止、清空或替换」。
        self.last_stop_reason: str | None = None

        self.current_point: tuple[int, int] | None = None
        self.locator: MapLocator | None = None
        self.position_provider: CoordinatePositionProvider | None = None
        self._owned_position_provider: CoordinatePositionProvider | None = None
        self.predictor: AnglePredictor | None = None
        self._visual_settings: tuple[str, bool] | None = None
        self._network_position_reported = False
        try:
            if position_provider is None:
                self._owned_position_provider = CoordinatePositionProvider(
                    position_backend, debug=debug
                )
                position_provider = self._owned_position_provider
            self.configure_positioning(
                position_provider, angle_backend, frame_interval, debug
            )
        except Exception:
            self.close()
            raise

    def configure_positioning(
        self,
        provider: CoordinatePositionProvider,
        angle_backend: str,
        frame_interval: float,
        debug: bool,
    ) -> None:
        previous_provider = self.position_provider
        self.position_provider = provider
        self.debug = debug
        provider.debug = debug
        if not provider.uses_visual_positioning():
            self.frame_interval = _NETWORK_FRAME_INTERVAL
            self.map_size = MapLocator.MAP_SIZE
            if provider is not previous_provider:
                logger.debug(
                    "Navi network pose active: visual angle predictor disabled, "
                    "control_rate=60Hz",
                    extra={"file_only": True},
                )
            return

        self.frame_interval = max(0.05, float(frame_interval))
        if self.locator is None or self.locator.debug != debug:
            if self.locator is not None:
                self.locator.close()
                self.locator = None
            self.locator = MapLocator(debug=debug)
        self.map_size = self.locator.origin_w, self.locator.origin_h
        if self._visual_settings != (angle_backend, debug):
            if self.predictor is not None:
                self.predictor.close()
                self.predictor = None
            self._visual_settings = None
            self.predictor = AnglePredictor(
                backend=angle_backend, threshold=0.0, debug=debug
            )
            self._visual_settings = (angle_backend, debug)

    def reset_jumps(self) -> None:
        self._next_jump_at = None

    def set_jump_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled != self.jump_enabled:
            # 切换跳跃开关时重置计时。否则复用同一个导航器时，关闭跳跃期间
            # 已经过期的计时会让下一次开启立刻起跳。
            self._next_jump_at = None
        self.jump_enabled = enabled

    def jump(self) -> None:
        """按一次空格跳跃。

        只要按下过空格，就一定会补发松开按键，避免异常路径把空格键留在按下
        状态，导致角色持续起跳。
        """
        self.space_down = True
        try:
            self.controller.post_key_down(_KEY_SPACE).wait()
            time.sleep(self.jump_hold)
        finally:
            try:
                self.controller.post_key_up(_KEY_SPACE).wait()
            finally:
                self.space_down = False

    def _screencap(self, deadline: float | None = None):
        """截取一帧，等待过程受超时与任务停止信号约束。

        框架的 Job.wait() 没有超时参数，因此这里改为轮询作业状态；一旦截图长
        时间不返回，就放弃本次截图，让调用方回到循环顶部重新检查截止时间。
        """
        job = self.controller.post_screencap()
        poll_deadline = time.monotonic() + _CAPTURE_TIMEOUT
        if deadline is not None:
            poll_deadline = min(poll_deadline, deadline)
        while not job.done:
            if self.context.tasker.stopping:
                return None
            if time.monotonic() >= poll_deadline:
                logger.warning(
                    "WaypointNavigator screencap stalled, dropping this frame"
                )
                return None
            time.sleep(_CAPTURE_POLL_INTERVAL)
        return job.get()

    def update(self, deadline: float | None = None) -> tuple[Any, Any] | None:
        assert self.position_provider is not None
        if self.position_provider.uses_visual_positioning():
            frame = self._screencap(deadline)
            if frame is None:
                if self.debug:
                    pump_debug_windows()
                return None
            self.last_frame = frame
            assert self.predictor is not None
            location = self.position_provider.locate(self.locator, frame)
            angle = self.predictor.predict(frame)
        else:
            location = self.position_provider.locate(None, None)
            if location.found and not self._network_position_reported:
                PrintT(self.context, "navi.network_positioning_active")
                self._network_position_reported = True
            angle = AnglePredictionResult(
                found=location.found and location.camera_heading is not None,
                angle=location.camera_heading,
                confidence=1.0 if location.camera_heading is not None else 0.0,
            )
        if location.found and location.point is not None:
            self.current_point = location.point
        if self.on_frame is not None:
            self.on_frame(location, angle)
        return location, angle

    def move_to(
        self, target: tuple[int, int], *, jump_when_stuck: bool = False
    ) -> bool:
        try:
            return self._move_to(target, jump_when_stuck=jump_when_stuck)
        except Exception:
            # 任何异常退出都要松开按住的按键，避免把 W/空格留在按下状态。
            try:
                self.release()
            except Exception as exc:  # noqa: BLE001 - 保留原始异常
                logger.warning("WaypointNavigator release on error failed: %s", exc)
            raise

    def _move_to(
        self, target: tuple[int, int], *, jump_when_stuck: bool = False
    ) -> bool:
        target_x, target_y = target
        deadline = (
            time.monotonic() + self.max_duration
            if self.max_duration is not None
            else None
        )
        last_log_time = 0.0
        turn_in_place = False
        stall_anchor: tuple[int, int] | None = None
        stall_since = 0.0
        progress_anchor: tuple[int, int] | None = None
        progress_since = time.monotonic()
        next_unstick_jump = 0.0
        next_backoff = 0.0
        escape_cycle = 0
        self._last_stop_check_at = 0.0
        self.turn_pid.reset()
        self.last_stop_reason = None

        while not self.context.tasker.stopping:
            if deadline is not None and time.monotonic() >= deadline:
                logger.info("WaypointNavigator timeout: target=%s", target)
                self.release()
                self.last_stop_reason = "timeout"
                return False
            if self.should_cancel is not None and self.should_cancel():
                # 路线被停止、清空或被替换属于取消，不是寻路超时
                self.release()
                self.last_stop_reason = "cancelled"
                return False

            started = time.perf_counter()
            update_started = time.perf_counter()
            result = self.update(deadline)
            update_cost = time.perf_counter() - update_started

            if result is None:
                stall_anchor = None
                progress_anchor = None
                # 截图卡住/超时导致本帧无法定位：先松开前进键，
                # 避免在下一帧感知更新完成前一直按住 W 盲走。
                self.release_forward()
                self.sleep_remaining(started)
                continue
            location, angle = result
            if (
                not location.found
                or location.point is None
                or not angle.found
                or angle.angle is None
            ):
                stall_anchor = None
                self.turn_pid.reset()
                self.release()
                self.sleep_remaining(started)
                continue

            current_x, current_y = location.point
            dx = target_x - current_x
            dy = target_y - current_y
            distance = math.hypot(dx, dy)

            if self.stop_predicate is not None and distance <= self.stop_check_radius:
                check_now = time.monotonic()
                if check_now - self._last_stop_check_at >= self.stop_check_interval:
                    self._last_stop_check_at = check_now
                    frame = self.last_frame
                    if frame is not None:
                        # 检测交互提示期间先停下，避免识别耗时里继续盲走跑过头
                        self.release_forward()
                        try:
                            matched = bool(self.stop_predicate(frame))
                        except Exception as exc:  # noqa: BLE001 - 检查失败继续寻路
                            logger.debug(
                                "WaypointNavigator stop predicate failed: %s", exc
                            )
                            matched = False
                        if matched:
                            logger.info(
                                "WaypointNavigator stop predicate hit: target=%s "
                                "current=%s distance=%.1f",
                                target,
                                location.point,
                                distance,
                            )
                            self.release()
                            self.last_stop_reason = "target_reached"
                            return True

            if deadline is not None and time.monotonic() >= deadline:
                logger.info(
                    "WaypointNavigator timeout after localization: target=%s "
                    "current=%s distance=%.1f",
                    target,
                    location.point,
                    distance,
                )
                self.release()
                self.last_stop_reason = "timeout"
                return False
            if distance <= self.tolerance:
                logger.info(
                    "WaypointNavigator arrived: target=%s current=%s distance=%.1f",
                    target,
                    location.point,
                    distance,
                )
                self.release()
                self.last_stop_reason = "arrived"
                return True

            desired_angle = math.degrees(math.atan2(dx, -dy)) % 360.0
            angle_delta = (desired_angle - angle.angle + 540.0) % 360.0 - 180.0
            now_stuck = time.monotonic()
            if (
                progress_anchor is None
                or math.dist(location.point, progress_anchor) >= 2.0
            ):
                progress_anchor = location.point
                progress_since = now_stuck
            stuck_seconds = now_stuck - progress_since
            # 视觉模式下朝向来自角色箭头，只会在角色移动时更新。角色被障碍物
            # 卡住时若继续拖拽视角，箭头方向不变会导致原地无限旋转。
            # 精细步进模式每帧只走一小步，进度锚点刷新间隔更长，卡住判定阈值要相应放宽。
            stuck_threshold = 3.5 if self.pulse_forward_seconds > 0.0 else 1.2
            stuck = location.camera_heading is None and stuck_seconds >= stuck_threshold
            if self.vision_align_before_move and location.camera_heading is None:
                if not self._vision_heading_synced:
                    # 传送落地后小地图箭头可能仍是旧朝向：先短按一下前进让箭头刷新为
                    # 当前镜头朝向，只移动一两像素，不会冲进墙里。
                    logger.info(
                        "WaypointNavigator vision heading sync: target=%s "
                        "angle=%.1f pulse=%.2fs",
                        target,
                        angle.angle,
                        self.vision_align_pulse,
                    )
                    self.release_forward()
                    self.pulse_forward(self.vision_align_pulse)
                    self._vision_heading_synced = True
                    self.turn_pid.reset()
                    if not self.sleep_interruptible(self.vision_align_settle):
                        self.release()
                        self.last_stop_reason = "stopped"
                        return False
                    self.sleep_remaining(started)
                    continue
                if abs(angle_delta) > self.vision_align_threshold:
                    # 大角度转向：松开前进，原地拖镜头后短按前进刷新箭头，
                    # 下一帧再确认朝向；避免边走边转沿弧线撞墙/爬墙。
                    turn_degrees = self.turn_pid.update(
                        angle_delta, now_stuck, heading=angle.angle
                    )
                    turn_dx = int(round(turn_degrees * _ANDROID_VISION_ALIGN_PPD))
                    logger.info(
                        "WaypointNavigator vision align turn: target=%s current=%s "
                        "angle=%.1f angle_delta=%.1f turn=%.1f dx=%d",
                        target,
                        location.point,
                        angle.angle,
                        angle_delta,
                        turn_degrees,
                        turn_dx,
                    )
                    self.release_forward()
                    if turn_dx != 0:
                        look_relative(
                            self.controller, turn_dx, 0, steps=8, duration=0.12
                        )
                    self.pulse_forward(self.vision_align_pulse)
                    progress_anchor = None
                    progress_since = time.monotonic()
                    if not self.sleep_interruptible(self.vision_align_settle):
                        self.release()
                        self.last_stop_reason = "stopped"
                        return False
                    self.sleep_remaining(started)
                    continue
            # 视觉模式近距离大角度偏差：不能继续按住 W 边转镜头（会绕近处目标兜圈）。
            # 与 vision_align 相同，先松开 W 原地转镜头，再短脉冲前进刷新小地图箭头。
            if (
                location.camera_heading is None
                and not self.vision_align_before_move
                and distance <= _VISUAL_CLOSE_ALIGN_DISTANCE
                and abs(angle_delta) > self.vision_align_threshold
            ):
                turn_degrees = self.turn_pid.update(
                    angle_delta, now_stuck, heading=angle.angle
                )
                turn_dx = int(round(turn_degrees * _ANDROID_VISION_ALIGN_PPD))
                logger.info(
                    "WaypointNavigator close visual align turn: target=%s current=%s "
                    "distance=%.1f heading=%.1f angle_delta=%.1f turn=%.1f dx=%d",
                    target,
                    location.point,
                    distance,
                    angle.angle,
                    angle_delta,
                    turn_degrees,
                    turn_dx,
                )
                self.release_forward()
                if turn_dx != 0:
                    look_relative(
                        self.controller, turn_dx, 0, steps=8, duration=0.12
                    )
                self.pulse_forward(self.vision_align_pulse)
                progress_anchor = None
                progress_since = time.monotonic()
                if not self.sleep_interruptible(self.vision_align_settle):
                    self.release()
                    self.last_stop_reason = "stopped"
                    return False
                self.sleep_remaining(started)
                continue
            # 原地转身后多对准一点再恢复前进，避免在 35° 附近反复松按 W。
            move_threshold = (
                self.resume_forward_degrees if turn_in_place else self.max_turn_degrees
            )
            facing_target = abs(angle_delta) <= move_threshold
            turn_in_place = location.camera_heading is not None and not facing_target
            if turn_in_place and self.w_down:
                self.release()
            if stuck:
                turn_degrees = 0.0
                turn_dx = 0
            else:
                turn_degrees = self.turn_pid.update(
                    angle_delta, now_stuck, heading=angle.angle
                )
                turn_dx = int(round(turn_degrees * self.turn_pixels_per_degree))
                if turn_dx != 0 and self.skip_initial_turn:
                    logger.info(
                        "WaypointNavigator skip initial turn: target=%s angle_delta=%.1f dx=%d",
                        target,
                        angle_delta,
                        turn_dx,
                    )
                    self.skip_initial_turn = False
                    turn_dx = 0
                    turn_degrees = 0.0
                if turn_dx != 0:
                    look_relative(
                        self.controller, turn_dx, 0, steps=8, duration=0.12
                    )
            if not turn_in_place:
                if self.pulse_forward_seconds > 0.0:
                    # 精细步进：转镜头后只按一小步就松开，下一帧截图定位时角色是停着的
                    self.pulse_forward(self.pulse_forward_seconds)
                else:
                    self.press_forward()

            now = time.monotonic()
            near_target = distance <= self.tolerance + _JUMP_APPROACH_MARGIN
            if (
                jump_when_stuck
                and near_target
                and facing_target
                and location.camera_heading is not None
            ):
                if (
                    stall_anchor is None
                    or math.dist(location.point, stall_anchor) > _STALL_RADIUS
                ):
                    stall_anchor = location.point
                    stall_since = now
                elif now - stall_since >= _STALL_SECONDS:
                    logger.info(
                        "WaypointNavigator stall jump: target=%s current=%s distance=%.1f",
                        target,
                        location.point,
                        distance,
                    )
                    self.jump()
                    jump_when_stuck = False
                    self._next_jump_at = time.monotonic() + self.jump_interval
            else:
                stall_anchor = None

            if self.jump_enabled:
                if self._next_jump_at is None:
                    self._next_jump_at = now + self.jump_interval
                elif (
                    now >= self._next_jump_at
                    and facing_target
                    and not near_target
                ):
                    self.jump()
                    self._next_jump_at = time.monotonic() + self.jump_interval

            if stuck:
                # 视觉模式卡住：停止转视角，周期性跳跃尝试翻越，持续卡住则后退一步
                if (
                    self.stuck_jump_enabled
                    and now >= next_unstick_jump
                    and abs(angle_delta) <= 30.0
                ):
                    logger.info(
                        "WaypointNavigator stuck jump: target=%s current=%s "
                        "distance=%.1f angle_delta=%.1f stuck=%.1fs",
                        target,
                        location.point,
                        distance,
                        angle_delta,
                        stuck_seconds,
                    )
                    self.jump()
                    next_unstick_jump = now + 1.2
                escape_threshold = (
                    6.0 if self.pulse_forward_seconds > 0.0 else _STUCK_ESCAPE_SECONDS
                )
                if stuck_seconds >= escape_threshold and now >= next_backoff:
                    logger.info(
                        "WaypointNavigator stuck escape: target=%s current=%s "
                        "angle_delta=%.1f cycle=%d",
                        target,
                        location.point,
                        angle_delta,
                        escape_cycle,
                    )
                    self._escape_maneuver(escape_cycle, angle_delta)
                    escape_cycle += 1
                    next_backoff = time.monotonic() + _STUCK_ESCAPE_INTERVAL
                    progress_anchor = None
                    progress_since = time.monotonic()

            if not self.sleep_interruptible(self.move_pulse):
                self.release()
                self.last_stop_reason = "stopped"
                return False

            if update_cost >= _SLOW_UPDATE_SECONDS:
                # 低性能：感知更新慢，先松开前进键，下一帧重新按一个脉冲，
                # 防止截图/定位期间角色一直向前跑而走错路。
                self.release_forward()

            now = time.monotonic()
            if now - last_log_time >= 2.0:
                logger.info(
                    "WaypointNavigator moving: target=%s current=%s distance=%.1f "
                    "heading=%.1f angle_delta=%.1f turn=%.1f dx=%d ppd=%.1f forward=%s",
                    target,
                    location.point,
                    distance,
                    angle.angle,
                    angle_delta,
                    turn_degrees,
                    turn_dx,
                    self.turn_pixels_per_degree,
                    self.w_down,
                )
                last_log_time = now

            self.sleep_remaining(started)

        self.release()
        self.last_stop_reason = "stopped"
        return False

    def pulse_forward(self, hold: float) -> None:
        """精细步进：按住前进键 hold 秒后立即松开，避免感知更新间隔内盲走太远。"""
        if self.w_down:
            self.release_forward()
        self.press_forward()
        try:
            self.sleep_interruptible(hold)
        finally:
            self.release_forward()

    def press_forward(self) -> None:
        now = time.monotonic()
        if self.w_down and now - self._last_w_down_at < self.key_refresh_interval:
            return
        # 先记录按下状态再发按键：即使 post_key_down 抛异常，release() 也会补发松开。
        self.w_down = True
        self._last_w_down_at = now
        try:
            self.controller.post_key_down(_KEY_W).wait()
        except Exception:
            try:
                self.release_forward()
            except Exception as exc:  # noqa: BLE001 - 保留原始异常
                logger.warning("WaypointNavigator release_forward failed: %s", exc)
            raise

    def release_forward(self) -> None:
        """只松开前进键，不重置转向 PID（低性能脉冲模式使用）。"""
        self._last_w_down_at = 0.0
        if self.w_down:
            try:
                self.controller.post_key_up(_KEY_W).wait()
            finally:
                self.w_down = False

    def _hold_keys(self, keys: list[int], duration: float) -> None:
        try:
            for key in keys:
                self.controller.post_key_down(key).wait()
            end = time.monotonic() + duration
            while time.monotonic() < end:
                if self.context.tasker.stopping:
                    break
                time.sleep(min(0.05, max(0.0, end - time.monotonic())))
        finally:
            for key in reversed(keys):
                try:
                    self.controller.post_key_up(key).wait()
                except Exception:  # noqa: BLE001 - 松开按键失败不阻塞脱困
                    pass

    def _escape_maneuver(self, cycle: int, angle_delta: float) -> None:
        """卡住后的绕障动作：后退 + 斜向（W+A / W+D）绕过墙角/伞等障碍。

        优先朝目标偏转的一侧斜走，并左右交替；每两次加长后退距离。
        """
        self.release()
        side = _KEY_A if angle_delta < 0 else _KEY_D
        if cycle % 2 == 1:
            side = _KEY_D if side == _KEY_A else _KEY_A
        if cycle % 4 < 2:
            self._hold_keys([_KEY_S], 0.4)
            self._hold_keys([_KEY_W, side], 0.55)
        else:
            self._hold_keys([_KEY_S], 0.8)
            self._hold_keys([_KEY_W, side], 0.75)

    def release(self) -> None:
        self.turn_pid.reset()
        self._last_w_down_at = 0.0
        # 两个按键都要尽力松开：先空格后 W，任何一个失败都不影响另一个。
        try:
            if self.space_down:
                self.controller.post_key_up(_KEY_SPACE).wait()
        finally:
            self.space_down = False
            if self.w_down:
                try:
                    self.controller.post_key_up(_KEY_W).wait()
                finally:
                    self.w_down = False

    def close(self) -> None:
        try:
            self.release()
        finally:
            try:
                if self._owned_position_provider is not None:
                    self._owned_position_provider.close()
                    self._owned_position_provider = None
                self.position_provider = None
            finally:
                try:
                    if self.locator is not None:
                        self.locator.close()
                        self.locator = None
                finally:
                    try:
                        if self.predictor is not None:
                            self.predictor.close()
                            self.predictor = None
                    finally:
                        if self.debug:
                            close_debug_windows()

    def sleep_remaining(self, started: float) -> None:
        sleep_time = self.frame_interval - (time.perf_counter() - started)
        if sleep_time <= 0:
            return
        if not self.debug:
            time.sleep(sleep_time)
            return

        deadline = time.monotonic() + sleep_time
        while time.monotonic() < deadline:
            pump_debug_windows()
            time.sleep(min(0.05, abs(deadline - time.monotonic())))

    def sleep_interruptible(self, duration: float) -> bool:
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            if self.context.tasker.stopping:
                return False
            if self.debug:
                pump_debug_windows()
            time.sleep(min(0.05, abs(deadline - time.monotonic())))
        return True


def load_params(custom_action_param: Any) -> dict[str, Any]:
    if not custom_action_param:
        return {}
    if isinstance(custom_action_param, dict):
        return custom_action_param
    try:
        params = json.loads(custom_action_param)
    except Exception as exc:
        logger.warning("Parse custom_action_param failed: %s", exc)
        return {}
    return params if isinstance(params, dict) else {}
