"""同城派送。画面按高度归一到 720，订单靠左、详情靠右、弹窗居中。"""

import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from utils.logger import logger
from utils.maafocus import PrintT

FIRST_DELIVERY = "需先完成一次配送"
PENDING_FILE = Path(__file__).resolve().parents[3] / "config" / "city-delivery-pending.json"
MIN_TITLE_Y = 151
JOB_TIMEOUT = 5
IDLE_TIMEOUT = 300
BUSY = re.compile(r"已完成|已派遣|派遣中|派送中|配送中|已派送|已配送")
COUNTDOWN = re.compile(r"\d+(?:小?时|分钟|分\d+秒|秒)")


class Done(Exception):
    """游戏给出了正常的结束条件。"""


class Interrupted(Exception):
    pass


class FirstDeliveryRequired(Exception):
    """仅当前订单有首次配送要求，其他订单仍可派遣。"""


def first_delivery_required(message):
    # 客户端用词和顺序可能不同，不能把「已完成一次配送」之类的成功消息当作限制。
    if not re.search("派送|配送|运送|送达|送货|订单", message):
        return False
    if not re.search("需|请先|必须|未完成|尚未|无法|不能|才可|才能|方可|后可|后解锁|后开放", message):
        return False
    manual = re.search("亲自|自己|自行|手动", message)
    first = re.search("[一1１]次|首次|首单|初次|先完成|完成过", message)
    return bool((manual or first) and ("派遣" in message or (manual and first)))


def gold(a):
    return cv2.inRange(a, (0, 110, 200), (94, 245, 255))


def pink(a):
    return cv2.inRange(a, (85, 20, 205), (220, 135, 255))


def stars(a, x, y):
    # 星心间距约 18.6 像素。首颗必须点亮，避免把货物图标当星星。
    n = 0
    for i in range(5):
        cx = round(x + 18.6 * i)
        if np.count_nonzero(a[y - 6 : y + 7, cx - 6 : cx + 7]) < 37:
            break
        n += 1
    return n


def orders(img):
    """从可见的星星行定位订单，不依赖滚动后行首与视口对齐。"""
    mask = gold(img[:535, :200])
    rows = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if 88 <= x <= 97 and 118 <= y <= 519 and 8 <= w <= 17 and 8 <= h <= 17 and area >= 40:
            cy = int(y + h // 2)
            n = stars(mask, 99, cy)
            if n:
                rows.append((n, cy))
    return sorted(rows, key=lambda row: row[1])


def thumb_parts(img):
    # 拖动结束时滑块从约 198 变为 155。轨道约 30，限制宽度和高度排除箭头。
    area = img[120:530, 301:311]
    mask = cv2.inRange(area, (115, 115, 115), (255, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    return [
        (int(301 + x + w // 2), int(120 + y), int(h))
        for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:]
        if h >= 12 and 2 <= w <= 9
    ]


def thumb(img):
    parts = thumb_parts(img)
    return parts[0] if len(parts) == 1 and parts[0][2] >= 22 else None


def thumb_obscured(img):
    # 结算后的活动提示会横穿滚动条，曾将 206 像素的滑块截成仅 30 像素的上段。
    # 无滑块的短列表仍可正常选单。分段或顶部仅剩短条时等下一帧。
    parts = thumb_parts(img)
    return len(parts) > 1 or (len(parts) == 1 and parts[0][1] <= 125 and parts[0][2] < 48)


def available_driver(img):
    """按预估评级排列。可用头像带黄色状态图标，派遣中则有绿色字样。"""
    for y in (177, 324, 470):
        for x in (81, 204, 328):
            if np.count_nonzero(gold(img[y - 60 : y - 29, x + 28 : x + 58])) < 105:
                continue
            busy = cv2.inRange(img[y - 54 : y - 30, x - 29 : x + 29], (95, 170, 0), (215, 255, 80))
            if np.count_nonzero(busy) < 62:
                return x, y
    return None


class Frame:
    def __init__(self, context, raw):
        self.ctx = context
        self.scale = raw.shape[0] / 720
        self.w = round(raw.shape[1] / self.scale)
        if self.w < 1180:
            raise ValueError("unsupported aspect ratio")
        self.c = self.w // 2
        self.img = raw if self.scale == 1 else cv2.resize(raw, (self.w, 720), interpolation=cv2.INTER_AREA)
        self.cache = {}
        self.needs_first_delivery = False

    def read(self, *roi):
        if roi not in self.cache:
            self.cache[roi] = self._read(*roi)
        return self.cache[roi]

    def _read(self, x, y, r, b):
        crop = np.ascontiguousarray(self.img[y:b, x:r])
        detail = self.ctx.run_recognition("CityDeliveryOCR", crop)
        if detail is None:
            raise RuntimeError("OCR unavailable")
        lines = []
        for item in detail.filtered_results:
            a, d, w, h = item.box
            text = re.sub(r"\s+", "", item.text)
            lines.append((text, (x + a + w // 2, y + d + h // 2)))
        return lines

    def find(self, pattern, *roi):
        return next((pos for text, pos in self.read(*roi) if re.search(pattern, text)), None)

    def text(self, *roi):
        return "".join(t for t, _ in self.read(*roi))

    def check_notice(self):
        c = self.c
        msg = self.text(c - 320, 317, c + 320, 402)
        if re.search(r"(同时)?派遣(司机)?数量已达(到)?上限|同时派遣.{0,5}上限", msg):
            raise Done("full")
        if re.search(r"活力不足|活力已耗尽|没有可用司机|暂无可用司机|无可派遣司机", msg):
            raise Done("unavailable")
        # 横幅可能只出现一帧。订单前置条件优先于同一条提示中的「无法派遣」。
        self.needs_first_delivery = first_delivery_required(msg)
        if "无法派遣" in msg and not self.needs_first_delivery:
            raise Done("unavailable")
        return msg

    def manage_title(self):
        return self.find("派遣管理", self.c - 500, 80, self.c - 230, 160)

    def order_complete(self):
        return self.find("^订单完成$", self.c - 117, 113, self.c + 138, 163)

    def receipt_button(self):
        # 只点结算单底部的确认，不把其他弹窗的同名按钮当作结算。
        if self.order_complete():
            return self.find("^确认$", self.c - 40, 564, self.c + 175, 630)
        return None

    def manage_button(self):
        return self.find("派遣管理", 0, 540, 318, 681)

    def driver_tab(self):
        return self.find("派遣司机", self.w - 380, 22, self.w - 48, 80)

    def active_tab(self):
        return bool(np.count_nonzero(gold(self.img[26:72, -210:-65])) > 1650)

    def picker(self):
        return self.find("司机列表", 15, 70, 400, 120)

    def driver_name_matches(self, name):
        if not name:
            return False
        if self.text(480, 125, 620, 185) == name:
            return True
        # 黑色描边可能把「小马」读成「小吗」。只保留白色字芯，放大后独立复核完整姓名。
        crop = self.img[143:178, 515:641]
        mask = cv2.inRange(crop, (220, 220, 220), (255, 255, 255))
        if np.count_nonzero(mask) < 20:
            return False
        large = cv2.resize(mask, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        detail = self.ctx.run_recognition("CityDeliveryOCR", cv2.cvtColor(large, cv2.COLOR_GRAY2BGR))
        if detail is None or len(detail.filtered_results) != 1:
            return False
        item = detail.filtered_results[0]
        return item.score >= 0.90 and re.sub(r"\s+", "", item.text) == name

    def board(self):
        return self.manage_button() and (
            self.driver_tab() or self.find("今日派送", 22, 60, 290, 105) or self.find("刷新", 0, 540, 318, 681)
        )

    def button(self):
        return self.find("^派遣$", self.w - 370, 580, self.w - 20, 675)

    def row_selected(self, y):
        # 鼠标移开后选框可能由粉色变白；只检查左边缘，避开文字与货物图。
        edge = self.img[max(110, y - 42) : y + 9, 18:32]
        return np.count_nonzero(pink(edge)) > 48 or np.count_nonzero(np.min(edge, axis=2) > 155) > 48

    def unavailable_reason(self):
        # 订单详情的灰色「已完成」和结算弹窗「订单完成」是不同状态。
        action = self.text(self.w - 370, 580, self.w - 20, 675)
        blocked = BUSY.search(action) or re.search("不可派遣|无法派遣", action)
        return blocked.group() if blocked else None

    def row_title(self, y):
        if y < MIN_TITLE_Y:
            return ""
        return re.sub(r"[^\u4e00-\u9fff]", "", self.text(84, y - 48, 240, y - 15))

    def detail_matches(self, y):
        # 切换同星订单时左侧选框会先移动，右侧可能还在显示上一单。
        if y < MIN_TITLE_Y:
            return False
        title = self.row_title(y)
        detail = re.sub(r"[^\u4e00-\u9fff]", "", self.text(self.w - 306, 77, self.w - 102, 116))
        return min(len(title), len(detail)) >= 3 and (title in detail or detail in title)

    @staticmethod
    def status_label(text):
        if match := BUSY.search(text):
            return match.group()
        if COUNTDOWN.search(text):
            return "派遣中（倒计时）"
        return None

    def row_status(self, y, labels):
        # 「已完成」与倒计时同为绿色。先读本行文字，整列漏识别时才单独复核行尾。
        row = "".join(text for text, (x, cy) in labels if x > 220 and abs(cy - y - 10) <= 16)
        if status := self.status_label(row):
            return status
        badge = self.img[y : y + 20, 220:296]
        b, g, r = cv2.split(badge.astype(np.int16))
        green = (g > 105) & (g > r + 40) & (b > r + 25) & (g > b - 15)
        has_green = np.count_nonzero(green) >= 45 and np.count_nonzero(green.any(axis=0)) >= 16
        if has_green or np.count_nonzero(np.min(badge, axis=2) > 150) > 55:
            label = self.text(219, y - 14, 299, min(537, y + 23))
            if status := self.status_label(label):
                return status
            if has_green:
                # OCR 偶尔漏掉首字。其余读不清的绿色标签仍跳过，避免重复派遣。
                if "完成" in (row, label):
                    return "已完成"
                return "绿色状态（文字未识别）"
        return None

    def order_key(self, n, y):
        # 滚动后同一单的屏幕坐标会变。由滑块和行距估算其在整张列表中的位置。
        bar = thumb(self.img)
        offset = (bar[1] - 120) * 426 / bar[2] if bar else 0
        return n, round((y + offset - 166) / 77.4)

    def order_icon(self, y):
        # 只取货物图标下半部，列表首行被裁掉标题时也可比对。不要保留整帧。
        return self.img[y - 13 : y + 1, 46:78].copy()

    def identity(self, y):
        return self.row_title(y), self.order_icon(y)

    def matches_icon(self, y, icon):
        # 滑动或移除上一单后允许图标有几像素的位移。
        area = self.img[y - 16 : y + 4, 43:81]
        error = cv2.matchTemplate(area, icon, cv2.TM_SQDIFF_NORMED)
        return error.min() < 0.06

    def candidates(self, skipped, *, tracking=None, log=True):
        # 标签中心通常在星星下方约 10 像素。只排除同一行，保留同名、同星的其他单。
        labels = self.read(202, 105, 300, 537)
        visible = []
        for n, y in orders(self.img):
            # 相邻视口有重叠。残行只在能读全标题的上一屏参与排序，不记入跳过集合。
            if y < MIN_TITLE_Y:
                continue
            key = self.order_key(n, y)
            if key in skipped:
                continue
            if tracking and key in tracking:
                title, icon = tracking[key]
                if title and self.row_title(y) == title and self.matches_icon(y, icon):
                    skipped.add(key)
                    continue
            reason = self.row_status(y, labels)
            if not reason and self.row_selected(y) and self.detail_stars() == n:
                blocked = self.unavailable_reason()
                if blocked and self.detail_matches(y):
                    reason = blocked
            if reason:
                if log:
                    logger.info("[CityDelivery] 跳过 %d 星订单 y=%d，%s", n, y, reason)
                skipped.add(key)
            else:
                visible.append((n, y))
        return visible

    def detail_stars(self):
        return stars(gold(self.img[140:190, -170:]), 32, 25)

    def has_plus(self):
        # 空位的加号是灰色的。闪银的眼睛、头发和脸颊也会形成亮十字和四个暗点。
        slot = self.img[99:128, -85:-56]
        if np.ptp(slot, axis=2).mean() > 15:
            return False
        box = cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY)
        return (
            box[13:16, 6:23].mean() > 100
            and box[6:23, 13:16].mean() > 100
            and all(box[y - 2 : y + 3, x - 2 : x + 3].mean() < 85 for x in (7, 21) for y in (7, 21))
        )

    def is_empty(self):
        if orders(self.img) or thumb(self.img) or self.detail_stars():
            return False
        content = self.text(20, 110, 310, 535)
        if re.search(r"(暂无|没有|当前无|已无|无可|无待).{0,7}(订单|派送|委托)|订单.{0,6}(完成|接取完|清空)", content):
            return True
        # 纯空白列表也允许刷新。疑似仍有卡片或只是漏识别时不消耗次数。
        area = self.img[115:530, 32:295]
        return not re.search("[\u4e00-\u9fff]{2,}", content) and np.count_nonzero(cv2.Canny(area, 55, 130)) < 650


class Delivery:
    def __init__(self, context):
        self.ctx = context
        self.controller = context.tasker.controller
        self.progress()
        self.stage = "start"
        self.tracking = {}
        self.tab_unconfirmed = False

    def progress(self):
        # 仅在提交或刷新得到确认后续期。反复滚动、反复识别不算进展。
        self.until = time.monotonic() + IDLE_TIMEOUT

    def wait_job(self, job, *, releasing=False):
        # MaaFramework Job.wait() 没有超时参数，轮询作业状态才能响应任务停止。
        deadline = time.monotonic() + JOB_TIMEOUT
        while not job.done:
            if not releasing:
                self.guard()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"controller job: {self.stage}")
            time.sleep(0.025)
        return job.succeeded

    def guard(self):
        if self.ctx.tasker.stopping:
            raise Interrupted()
        if time.monotonic() > self.until:
            raise TimeoutError(self.stage)

    def capture(self):
        self.guard()
        if not self.wait_job(self.controller.post_screencap()):
            raise RuntimeError("screencap failed")
        f = Frame(self.ctx, self.controller.cached_image)
        f.check_notice()
        return f

    def wait(self, stage, match, stable=False, timeout=12, *, attempting=False):
        self.stage = stage
        end = time.monotonic() + timeout
        previous = None
        while time.monotonic() < end:
            f = self.capture()
            if f.needs_first_delivery and attempting:
                raise FirstDeliveryRequired
            # 等上一单的横幅消失再做下一步，避免同一提示误伤下一单。
            key = None if f.needs_first_delivery else match(f)
            if key and (not stable or previous == key):
                return f
            # 切页期间可能先得到 numpy.bool_(False)，下一帧才是订单元组。
            # 未命中时重置稳定性判断，避免 NumPy 把异构元组转成数组。
            previous = key if key else None
            time.sleep(0.12)
        raise TimeoutError(stage)

    def act(self, f, point=None, key=None, drag=None):
        self.guard()
        if key is not None:
            job = self.controller.post_click_key(key)
        elif drag:
            coords = [round(v * f.scale) for v in drag]
            job = self.controller.post_swipe(*coords, 350)
        else:
            x, y = point
            job = self.controller.post_click(round(x * f.scale), round(y * f.scale))
        if not self.wait_job(job):
            raise RuntimeError("input failed")
        logger.debug("[CityDelivery] %s click=%s key=%s drag=%s", self.stage, point, key, drag)

    def open_tile(self, f, locate, source, destinations, alternate):
        """先定位并悬停。只在同一入口仍稳定存在时按下，切页后不再点击旧坐标。"""

        def page(a):
            state, _ = locate(a)
            return state if state in destinations else None

        def press(a, offset):
            x, y = locate(a)[1]
            target = (x + offset[0], y + offset[1])
            px, py = (round(v * a.scale) for v in target)
            self.guard()
            moved = self.wait_job(self.controller.post_touch_move(px, py))

            def focused(b):
                state, point = locate(b)
                if state in destinations:
                    return state
                if (
                    state == source
                    and a.scale == b.scale
                    and a.w == b.w
                    and abs(point[0] - x) <= 12
                    and abs(point[1] - y) <= 12
                ):
                    return source
                return None

            b = self.wait(source + " focus", focused, stable=True)
            if page(b):
                return b
            self.guard()
            logger.debug("[CityDelivery] %s hover=%s press=%s", source, moved, target)
            down = self.controller.post_touch_down(px, py)
            try:
                if not self.wait_job(down):
                    raise RuntimeError("menu press failed")
                time.sleep(0.15)  # 按压时长，覆盖多个游戏帧。
            finally:
                if not self.wait_job(self.controller.post_touch_up(), releasing=True):
                    raise RuntimeError("menu release failed")
            return None

        seen = press(f, (0, 0))
        if seen is not None:
            return seen
        released = time.monotonic()

        def transition(a):
            state, _ = locate(a)
            if state in destinations:
                return state
            if state == source and time.monotonic() - released >= 1.8:
                return source
            return None

        f = self.wait(source + " transition", transition, stable=True)
        if page(f):
            return f
        # 招牌文字可能只触发了高亮。确认原页面仍在后，改点发光底座或卡片内部。
        logger.info("[CityDelivery] %s still visible, activating tile body", source)
        seen = press(f, alternate)
        if seen is not None:
            return seen
        return self.wait(source + " destination", page, stable=True)

    def open(self):
        """支持大世界、都市大亨、都市闲趣、订单页和派遣管理页起步。"""

        def locate(f):
            c = f.c
            if f.manage_title() or f.board() or f.order_complete():
                return "ready", None
            if f.picker() and f.active_tab():
                return "picker", None
            card = f.find("同城派送", c - 360, 310, c - 135, 400)
            if card:
                return "card", card
            icon = f.find("都市闲趣", c - 110, 213, c + 175, 350)
            if icon:
                return "city", icon
            if f.find("F5", 0, 25, 320, 82) and f.find("ESC", f.w - 135, 28, f.w, 90):
                return "world", None
            world = self.ctx.run_recognition("InWorld", f.img)
            if world and world.hit:
                return "world", None
            return "unknown", None

        f = self.wait("open", lambda a: locate(a)[0] != "unknown")
        if locate(f)[0] == "picker":
            self.act(f, key=27)
            f = self.wait("leave picker", lambda a: locate(a)[0] == "ready")
        if locate(f)[0] == "world":
            self.act(f, key=116)
            f = self.wait("enter tycoon", lambda a: locate(a)[0] in ("city", "card", "ready"))
        if locate(f)[0] == "city":
            f = self.open_tile(f, locate, "city", ("card", "ready"), (5, 49))
        if locate(f)[0] == "card":
            f = self.open_tile(f, locate, "card", ("ready",), (-90, -70))
        if locate(f)[0] != "ready":
            raise RuntimeError("delivery page not confirmed")
        logger.info("[CityDelivery] 已确认进入同城派送")

    def confirm_receipt(self):
        # 全部结算后，地图会先短暂出现。不能把这几帧当成已经确认。
        f = self.wait("settlement confirmation", lambda a: a.receipt_button(), True, 20)
        self.act(f, f.receipt_button())
        logger.info("[CityDelivery] 已点击订单完成页的确认")
        dismissed = set()

        def returned(a):
            if a.order_complete():
                return None
            if a.manage_title():
                return "management"
            if a.board():
                return "board"
            return self.dialog(a, dismissed, "settle")

        f = self.wait("after confirmation", returned, True, 20)
        if f.manage_title():
            self.act(f, key=27)
            self.wait("return to orders", lambda a: a.board(), True)

    def settle(self):
        f = self.wait("management", lambda a: a.manage_title() or a.board() or a.order_complete(), True)
        if f.order_complete():
            self.confirm_receipt()
            return
        if not f.manage_title():
            if f.img[633:652, 55:101].mean() < 176:
                # 无已派遣订单时管理按钮变灰。
                f = self.wait(
                    "disabled", lambda a: a.board() and (1 if a.img[633:652, 55:101].mean() < 176 else 2), True
                )
                if f.img[633:652, 55:101].mean() < 176:
                    return
            self.act(f, f.manage_button())
            f = self.wait("management panel", lambda a: a.manage_title(), True)

        if PENDING_FILE.exists():
            self.wait("reconcile previous dispatch", self.reconcile)

        def settle_all(a):
            return a.find("全部结算|一键结算", a.c + 262, 570, a.c + 500, 650)

        def pending(a):
            return (
                (settle_all(a) and a.img[609:628, a.c + 320 : a.c + 351].mean() >= 180)
                or np.count_nonzero(cv2.inRange(a.img[584:621, a.c + 463 : a.c + 503], (0, 0, 150), (115, 115, 255)))
                > 42
                or a.find("^结算$", a.c + 250, 183, a.c + 485, 548)
            )

        if pending(f):
            f = self.wait("settle all", lambda a: a.manage_title() and settle_all(a))
            self.act(f, settle_all(f))
            PrintT(self.ctx, "delivery.settle")
            self.confirm_receipt()
            return
        if f.manage_title():
            self.act(f, key=27)
            self.wait("return to orders", lambda a: a.board())

    def dialog(self, f, dismissed, kind):
        """只处理当前步骤相关的确认或奖励弹窗，不确认购买。"""
        c = f.c
        area = (c - 430, 85, c + 430, 687)
        text = f.text(*area)
        if re.search("购买|支付|付费|充值|额外消耗|花费|钻石|补充活力", text):
            raise Done("unavailable")
        hint = f.find("点击.*(空白|继续|关闭)|轻触.*继续", *area)
        confirm = f.find(r"^(确定|确认|确认刷新|确认派遣|确认结算|领取)$", c - 350, 330, c + 350, 670)
        topic = {"settle": "结算|派遣收益|获得物品|获得奖励", "refresh": "刷新", "send": "派遣"}[kind]
        if hint and "hint" not in dismissed:
            dismissed.add("hint")
            self.act(f, hint)
        elif confirm and re.search(topic, text) and "ok" not in dismissed:
            dismissed.add("ok")
            self.act(f, confirm)
        elif kind == "settle" and re.search("获得物品|获得奖励|结算完成", text) and "reward" not in dismissed:
            dismissed.add("reward")
            self.act(f, (c, 665))
        return False

    def scroll(self, f, target, skipped):
        x, y, height = thumb(f.img)
        before = orders(f.img)
        start = y + height // 2
        self.act(f, drag=(x, start, x, target + height // 2))

        def moved(a):
            rows = orders(a.img)
            if not rows or thumb_obscured(a.img):
                return None
            bar = thumb(a.img)
            # 新订单已经稳定显示且有五星时，不必等滑块精确落在预定像素。
            reached = bar and abs(bar[1] - target) <= 7
            found = (
                not reached
                and rows != before
                and any(n == 5 for n, _ in a.candidates(skipped.copy(), tracking=self.tracking, log=False))
            )
            if not (found or reached) or not a.board():
                return None
            return tuple(rows), None if found else bar[1]

        result = self.wait("scroll orders", moved, True)
        logger.debug("[CityDelivery] 滚动后滑块=%s 订单=%s", thumb(result.img), orders(result.img))
        return result

    def scan_orders(self, f, skipped, ranked):
        # 以滑块长度推算当前视口覆盖范围，相邻页保留重叠，避免漏掉半行。
        bar = thumb(f.img)
        if bar and bar[1] > 125 and not any(n == 5 for n, _ in f.candidates(skipped, tracking=self.tracking)):
            f = self.scroll(f, 120, skipped)
        seen = {}
        while True:
            self.guard()
            bar = thumb(f.img)
            for n, y in f.candidates(skipped, tracking=self.tracking):
                if n == 5:
                    # 提前命中五星时，列表还没扫完，不能缓存不完整的低星排序。
                    return f, (n, y)
                seen.setdefault(f.order_key(n, y), bar)
            if not bar or bar[1] + bar[2] >= 523:
                ranked.update(seen)
                return f, None
            _, top, height = bar
            f = self.scroll(f, min(530 - height, top + int(height * 0.74)), skipped)

    def find_order(self, f, skipped, ranked=None):
        # 同一份列表只做一次完整扫描。点开特殊单后按原排名定位下一单，再从新画面复核。
        if ranked is None:
            ranked = {}
        if not ranked:
            f, immediate = self.scan_orders(f, skipped, ranked)
            if immediate:
                return f, immediate
        for key in sorted(ranked, key=lambda item: item[0], reverse=True):
            if key in skipped:
                continue
            self.guard()
            where = ranked[key]
            bar = thumb(f.img)
            if where and bar and abs(bar[1] - where[1]) > 6:
                f = self.scroll(f, where[1], skipped)
            for n, y in f.candidates(skipped, tracking=self.tracking):
                if f.order_key(n, y) == key:
                    return f, (n, y)
            # 滚动回来时派遣倒计时可能刚出现。已确认失效就改选下一单，不能再点旧坐标。
            if key in skipped:
                continue
            raise RuntimeError("orders changed while scanning")
        return f, None

    def select_order(self, f, n, y):
        def selected(a):
            if not a.row_selected(y) or a.detail_stars() != n or not a.board() or not a.detail_matches(y):
                return None
            reason = a.unavailable_reason() or a.row_status(y, a.read(202, 105, 300, 537))
            if reason:
                return reason
            if not a.active_tab():
                return "personal" if a.driver_tab() else None
            return "dispatch" if a.button() or a.has_plus() else None

        if not f.row_selected(y) or f.detail_stars() != n:
            self.act(f, (178, max(121, y - 14)))
            f = self.wait("order selection", selected, True, attempting=True)
        elif not selected(f):
            # 已有选框时只等详情追上，不重复点同一行。
            f = self.wait("order details", selected, True, attempting=True)
        state = selected(f)
        if state == "personal":
            # 特殊订单也尝试切换一次。「追踪」是亲自派送页的按钮，不能用它判断是否可派。
            self.act(f, f.driver_tab())
            started = time.monotonic()

            def switched(a):
                state = selected(a)
                if state == "personal":
                    # 只有同一订单仍稳定停在亲自派送页才跳过，未知页面不能继续点击。
                    return "unchanged" if time.monotonic() - started >= 3 else None
                return state

            f = self.wait("restore driver tab", switched, True, attempting=True)
            state = switched(f)
            if state == "unchanged":
                self.tab_unconfirmed = True
                return f, "切换后仍在亲自派送页"
        return f, None if state == "dispatch" else state

    def after_rejection(self):
        def cleared(a):
            if a.picker():
                return "picker"
            return "board" if a.board() else None

        f = self.wait("first delivery notice", cleared, True)
        if f.picker():
            self.act(f, key=27)
            f = self.wait("leave rejected order", lambda a: a.board() and not a.picker(), True)
        return f

    def dispatch_best(self, f):
        skipped = set()
        ranked = {}
        while True:
            self.guard()
            f, candidate = self.find_order(f, skipped, ranked)
            if candidate is None:
                return f, False
            n, y = candidate
            key = f.order_key(n, y)
            identity = f.identity(y)
            logger.info("[CityDelivery] %d-star order y=%d", n, y)
            try:
                f, reason = self.select_order(f, n, y)
                if not reason:
                    if self.send(f, n, y):
                        # 有时订单保留在原处，其他订单的行号也不变。
                        self.tracking[key] = identity
                    else:
                        self.order_sent(key[1])
                    self.progress()
                    return f, True
            except FirstDeliveryRequired:
                reason = FIRST_DELIVERY
                f = self.after_rejection()
            logger.info("[CityDelivery] 选单后跳过 %d 星订单 y=%d，%s", n, y, reason)
            self.tracking[key] = identity
            skipped.add(key)

    def order_sent(self, slot):
        # 派成功后该行离开待派列表，后面的行依次前移。复用前还要核对星级和图标。
        self.tracking = {
            (n, row - 1 if row > slot else row): identity for (n, row), identity in self.tracking.items() if row != slot
        }

    def refresh(self, f):
        if not thumb(f.img) and any(y < MIN_TITLE_Y for _, y in orders(f.img)):
            raise RuntimeError("cannot verify a clipped order without a scrollbar")
        if self.tab_unconfirmed:
            logger.warning("[CityDelivery] 有订单未能确认司机页，保留免费刷新次数")
            raise Done("unavailable")
        before = orders(f.img)
        text = f.text(0, 540, 318, 681)
        if "刷新" in text and f.img[565:578, 53:97].mean() < 175:
            raise Done("empty")
        match = re.search(r"刷新[:：]?(\d+)[/／](\d+)", text)
        if not match:
            raise RuntimeError("unreadable refresh count")
        left, total = map(int, match.groups())
        if left == 0:
            raise Done("empty")
        if left > total or left >= self.last_refresh:
            raise RuntimeError("refresh counter did not decrease")
        self.last_refresh = left
        self.act(f, f.find("刷新", 0, 540, 318, 681))
        PrintT(self.ctx, "delivery.refresh")
        dismissed = set()

        def refreshed(a):
            if not a.board():
                return self.dialog(a, dismissed, "refresh")
            count = re.search(r"刷新[:：]?(\d+)[/／]", a.text(0, 540, 318, 681))
            rows = orders(a.img)
            consumed = count and int(count[1]) < left
            if rows and (rows != before or consumed):
                return tuple(rows)
            if consumed and a.is_empty():
                return "empty"
            return False

        self.wait("refresh result", refreshed, True)
        self.tracking.clear()
        self.progress()

    def reconcile(self, frame):
        # 管理页每行左侧头像下方是司机，中部上方是订单名。必须在同一行匹配两者。
        if not frame.manage_title():
            return False
        record = json.loads(PENDING_FILE.read_text(encoding="utf-8"))
        c = frame.c
        lines = frame.read(c - 486, 190, c - 72, 572)
        for text, (x, y) in lines:
            if text != record["driver"] or x >= c - 355:
                continue
            if any(title == record["title"] and tx > c - 250 and 32 <= y - ty <= 72 for title, (tx, ty) in lines):
                PENDING_FILE.unlink()
                logger.info("[CityDelivery] 已在管理页核实上一次派遣")
                return True
        return False

    def submit(self, frame, title, driver, submitted):
        # 独占创建，防止另一任务在结果不明确时再次按下派遣。超时、停止或断开都保留记录。
        self.guard()
        PENDING_FILE.parent.mkdir(parents=True, exist_ok=True)
        try:
            with PENDING_FILE.open("x", encoding="utf-8") as stream:
                json.dump({"title": title, "driver": driver}, stream, ensure_ascii=False)
        except FileExistsError as exc:
            raise RuntimeError("previous dispatch not confirmed") from exc
        try:
            self.act(frame, frame.button())
            result = self.wait("dispatch result", submitted, True, 15, attempting=True)
        except (FirstDeliveryRequired, Done):
            # 满员、首次配送限制等是明确拒绝。
            PENDING_FILE.unlink()
            raise
        PENDING_FILE.unlink()
        return result

    def send(self, f, n, y_order):
        """提交后等待列表更新。返回原位置是否仍显示正在派遣的订单。"""
        if not f.active_tab() or f.unavailable_reason() or f.detail_stars() != n or not f.detail_matches(y_order):
            raise RuntimeError("order is not ready for dispatch")
        key = f.order_key(n, y_order)
        icon = f.order_icon(y_order)
        title = f.row_title(y_order)
        if not f.has_plus():
            # 从已选司机的订单恢复时，头像会覆盖加号。必须仍能确认司机页和头像外环。
            ring = cv2.cvtColor(f.img[78:149, -107:-35], cv2.COLOR_BGR2GRAY)
            if not f.button() or np.count_nonzero(ring > 158) < 220:
                raise RuntimeError("missing driver slot")
        self.act(f, (f.w - 71, 113))
        f = self.wait(
            "driver list",
            lambda a: a.picker()
            and a.active_tab()
            and (available_driver(a.img) or a.find("暂无可用司机|没有可用司机", 15, 130, 400, 586)),
            True,
            attempting=True,
        )
        if not f.find("预估评级", 15, 610, 315, 673):
            self.act(f, (155, 636))
            f = self.wait("rating sort", lambda a: a.find("预估评级", 13, 303, 353, 608), attempting=True)
            self.act(f, f.find("预估评级", 13, 303, 353, 608))
            f = self.wait(
                "rating sorted", lambda a: a.picker() and a.find("预估评级", 15, 610, 315, 673), True, attempting=True
            )
        point = available_driver(f.img)
        if not point:
            raise Done("unavailable")
        x, y = point
        # 预览可能默认高亮第一名。仍要显式点选，且只从点击后的新截图确认。
        self.stage = "select driver"
        self.act(f, point)
        last_issue = None

        def pending(reason):
            nonlocal last_issue
            if reason != last_issue:
                logger.debug("[CityDelivery] 等待确认司机 %s，%s", point, reason)
                last_issue = reason

        def chosen(a):
            if not (
                a.active_tab()
                and a.picker()
                and a.detail_stars() == n
                and available_driver(a.img) == point
                and np.count_nonzero(pink(a.img[y - 55 : y + 55, x - 56 : x + 56])) > 400
            ):
                return pending("订单、司机列表或选框尚未就绪")
            if a.has_plus():
                return pending("司机栏仍是加号")
            if not a.find("本单预估", 413, 67, 764, 118) or not a.button() or a.img[620:638, -335:-288].mean() < 176:
                return pending("预估栏或派遣按钮尚未就绪")
            name = a.text(x - 51, y + 47, x + 59, y + 93)
            if not a.driver_name_matches(name):
                return pending("列表和预估栏姓名未匹配")
            return name

        f = self.wait("driver selected", chosen, True, attempting=True)
        driver = chosen(f)
        if not driver:
            raise RuntimeError("driver confirmation changed")
        logger.info("[CityDelivery] 已选择司机 %s", driver)
        dismissed = set()

        def submitted(a):
            # 满员横幅在 capture 中先于背景判定。原面板未关闭时绝不重发。
            if a.board() and not a.picker():
                rows = orders(a.img)
                if not rows:
                    return "empty" if a.is_empty() else None
                # 面板刚关闭时仍可能显示提交前的列表。等到列表变化或本单出现派遣状态。
                row = next((cy for stars, cy in rows if a.order_key(stars, cy) == key), None)
                if row is None or not a.matches_icon(row, icon):
                    return tuple(rows)
                current = a.row_title(row)
                if title and current and current != title:
                    return tuple(rows)
                if a.row_status(row, a.read(202, 105, 300, 537)):
                    return "busy"
                if a.row_selected(row) and a.detail_matches(row) and a.unavailable_reason():
                    return "busy"
                return None
            if not a.picker():
                self.dialog(a, dismissed, "send")
            return False

        result = self.submit(f, title, driver, submitted)
        PrintT(self.ctx, "delivery.sent", n)
        return submitted(result) == "busy"

    def dispatch(self):
        if PENDING_FILE.exists():
            raise RuntimeError("上次派遣结果不明确，请先核对派遣管理和 config/city-delivery-pending.json")
        self.last_refresh = float("inf")

        def ready(a):
            if a.order_complete():
                return "receipt"
            if not a.board() or thumb_obscured(a.img):
                return None
            rows = orders(a.img)
            if rows:
                return tuple(rows), a.active_tab(), thumb(a.img)
            if a.is_empty():
                return "empty"
            return None

        while True:
            f = self.wait("orders", ready, True)
            if f.order_complete():
                self.confirm_receipt()
                continue
            if not orders(f.img):
                self.refresh(f)
                continue
            f, sent = self.dispatch_best(f)
            if not sent:
                logger.info("[CityDelivery] 本轮无可派订单，检查免费刷新次数")
                self.refresh(f)


@AgentServer.custom_action("city_delivery")
class CityDeliveryAction(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        task = Delivery(context)
        try:
            stages = {
                "CityDelivery": task.open,
                "CityDeliverySettle": task.settle,
                "CityDeliveryDispatch": task.dispatch,
            }
            stages[argv.node_name]()
            return self.RunResult(success=True)
        except Done as done:
            logger.info("[CityDelivery] %s", done)
            if argv.node_name != "CityDeliveryDispatch" and not context.override_next(argv.node_name, []):
                return self.RunResult(success=False)
            PrintT(context, "delivery." + str(done))
            return self.RunResult(success=True)
        except Interrupted:
            return self.RunResult(success=False)
        except Exception:  # noqa: BLE001 - 防止异常穿过 MaaFramework 的原生回调边界。
            logger.exception("[CityDelivery] stopped at %s", task.stage)
            PrintT(context, "delivery.stopped")
            return self.RunResult(success=False)
