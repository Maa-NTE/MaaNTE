"""大世界「钓鱼」交互提示的 OCR 识别工具。

交互提示是一条短标签「钓鱼」。NPC 招呼对话（例如「哟，你也来钓鱼啊！」）也包含
「钓鱼」两字，MaaFramework OCR expected 的包含匹配会把对话误判成交互提示，导致
寻路提前停在交互范围外、准备流程点错位置。这里统一按整段文本等于标签来判断。
"""

from typing import Any

from maa.pipeline import JOCR, JRecognitionType

from .logger import get_logger

logger = get_logger(__name__)

# 钓鱼交互提示 OCR 搜索区域（前台/后台的提示条位置略有偏移，放宽以覆盖移动后的文字区域）
FISH_PROMPT_ROI = (620, 280, 340, 220)
FISH_PROMPT_TEXTS = ("钓鱼", "釣魚", "Fishing", "釣り")
FISH_PROMPT_LABELS = frozenset({"钓鱼", "釣魚", "fishing", "釣り"})
_FISH_PROMPT_KEYWORDS = ("钓鱼", "釣魚", "fishing", "釣り")
_LABEL_TRANS = str.maketrans("", "", " \t\r\n！!。.，,、~～…")


def is_fish_prompt_label(text: Any) -> bool:
    """OCR 文本是否为交互提示「钓鱼」标签本身（去掉空白和标点后整词相等）。"""
    if not text:
        return False
    normalized = str(text).translate(_LABEL_TRANS).lower()
    return normalized in FISH_PROMPT_LABELS


def detect_fish_prompt(
    context: Any, frame: Any
) -> tuple[tuple[int, int, int, int] | None, bool]:
    """在图像中查找「钓鱼」交互提示。

    返回 (提示框, 是否看到含「钓鱼」的整句文本)。后者表示 NPC 招呼对话正在显示，
    调用方可以据此等待对话结束，而不是把对话当作交互提示。
    """
    try:
        detail = context.run_recognition_direct(
            JRecognitionType.OCR,
            JOCR(
                roi=FISH_PROMPT_ROI,
                expected=list(FISH_PROMPT_TEXTS),
                threshold=0.3,
            ),
            frame,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("fish prompt OCR failed: %s", exc)
        return None, False
    if detail is None:
        return None, False

    items: list[Any] = []
    best = getattr(detail, "best_result", None)
    if best is not None:
        items.append(best)
    items.extend(getattr(detail, "filtered_results", None) or [])
    items.extend(getattr(detail, "all_results", None) or [])

    box: tuple[int, int, int, int] | None = None
    dialogue_seen = False
    for item in items:
        text = getattr(item, "text", None)
        if not text:
            continue
        if is_fish_prompt_label(text):
            if box is None:
                raw_box = getattr(item, "box", None)
                if raw_box is not None and len(raw_box) == 4:
                    box = tuple(int(float(value)) for value in raw_box)
            continue
        lowered = str(text).lower()
        if any(keyword in lowered for keyword in _FISH_PROMPT_KEYWORDS):
            dialogue_seen = True
    return box, dialogue_seen


def find_fish_prompt(context: Any, frame: Any) -> tuple[int, int, int, int] | None:
    """只返回真正的「钓鱼」交互提示框；包含「钓鱼」的 NPC 对话不算命中。"""
    box, _ = detect_fish_prompt(context, frame)
    return box
