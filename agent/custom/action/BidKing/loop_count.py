import sys

from maa.agent.agent_server import AgentServer
from maa.custom_action import CustomAction
from maa.context import Context

from utils.logger import logger

from ..Common.utils import load_params


_DEFAULT_LIMIT = 9999
_exit_count = 0
_exit_clicked = False


def _positive_int(value, default=_DEFAULT_LIMIT):
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _resolve_nodes(node_name, params):
    """Infer the task's Start / LoopDone node names from the gate node name."""
    for prefix in ("BidKingGiveUp", "BidKingHammer"):
        if node_name.startswith(prefix):
            return f"{prefix}Start", f"{prefix}LoopDone"
    start_node = str(params.get("start_node") or "").strip()
    done_node = str(params.get("done_node") or "").strip()
    return start_node, done_node


@AgentServer.custom_action("bidking_loop_reset")
class BidKingLoopReset(CustomAction):
    """Reset the successful-exit counter at task start."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        global _exit_count, _exit_clicked
        _exit_count = 0
        _exit_clicked = False
        logger.info("BidKing loop reset: successful_exits=0")
        return CustomAction.RunResult(success=True)


@AgentServer.custom_action("bidking_exit_mark")
class BidKingExitMark(CustomAction):
    """Mark that an exit button (OCR/fallback) was clicked.

    Only after this mark does the lobby gate count a successful exit.
    """

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        global _exit_clicked
        _exit_clicked = True
        node_name = str(getattr(argv, "node_name", "") or "")
        logger.info("BidKing exit mark: exit clicked node=%s", node_name)
        return CustomAction.RunResult(success=True)


@AgentServer.custom_action("bidking_exit_gate")
class BidKingExitGate(CustomAction):
    """Count a successful exit when the lobby (开始匹配) is back after an exit click.

    Runs from Wait/GiveUpWait/SkipWait loops when lobby OCR matches. A lobby
    return without a prior exit click (e.g. matchmaking failed/cancelled) is
    retried without consuming the exit count.
    """

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        global _exit_count, _exit_clicked
        if sys.platform != "android":
            return CustomAction.RunResult(success=True)

        params = load_params(getattr(argv, "custom_action_param", None))
        limit = _positive_int(params.get("count", _DEFAULT_LIMIT))
        node_name = str(getattr(argv, "node_name", "") or "")
        start_node, done_node = _resolve_nodes(node_name, params)

        if not _exit_clicked:
            logger.info(
                "BidKing exit gate: lobby without exit click (matchmaking failed/cancelled), retry without counting successful_exits=%d/%d next=%s node=%s",
                _exit_count,
                limit,
                start_node,
                node_name,
            )
            next_node = start_node
        else:
            _exit_clicked = False
            _exit_count += 1
            reached = _exit_count >= limit
            next_node = done_node if reached else start_node
            logger.info(
                "BidKing exit gate: successful_exits=%d/%d reached=%s next=%s node=%s",
                _exit_count,
                limit,
                reached,
                next_node,
                node_name,
            )

        if not node_name or not next_node:
            logger.error(
                "BidKing exit gate: cannot resolve next node (node=%s start=%s done=%s)",
                node_name,
                start_node,
                done_node,
            )
            return CustomAction.RunResult(success=False)

        try:
            context.override_next(node_name, [next_node])
        except Exception as exc:  # noqa: BLE001 - fail loudly
            logger.error("BidKing exit gate: override_next failed: %s", exc)
            return CustomAction.RunResult(success=False)
        return CustomAction.RunResult(success=True)
