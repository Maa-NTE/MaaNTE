import json
import sys
from pathlib import Path

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from utils.logger import logger

_OVERRIDES_PATH = Path(__file__).resolve().with_name("platform_overrides.json")
_OVERRIDES: dict[str, dict] | None = None


def _load_overrides() -> dict[str, dict]:
    global _OVERRIDES
    if _OVERRIDES is None:
        raw = json.loads(_OVERRIDES_PATH.read_text(encoding="utf-8"))
        _OVERRIDES = {
            str(key): value
            for key, value in raw.items()
            if isinstance(value, dict)
        }
    return _OVERRIDES


def _parse_profile(custom_action_param) -> str | None:
    if isinstance(custom_action_param, dict):
        profile = custom_action_param.get("profile")
        if isinstance(profile, str):
            return profile.strip() or None
        return None
    if isinstance(custom_action_param, str):
        value = custom_action_param.strip()
        if not value:
            return None
        try:
            params = json.loads(value)
        except json.JSONDecodeError:
            return value
        if isinstance(params, str):
            return params.strip() or None
        if isinstance(params, dict):
            profile = params.get("profile")
            if isinstance(profile, str):
                return profile.strip() or None
    return None


@AgentServer.custom_action("apply_platform_pipeline_overrides")
class ApplyPlatformPipelineOverrides(CustomAction):
    """任务入口：在 Android 上自动注入对应任务的 pipeline 覆盖。

    桌面端直接放行，不修改任何节点；覆盖数据保存在同目录的
    platform_overrides.json 中，避免把 Android 专用 ROI/固定点击写进共享
    任务选项或桌面 pipeline。
    """

    def run(
        self, context: Context, argv: CustomAction.RunArg
    ) -> CustomAction.RunResult:
        profile = _parse_profile(
            getattr(argv, "custom_action_param", None)
        )
        if not profile:
            logger.warning(
                "apply_platform_pipeline_overrides missing profile: %r",
                getattr(argv, "custom_action_param", None),
            )
            return CustomAction.RunResult(success=False)

        if sys.platform != "android":
            return CustomAction.RunResult(success=True)

        overrides = _load_overrides().get(profile)
        if not overrides:
            logger.error(
                "apply_platform_pipeline_overrides profile not found: %s",
                profile,
            )
            return CustomAction.RunResult(success=False)

        try:
            applied = context.override_pipeline(overrides)
        except Exception as exc:  # noqa: BLE001 - report and fail loudly
            logger.exception(
                "apply_platform_pipeline_overrides failed: profile=%s error=%s",
                profile,
                exc,
            )
            return CustomAction.RunResult(success=False)
        if not applied:
            logger.error(
                "apply_platform_pipeline_overrides rejected: profile=%s",
                profile,
            )
            return CustomAction.RunResult(success=False)

        logger.info(
            "apply_platform_pipeline_overrides applied: profile=%s nodes=%d",
            profile,
            len(overrides),
        )
        return CustomAction.RunResult(success=True)
