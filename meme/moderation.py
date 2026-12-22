"""群聊娱乐禁言辅助（独立实现，避免跨插件强耦合）。"""

from __future__ import annotations

from astrbot.api import logger


def _parse_int_id(value: object) -> int | None:
    text = str(value or "").strip()
    if not text.isdigit():
        return None
    return int(text)


async def check_ban_permission(
    client,
    group_id: int | str,
    target_user_id: int | str,
    self_id: int | str,
) -> tuple[bool, str]:
    """检查 Bot 是否有权限禁言指定群成员。返回 (can_ban, reason)。"""
    gid = _parse_int_id(group_id)
    tid = _parse_int_id(target_user_id)
    sid = _parse_int_id(self_id)
    if gid is None:
        return False, "非群聊环境，跳过禁言"
    if tid is None or sid is None:
        return False, "群成员或机器人 ID 无效"
    if tid == sid:
        return False, "不能禁言机器人自己"
    if client is None or not hasattr(client, "get_group_member_info"):
        return False, "当前适配器不支持群成员权限查询"

    try:
        bot_info = await client.get_group_member_info(group_id=gid, user_id=sid) or {}
        bot_role = str(bot_info.get("role", "member"))
    except Exception as exc:
        return False, f"获取 bot 群信息失败: {exc}"

    if bot_role not in ("admin", "owner"):
        return False, "Bot 不是群管理员，无法禁言"

    try:
        target_info = await client.get_group_member_info(group_id=gid, user_id=tid) or {}
        target_role = str(target_info.get("role", "member"))
    except Exception as exc:
        return False, f"获取目标用户群信息失败: {exc}"

    if target_role == "owner":
        return False, "目标用户是群主，无法禁言"
    if target_role == "admin" and bot_role != "owner":
        return False, "Bot 权限不足，无法禁言管理员"

    return True, ""


async def try_group_ban(event, duration_seconds: int) -> tuple[bool, str]:
    """在群聊中尝试娱乐禁言发送者；无权限、私聊或关闭时安静降级。"""
    try:
        duration = int(duration_seconds)
    except (TypeError, ValueError):
        duration = 0
    if duration <= 0:
        return False, "disabled"
    duration = max(1, min(duration, 2592000))

    get_gid = getattr(event, "get_group_id", None)
    get_uid = getattr(event, "get_sender_id", None)
    get_sid = getattr(event, "get_self_id", None)
    bot = getattr(event, "bot", None)
    if not (callable(get_gid) and callable(get_uid) and callable(get_sid)):
        return False, "event_unsupported"
    if bot is None or not hasattr(bot, "set_group_ban"):
        return False, "adapter_unsupported"

    group_id = get_gid()
    target_id = get_uid()
    self_id = get_sid()
    gid = _parse_int_id(group_id)
    tid = _parse_int_id(target_id)
    if gid is None:
        return False, "not_group"
    if tid is None:
        return False, "invalid_target"

    can_ban, reason = await check_ban_permission(bot, gid, tid, self_id)
    if not can_ban:
        logger.info(f"[pic_toolbox] 跳过禁言: {reason}")
        return False, reason

    try:
        await bot.set_group_ban(group_id=gid, user_id=tid, duration=duration)
        return True, ""
    except Exception as exc:
        logger.warning(f"[pic_toolbox] 禁言失败: {exc}")
        return False, str(exc)
