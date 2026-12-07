"""每用户每日使用次数限制：全功能集中合并计数，支持按群聊与单独用户覆盖，按北京时间零点重置。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

_BEIJING_TZ = timezone(timedelta(hours=8))
_ID_LIMIT_LINE_RE = re.compile(r"^([^\s:：=]+)\s*(?:[:：=]|\s+)\s*(\d+)$")


def parse_daily_limit(value, default: int = 10) -> int:
    """解析每日上限配置；拒绝 bool，负值归零（0 表示不限制）。"""
    if isinstance(value, bool) or value is None or str(value).strip() == "":
        return max(0, int(default))
    try:
        parsed = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return max(0, int(default))
    return max(0, parsed)


def parse_whitelist(value) -> set[str]:
    """解析不限次数白名单用户 ID 集合。"""
    if not value:
        return set()
    if isinstance(value, (list, tuple, set)):
        raw_items = value
    else:
        raw_items = re.split(r"[\r\n,，;；\s]+", str(value))
    return {str(item).strip() for item in raw_items if str(item).strip()}


def parse_id_limits(value) -> dict[str, int]:
    """解析 ID:次数 映射配置（支持多行/逗号/分号文本、列表或字典）。"""
    limits: dict[str, int] = {}
    if not value:
        return limits
    if isinstance(value, dict):
        for raw_key, raw_limit in value.items():
            target_id = str(raw_key or "").strip()
            if not target_id or any(ch.isspace() for ch in target_id) or isinstance(raw_limit, bool):
                continue
            limit_text = str(raw_limit).strip()
            if re.fullmatch(r"\d+", limit_text):
                limits[target_id] = int(limit_text)
        return limits

    if isinstance(value, (list, tuple)):
        entries = [str(item or "") for item in value]
    else:
        entries = re.split(r"[\r\n,，;；]+", str(value))

    for raw_entry in entries:
        entry = str(raw_entry or "").strip()
        if not entry or entry.startswith("#"):
            continue
        match = _ID_LIMIT_LINE_RE.match(entry)
        if not match:
            continue
        target_id, raw_limit = match.group(1).strip(), match.group(2)
        if target_id:
            limits[target_id] = int(raw_limit)
    return limits


class DailyQuotaManager:
    """线程安全的每日用量管理器（预留 -> 成功后扣减 -> 失败自动释放）。"""

    def __init__(
        self,
        storage_path: str | Path,
        daily_limit: int = 10,
        whitelist: set[str] | list[str] | tuple[str, ...] | str | None = None,
        user_limits: dict[str, int] | list[str] | str | None = None,
        group_limits: dict[str, int] | list[str] | str | None = None,
        clock=None,
    ):
        self.storage_path = Path(storage_path)
        self.daily_limit = parse_daily_limit(daily_limit, 10)
        self.whitelist = parse_whitelist(whitelist)
        self.user_limits = parse_id_limits(user_limits)
        self.group_limits = parse_id_limits(group_limits)
        self.clock = clock or time.time
        self._lock = threading.RLock()
        self._reserved: dict[str, int] = {}
        self._date = self._today_key()
        self._users: dict[str, int] = {}
        self._load_locked()

    def _today_key(self) -> str:
        return datetime.fromtimestamp(self.clock(), _BEIJING_TZ).date().isoformat()

    def _ensure_today_locked(self) -> None:
        today = self._today_key()
        if self._date != today:
            self._date = today
            self._users = {}
            self._reserved = {}

    def _load_locked(self) -> None:
        self._ensure_today_locked()
        if not self.storage_path.exists():
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict) or raw.get("date") != self._date:
            return
        users = raw.get("users")
        if not isinstance(users, dict):
            return
        normalized: dict[str, int] = {}
        for raw_uid, raw_count in users.items():
            uid = str(raw_uid or "").strip()
            if not uid or isinstance(raw_count, bool):
                continue
            try:
                count = int(raw_count)
            except (TypeError, ValueError):
                continue
            if count > 0:
                normalized[uid] = count
        self._users = normalized

    def _persist_locked(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        # 避免以 pt_ 开头，防止被临时文件清理误删
        tmp_path = self.storage_path.parent / f"{self.storage_path.name}.{uuid.uuid4().hex[:8]}.tmp"
        payload = {"date": self._date, "users": dict(self._users)}
        try:
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.storage_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    @staticmethod
    def _normalize_user_id(user_id: str) -> str:
        uid = str(user_id or "").strip()
        return uid or "unknown"

    def _release_reserved_locked(self, uid: str) -> None:
        current = self._reserved.get(uid, 0)
        if current <= 1:
            self._reserved.pop(uid, None)
        else:
            self._reserved[uid] = current - 1

    def resolve_limit(self, user_id: str, group_id: str = "") -> tuple[bool, int, str]:
        """按优先级解析当前生效的每日次数上限，返回 (limit_enabled, limit, source)。"""
        uid = self._normalize_user_id(user_id)
        gid = str(group_id or "").strip()
        if uid in self.whitelist:
            return False, 0, ""
        if uid in self.user_limits:
            return True, self.user_limits[uid], "user"
        if gid and gid in self.group_limits:
            return True, self.group_limits[gid], "group"
        if self.daily_limit > 0:
            return True, self.daily_limit, "global"
        return False, 0, ""

    def reserve_with_source(self, user_id: str, group_id: str = "") -> tuple[bool, int, int, bool, str]:
        """预留 1 次使用名额并返回限额来源，返回 (allowed, used, limit, reserved_flag, source)。"""
        uid = self._normalize_user_id(user_id)
        with self._lock:
            self._ensure_today_locked()
            used = self._users.get(uid, 0)
            enabled, limit, source = self.resolve_limit(uid, group_id)
            if not enabled:
                return True, used, 0, False, ""
            reserved = self._reserved.get(uid, 0)
            if used + reserved + 1 > limit:
                return False, used, limit, False, source
            self._reserved[uid] = reserved + 1
            return True, used, limit, True, source

    def reserve(self, user_id: str, group_id: str = "") -> tuple[bool, int, int, bool]:
        """预留 1 次使用名额，返回 (allowed, used, limit, reserved_flag)。"""
        allowed, used, limit, reserved_flag, _ = self.reserve_with_source(user_id, group_id)
        return allowed, used, limit, reserved_flag

    def commit(self, user_id: str, reserved: bool = True) -> int:
        """处理成功后扣减预留并记入当日总次数，返回最新已用次数。"""
        uid = self._normalize_user_id(user_id)
        with self._lock:
            self._ensure_today_locked()
            if reserved:
                self._release_reserved_locked(uid)
            new_count = self._users.get(uid, 0) + 1
            self._users[uid] = new_count
            self._persist_locked()
            return new_count

    def release(self, user_id: str, reserved: bool = True) -> None:
        """处理失败或取消时释放预留名额，不计入当日用量。"""
        if not reserved:
            return
        uid = self._normalize_user_id(user_id)
        with self._lock:
            self._ensure_today_locked()
            self._release_reserved_locked(uid)

    def usage_of(self, user_id: str, group_id: str = "") -> tuple[int, int]:
        """查询用户今日已用次数与当前上下文生效上限，返回 (used, limit)。"""
        uid = self._normalize_user_id(user_id)
        with self._lock:
            self._ensure_today_locked()
            enabled, limit, _ = self.resolve_limit(uid, group_id)
            return self._users.get(uid, 0), (limit if enabled else 0)
