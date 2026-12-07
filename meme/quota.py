"""每用户每日使用次数限制：全功能集中合并计数，按北京时间自然日零点重置。"""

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


class DailyQuotaManager:
    """线程安全的每日用量管理器（预留 -> 成功后扣减 -> 失败自动释放）。"""

    def __init__(
        self,
        storage_path: str | Path,
        daily_limit: int = 10,
        whitelist: set[str] | list[str] | tuple[str, ...] | None = None,
        clock=None,
    ):
        self.storage_path = Path(storage_path)
        self.daily_limit = parse_daily_limit(daily_limit, 10)
        self.whitelist = parse_whitelist(whitelist)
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

    def reserve(self, user_id: str) -> tuple[bool, int, int, bool]:
        """预留 1 次使用名额，返回 (allowed, used, limit, reserved_flag)。"""
        uid = self._normalize_user_id(user_id)
        with self._lock:
            self._ensure_today_locked()
            used = self._users.get(uid, 0)
            if self.daily_limit <= 0 or uid in self.whitelist:
                return True, used, 0, False
            reserved = self._reserved.get(uid, 0)
            if used + reserved + 1 > self.daily_limit:
                return False, used, self.daily_limit, False
            self._reserved[uid] = reserved + 1
            return True, used, self.daily_limit, True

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

    def usage_of(self, user_id: str) -> tuple[int, int]:
        """查询用户今日已用次数与每日上限，返回 (used, daily_limit)。"""
        uid = self._normalize_user_id(user_id)
        with self._lock:
            self._ensure_today_locked()
            return self._users.get(uid, 0), self.daily_limit
