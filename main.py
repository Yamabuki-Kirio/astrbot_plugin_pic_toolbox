"""图片处理工具箱：反色、调速、@用户反色（参照 pic_mirror 的指令解析模式）"""

import asyncio
import os
import random
import re
import time
import uuid
from PIL import Image

import astrbot.api.message_components as Comp
from astrbot.api import logger
from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.event.filter import EventMessageType
from astrbot.api.star import Context, Star
from pathlib import Path
from astrbot.core.utils.astrbot_path import get_astrbot_data_path

from .meme import gif_speed, gif_reverse, invert, flip, petpet, mirror, shoot, do, lash, behead, rotate, effects
from .meme.input_source import acquire_image
from .meme.qq_face import make_qq_face_source, qq_face_candidates
from .meme.onebot_media import extract_onebot_media_source
from .meme.quota import DailyQuotaManager, parse_daily_limit, parse_whitelist
from .meme.content_guard import (
    ALLOW_SCOPE,
    ContentGuard,
    DEFAULT_ALLOW_MARGIN,
    DEFAULT_THRESHOLD,
    MIRROR_COMMAND_LABELS,
)
from .meme.moderation import try_group_ban
from .meme.webui import PicToolboxWebUI

QQ_AVATAR_URL = "http://q1.qlogo.cn/g?b=qq&nk={qq}&s=640"
TMP_DIR = Path(get_astrbot_data_path()) / "plugin_data" / "pic_toolbox"
os.makedirs(TMP_DIR, exist_ok=True)

# ── 工具函数 ────────────────────────────────────

def _download_sync(source: str, path: str) -> bool:
    errors = []
    for candidate in qq_face_candidates(source):
        try:
            acquire_image(candidate, path)
            return True
        except Exception as e:
            errors.append(str(e))
    logger.error(f"[pic_toolbox] 读取图片失败: {'; '.join(errors)}")
    return False

def _is_gif(path: str) -> bool:
    try:
        with Image.open(path) as im:
            return getattr(im, "is_animated", False)
    except Exception:
        return path.lower().endswith(".gif")


# ── 插件主体 ─────────────────────────────────────

class PicToolboxPlugin(Star):
    def __init__(self, context: Context, config: dict = None):
        super().__init__(context)
        if config is None:
            config = {}
        self._config = config
        self._enable_at_avatar = config.get("enable_at_avatar", True)
        self._match_mode = config.get("match_mode", False)
        self._gif_speed_allow_frame_drop = config.get("gif_speed_allow_frame_drop", False)
        self._enable_content_guard = bool(config.get("enable_content_guard", True))
        raw_scope = str(config.get("guard_scope", "all") or "all").strip()
        self._guard_scope = raw_scope if raw_scope in {"all", "mirror_only"} else "all"
        self._guard_threshold = float(config.get("guard_threshold", DEFAULT_THRESHOLD) or DEFAULT_THRESHOLD)
        self._guard_allow_margin = float(config.get("guard_allow_margin", DEFAULT_ALLOW_MARGIN) if config.get("guard_allow_margin") is not None else DEFAULT_ALLOW_MARGIN)
        try:
            self._guard_ban_seconds = max(0, min(2592000, int(config.get("guard_ban_seconds", 30))))
        except (TypeError, ValueError):
            self._guard_ban_seconds = 30
        try:
            raw_prob = config.get("guard_ban_probability", 0.5)
            self._guard_ban_probability = 0.5 if isinstance(raw_prob, bool) else max(0.0, min(1.0, float(raw_prob)))
        except (TypeError, ValueError):
            self._guard_ban_probability = 0.5
        self._guard_deduct_quota = bool(config.get("guard_deduct_quota", False))
        self._guard_model_path = str(config.get("guard_model_path", "") or "").strip()
        self._pending_guard_uploads: dict[tuple[str, str], dict] = {}
        self._guard = ContentGuard(
            TMP_DIR,
            model_path=self._guard_model_path,
            default_threshold=self._guard_threshold,
            allow_margin=self._guard_allow_margin,
        )
        self._webui = PicToolboxWebUI(self)
        self._webui.register()
        self._quota = DailyQuotaManager(
            TMP_DIR / "daily_usage.json",
            daily_limit=parse_daily_limit(config.get("daily_user_limit", 10), 10),
            whitelist=parse_whitelist(config.get("limit_whitelist_users", "")),
            user_limits=config.get("user_daily_limits", ""),
            group_limits=config.get("group_daily_limits", ""),
        )
        # 启动时清理旧临时文件（进程崩溃残留）
        self._cleanup_stale_tempfiles()

    def get_guard_settings(self) -> dict:
        return {
            "enable_content_guard": self._enable_content_guard,
            "guard_scope": self._guard_scope,
            "guard_threshold": self._guard.default_threshold,
            "guard_allow_margin": self._guard.allow_margin,
            "guard_ban_seconds": self._guard_ban_seconds,
            "guard_ban_probability": self._guard_ban_probability,
            "guard_deduct_quota": self._guard_deduct_quota,
            "guard_model_path": self._guard_model_path,
        }

    def apply_guard_settings(self, values: dict) -> None:
        if "enable_content_guard" in values:
            self._enable_content_guard = bool(values["enable_content_guard"])
        if "guard_scope" in values:
            scope = str(values["guard_scope"] or "all").strip()
            if scope not in {"all", "mirror_only"}:
                raise ValueError("生效范围仅支持 all 或 mirror_only")
            self._guard_scope = scope
        if "guard_ban_seconds" in values:
            raw_ban = values["guard_ban_seconds"]
            if isinstance(raw_ban, bool):
                raise ValueError("禁言秒数格式错误")
            self._guard_ban_seconds = max(0, min(2592000, int(raw_ban)))
        if "guard_ban_probability" in values:
            raw_prob = values["guard_ban_probability"]
            if isinstance(raw_prob, bool):
                raise ValueError("禁言概率格式错误")
            self._guard_ban_probability = max(0.0, min(1.0, round(float(raw_prob), 4)))
        if "guard_deduct_quota" in values:
            self._guard_deduct_quota = bool(values["guard_deduct_quota"])
        th = values.get("guard_threshold") if "guard_threshold" in values else None
        mg = values.get("guard_allow_margin") if "guard_allow_margin" in values else None
        mp = values.get("guard_model_path") if "guard_model_path" in values else None
        if mp is not None:
            self._guard_model_path = str(mp or "").strip()
        self._guard.update_defaults(default_threshold=th, allow_margin=mg, model_path=mp)
        self._guard_threshold = self._guard.default_threshold
        self._guard_allow_margin = self._guard.allow_margin

        if isinstance(self._config, dict):
            self._config["enable_content_guard"] = self._enable_content_guard
            self._config["guard_scope"] = self._guard_scope
            self._config["guard_threshold"] = self._guard_threshold
            self._config["guard_allow_margin"] = self._guard_allow_margin
            self._config["guard_ban_seconds"] = self._guard_ban_seconds
            self._config["guard_ban_probability"] = self._guard_ban_probability
            self._config["guard_deduct_quota"] = self._guard_deduct_quota
            self._config["guard_model_path"] = self._guard_model_path
            saver = getattr(self._config, "save_config", None)
            if callable(saver):
                saver()

    def _should_guard(self, label: str) -> bool:
        if not self._enable_content_guard:
            return False
        if self._guard_scope == "mirror_only":
            return label in MIRROR_COMMAND_LABELS
        return True

    @staticmethod
    def _is_admin_event(event: AstrMessageEvent) -> bool:
        checker = getattr(event, "is_admin", None)
        if not callable(checker):
            return False
        try:
            return bool(checker())
        except Exception:
            return False

    # ── 参照 pic_mirror 的指令解析 ─────────────
    @filter.event_message_type(EventMessageType.ALL, priority=10000)
    async def handle_all_commands(self, event: AstrMessageEvent):
        """手动解析 @用户 指令 或 指令 @用户，避免 / 前缀和 @ 标记冲突。"""
        msg = event.message_str.strip()

        # 解析指令和 @ 目标（参照 pic_mirror 两阶段解析）
        actual_cmd = msg
        # QQ 引用回复常会自动附带 @原发送者。引用中有媒体时，
        # 必须优先处理被引用的图片/表情，否则会误用原发送者头像。
        quoted_image_url = self._extract_quoted_image_url(event)

        if " @" in msg:
            parts = msg.split("@", 1)
            actual_cmd = parts[0].strip()
        elif msg.startswith("@"):
            parts = msg.split(None, 2)
            if len(parts) >= 2:
                first_token = parts[1].strip()
                if first_token.lstrip("/") in {"禁止", "拉黑图", "删黑图", "调速", "加速"} and len(parts) >= 3:
                    actual_cmd = f"{first_token} {parts[2].strip()}"
                else:
                    actual_cmd = first_token

        # 去掉可能的前导 /
        cmd_text = actual_cmd.lstrip("/").strip()

        # ── /禁止 连续传图会话（需先于空文本 return 检查）────────
        session_key = (self._extract_group_id(event) or "private", self._extract_user_id(event))
        now = time.time()
        for k in [k for k, v in self._pending_guard_uploads.items() if v["expires_at"] <= now]:
            self._pending_guard_uploads.pop(k, None)
        pending = self._pending_guard_uploads.get(session_key)
        if pending is not None and self._is_admin_event(event):
            if cmd_text in {"完成", "结束", "取消", "退出"}:
                self._pending_guard_uploads.pop(session_key, None)
                event.stop_event()
                yield event.plain_result(
                    f"已结束「{pending['rule_name']}」参考图录入（本次新增 {pending['added']} 张，重复跳过 {pending['dup']} 张）。"
                )
                return
            if not actual_cmd.startswith("/"):
                upload_sources = self._extract_all_image_urls(event)
                if not upload_sources and not cmd_text:
                    onebot_source = await self._extract_onebot_quoted_source(event)
                    if onebot_source:
                        upload_sources = [onebot_source]
                if upload_sources:
                    pending["expires_at"] = now + 120.0
                    event.stop_event()
                    async for r in self._ingest_guard_refs(event, pending["rule_id"], pending["rule_name"], upload_sources, session=pending):
                        yield r
                    return

        # 单独发送图片或 QQ 表情时 message_str 可能为空。
        # 没有指令文本就直接忽略，避免后续 split()[0] 越界。
        if not cmd_text:
            return

        image_commands = {
            "万花筒", "像素化", "浮雕", "油画", "故障风", "反色",
            "左右翻转", "上下翻转", "顺时针", "逆时针", "对称",
            "左对称", "右对称", "上对称", "下对称", "摸头", "发射", "调速", "加速", "倒放",
            "禁止", "拉黑图", "放行图", "测黑图",
        }
        if (
            (not quoted_image_url or quoted_image_url.startswith("qqface://"))
            and cmd_text.split(maxsplit=1)[0] in image_commands
        ):
            onebot_source = await self._extract_onebot_quoted_source(event)
            if onebot_source:
                quoted_image_url = onebot_source

        # ── 管理员黑名单图库指令（仅 / 前缀 + 管理员）────────
        if actual_cmd.startswith("/"):
            head, *rest = cmd_text.split(maxsplit=1)
            arg = rest[0].strip() if rest else ""
            if head in {"禁止", "拉黑图", "放行图", "黑图列表", "删黑图", "测黑图"}:
                if not self._is_admin_event(event):
                    return
                event.stop_event()
                async for r in self._handle_guard_admin(event, head, arg, quoted_image_url, session_key=session_key):
                    yield r
                return

        at_qq = None if quoted_image_url else self._extract_at_qq(event)

        # ── 艺术特效 ──────────────────────────
        effect_commands = {
            "万花筒": effects.kaleidoscope,
            "像素化": effects.pixelate,
            "浮雕": effects.emboss,
            "油画": effects.oil_paint,
            "故障风": effects.glitch,
        }
        if cmd_text in effect_commands:
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(
                event, image_url, effect_commands[cmd_text], cmd_text
            ):
                yield r
            return

        # ── 反色 ────────────────────────────
        if cmd_text == "反色":
            image_url = None

            # 头像：@用户
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)

            # 引用/直接图片
            if not image_url:
                image_url = self._extract_image_url(event)

            if not image_url:
                return

            event.stop_event()
            async for r in self._download_and_process(event, image_url, invert.invert_image, "反色"):
                yield r
            return

        # ── 左右翻转 ─────────────────────────
        if cmd_text == "左右翻转":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return

            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, flip.flip_horizontal, "左右翻转"):
                yield r
            return

        # ── 上下翻转 ─────────────────────────
        if cmd_text == "上下翻转":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return

            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, flip.flip_vertical, "上下翻转"):
                yield r
            return

        # ── 顺时针 ─────────────────────────
        if cmd_text == "顺时针":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return

            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, rotate.rotate_clockwise, "顺时针"):
                yield r
            return

        # ── 逆时针 ─────────────────────────
        if cmd_text == "逆时针":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return

            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, rotate.rotate_counterclockwise, "逆时针"):
                yield r
            return

        # ── 左对称 ───────────────────────────
        if cmd_text in {"左对称", "对称"}:
            # 引用媒体时允许直接发「对称」，以便接管同名模板。
            bare_quoted_alias = cmd_text == "对称" and bool(quoted_image_url)
            if (
                not bare_quoted_alias
                and not self._match_mode
                and not actual_cmd.startswith("/")
            ):
                return
            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, mirror.mirror_left, "对称"):
                yield r
            return

        # ── 右对称 ───────────────────────────
        if cmd_text == "右对称":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, mirror.mirror_right, "右对称"):
                yield r
            return

        # ── 上对称 ───────────────────────────
        if cmd_text == "上对称":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, mirror.mirror_top, "上对称"):
                yield r
            return

        # ── 下对称 ───────────────────────────
        if cmd_text == "下对称":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, mirror.mirror_bottom, "下对称"):
                yield r
            return

        # ── 摸头 ────────────────────────────
        if cmd_text == "摸头":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return

            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, petpet.generate_petpet, "摸头"):
                yield r
            return

        # ── 发射 ────────────────────────────
        if cmd_text == "发射":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            image_url = None
            if at_qq and self._enable_at_avatar:
                image_url = QQ_AVATAR_URL.format(qq=at_qq)
            if not image_url:
                image_url = self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(event, image_url, shoot.generate_shoot, "发射"):
                yield r
            return

        # ── 操你（双头像）─────────────────────
        if cmd_text == "操你":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            if not at_qq:
                yield event.plain_result("请 @ 一个目标！")
                return
            event.stop_event()
            async for r in self._dual_avatar(event, at_qq, do.generate_do):
                yield r
            return

        # ── 抽你（双头像）─────────────────────
        if cmd_text == "抽你":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            if not at_qq:
                yield event.plain_result("请 @ 一个目标！")
                return
            event.stop_event()
            async for r in self._dual_avatar(event, at_qq, lash.generate_lash):
                yield r
            return

        # ── 杀（单头像）─────────────────────
        if cmd_text == "杀":
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            if not at_qq or not self._enable_at_avatar:
                return
            event.stop_event()
            image_url = QQ_AVATAR_URL.format(qq=at_qq)
            async for r in self._download_and_process(event, image_url, behead.generate_behead, "杀"):
                yield r
            return

        # ── 调速（需精准匹配模式 或 显式 /）──
        speed_match = re.match(r"^调速\s+([\d.]+)$", actual_cmd)
        if speed_match:
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            image_url = self._extract_image_url(event)
            if not image_url:
                return
            try:
                speed = gif_speed.parse_speed(speed_match.group(1))
            except ValueError as e:
                yield event.plain_result(str(e))
                return
            event.stop_event()
            allow_drop = self._gif_speed_allow_frame_drop
            speed_result = {"warning": None}
            def proc(inp, out):
                _, actual_speed, warning = gif_speed.adjust_gif_speed(
                    inp, out, speed, allow_frame_drop=allow_drop
                )
                speed_result["warning"] = warning
            async for r in self._download_and_process(
                event, image_url, proc, "调速",
                get_prefix=lambda: speed_result["warning"],
            ):
                yield r

        # ── 加速（可不带参数，默认 2 倍）──
        speedup_match = re.match(r"^加速(?:\s+([\d.]+))?$", actual_cmd)
        if speedup_match:
            if not self._match_mode and not actual_cmd.startswith("/"):
                return
            image_url = self._extract_image_url(event)
            if not image_url:
                return
            raw_speed = speedup_match.group(1)
            if raw_speed is None:
                speed = 2.0
            else:
                try:
                    speed = gif_speed.parse_speed(raw_speed)
                except ValueError as e:
                    yield event.plain_result(str(e))
                    return
            event.stop_event()
            allow_drop = self._gif_speed_allow_frame_drop
            def proc_speedup(inp, out):
                gif_speed.adjust_gif_speed(
                    inp, out, speed, allow_frame_drop=allow_drop
                )
            async for r in self._download_and_process(
                event, image_url, proc_speedup, "加速",
            ):
                yield r
            return

        # ── 倒放（动图帧序反转）──
        if cmd_text == "倒放":
            # 引用媒体时允许直接发「倒放」，无需 / 或开启 match_mode
            bare_quoted_reverse = bool(quoted_image_url)
            if (
                not bare_quoted_reverse
                and not self._match_mode
                and not actual_cmd.startswith("/")
            ):
                return
            image_url = quoted_image_url or self._extract_image_url(event)
            if not image_url:
                return
            event.stop_event()
            async for r in self._download_and_process(
                event, image_url, gif_reverse.reverse_gif, "倒放",
            ):
                yield r
            return

    # ── 从组件提取 ────────────────────────────
    @staticmethod
    def _extract_at_qq(event: AstrMessageEvent) -> str | None:
        for comp in event.get_messages():
            if isinstance(comp, Comp.At):
                for attr in ("qq", "target", "user_id", "id"):
                    qq = getattr(comp, attr, None)
                    if qq:
                        return str(qq)
        return None

    @staticmethod
    def _extract_quoted_image_url(event: AstrMessageEvent) -> str | None:
        for comp in event.get_messages():
            if isinstance(comp, Comp.Reply):
                chain = getattr(comp, "chain", None) or []
                for rc in chain:
                    if isinstance(rc, Comp.Image):
                        url = getattr(rc, "url", None) or getattr(rc, "file", None)
                        if url:
                            return url
                    if isinstance(rc, Comp.Face):
                        source = make_qq_face_source(getattr(rc, "id", None))
                        if source:
                            return source
        return None

    @staticmethod
    def _extract_all_image_urls(event: AstrMessageEvent) -> list[str]:
        urls: list[str] = []
        for comp in event.get_messages():
            if isinstance(comp, Comp.Image):
                url = getattr(comp, "url", None) or getattr(comp, "file", None)
                if url:
                    urls.append(url)
            elif isinstance(comp, Comp.Face):
                source = make_qq_face_source(getattr(comp, "id", None))
                if source:
                    urls.append(source)
        if urls:
            return urls
        quoted = PicToolboxPlugin._extract_quoted_image_url(event)
        return [quoted] if quoted else []

    @staticmethod
    def _extract_image_url(event: AstrMessageEvent) -> str | None:
        quoted = PicToolboxPlugin._extract_quoted_image_url(event)
        if quoted:
            return quoted
        for comp in event.get_messages():
            if isinstance(comp, Comp.Image):
                url = getattr(comp, "url", None) or getattr(comp, "file", None)
                if url:
                    return url
            if isinstance(comp, Comp.Face):
                source = make_qq_face_source(getattr(comp, "id", None))
                if source:
                    return source
        return None

    @staticmethod
    async def _extract_onebot_quoted_source(event: AstrMessageEvent) -> str | None:
        """通过 OneBot get_msg 获取适配层未保留的原始表情媒体字段。"""
        reply = next(
            (comp for comp in event.get_messages() if isinstance(comp, Comp.Reply)),
            None,
        )
        message_id = getattr(reply, "id", None) if reply else None
        bot = getattr(event, "bot", None)
        if not message_id or bot is None or not hasattr(bot, "call_action"):
            return None
        try:
            try:
                query_id = int(message_id)
            except (TypeError, ValueError):
                query_id = message_id
            payload = await bot.call_action("get_msg", message_id=query_id)
            source = extract_onebot_media_source(payload)
            if source:
                logger.debug("[pic_toolbox] 已从 OneBot get_msg 提取引用媒体")
            return source
        except Exception as exc:
            logger.warning(f"[pic_toolbox] OneBot get_msg 读取引用媒体失败: {exc}")
            return None

    @staticmethod
    def _extract_user_id(event: AstrMessageEvent) -> str:
        getter = getattr(event, "get_sender_id", None)
        if callable(getter):
            try:
                sender_id = getter()
                if sender_id:
                    return str(sender_id).strip()
            except Exception:
                pass
        message_obj = getattr(event, "message_obj", None)
        for obj in (event, message_obj):
            if obj is None:
                continue
            for attr in ("sender_id", "user_id", "uin"):
                val = getattr(obj, attr, None)
                if val:
                    return str(val).strip()
        return "unknown"

    @staticmethod
    def _extract_group_id(event: AstrMessageEvent) -> str:
        getter = getattr(event, "get_group_id", None)
        if callable(getter):
            try:
                group_id = getter()
                if group_id:
                    return str(group_id).strip()
            except Exception:
                pass
        message_obj = getattr(event, "message_obj", None)
        for obj in (event, message_obj):
            if obj is None:
                continue
            val = getattr(obj, "group_id", None)
            if val:
                return str(val).strip()
        umo = getattr(event, "unified_msg_origin", None)
        if umo:
            parts = str(umo).split(":", 2)
            if len(parts) == 3 and "group" in parts[1].lower() and parts[2].strip():
                return parts[2].strip()
        return ""

    def _reserve_quota(self, event: AstrMessageEvent) -> tuple[str, str, bool]:
        user_id = self._extract_user_id(event)
        group_id = self._extract_group_id(event)
        allowed, used, limit, reserved_quota, source = self._quota.reserve_with_source(user_id, group_id)
        if not allowed:
            suffix = "，本群限额" if source == "group" else ("，单独限额" if source == "user" else "")
            return (
                user_id,
                f"今日图片处理工具箱使用次数已达上限（{used}/{limit} 次{suffix}），请明日零点后再试。",
                False,
            )
        return user_id, "", reserved_quota

    async def _download_and_process(self, event: AstrMessageEvent,
                                     image_url: str, processor, label: str,
                                     get_prefix=None):
        user_id, quota_error, reserved_quota = self._reserve_quota(event)
        if quota_error:
            yield event.plain_result(quota_error)
            return

        committed = False
        input_path = None
        output_path = None
        try:
            uid = uuid.uuid4().hex[:8]  # 每次请求唯一标识，避免并发冲突
            input_path = os.path.join(TMP_DIR, f"pt_in_{os.getpid()}_{uid}.tmp")
            loop = asyncio.get_event_loop()
            ok = await loop.run_in_executor(None, _download_sync, image_url, input_path)
            if not ok:
                yield event.plain_result("图片读取失败，请重新发送或稍后重试。")
                return

            if self._should_guard(label):
                try:
                    guard_res = await loop.run_in_executor(
                        None, self._guard.check_image, input_path, label
                    )
                except Exception as exc:
                    logger.warning(f"[pic_toolbox] 图片拦截检查异常（已放行）: {exc}")
                    guard_res = None
                if guard_res is not None and guard_res.blocked:
                    ban_duration = (
                        guard_res.ban_seconds
                        if guard_res.ban_seconds is not None
                        else self._guard_ban_seconds
                    )
                    roll_ban = ban_duration > 0 and random.random() < self._guard_ban_probability
                    banned = False
                    ban_reason = "prob_text"
                    if roll_ban:
                        banned, ban_reason = await try_group_ban(event, ban_duration)
                    self._guard.record_check(
                        label, guard_res, banned=banned, ban_reason=ban_reason
                    )
                    if self._guard_deduct_quota:
                        self._quota.commit(user_id, reserved=reserved_quota)
                        committed = True
                    # 禁言与「禁止xxx」二选一：禁言成功则不再发文字，未抽中或禁言失败则发固定文案
                    if not banned:
                        yield event.plain_result(guard_res.reply)
                    return

            ext = ".gif" if _is_gif(input_path) else ".png"
            output_path = os.path.join(TMP_DIR, f"pt_out_{os.getpid()}_{uid}{ext}")

            try:
                await loop.run_in_executor(None, processor, input_path, output_path)
            except Exception as e:
                logger.error(f"[pic_toolbox] {label} 失败: {e}")
                try:
                    os.remove(output_path)
                except OSError:
                    pass
                yield event.plain_result(f"处理失败: {e}")
                return

            self._quota.commit(user_id, reserved=reserved_quota)
            committed = True
        finally:
            if input_path:
                try:
                    os.remove(input_path)
                except OSError:
                    pass
            if not committed:
                self._quota.release(user_id, reserved=reserved_quota)

        if get_prefix:
            prefix_text = get_prefix()
        else:
            prefix_text = None
        if prefix_text:
            yield event.chain_result([
                Comp.Plain(prefix_text + "\n"),
                Comp.Image(file=str(output_path)),
            ])
        else:
            yield event.chain_result([Comp.Image(file=str(output_path))])
        # 延迟 10s 后清理输出文件（给 QQ 足够时间上传）
        out = output_path
        async def _cleanup():
            await asyncio.sleep(10)
            try:
                os.remove(out)
                logger.debug(f"[pic_toolbox] 清理临时文件: {os.path.basename(out)}")
            except OSError:
                pass
        asyncio.ensure_future(_cleanup())

    async def _dual_avatar(self, event: AstrMessageEvent, at_qq: str, processor):
        """双头像处理：指令者 + 被 @ 者。"""
        sender_qq, quota_error, reserved_quota = self._reserve_quota(event)
        if quota_error:
            yield event.plain_result(quota_error)
            return

        committed = False
        uid = uuid.uuid4().hex[:8]
        c_path = os.path.join(TMP_DIR, f"pt_da_c_{os.getpid()}_{uid}.png")
        t_path = os.path.join(TMP_DIR, f"pt_da_t_{os.getpid()}_{uid}.png")
        o_path = os.path.join(TMP_DIR, f"pt_da_o_{os.getpid()}_{uid}.gif")

        def _clean_inputs():
            for p in (c_path, t_path):
                try:
                    os.remove(p)
                except OSError:
                    pass

        try:
            loop = asyncio.get_event_loop()
            ok1 = await loop.run_in_executor(None, _download_sync, QQ_AVATAR_URL.format(qq=sender_qq), c_path)
            ok2 = await loop.run_in_executor(None, _download_sync, QQ_AVATAR_URL.format(qq=at_qq), t_path)
            if not (ok1 and ok2):
                yield event.plain_result("下载失败")
                return

            try:
                processor(c_path, t_path, o_path)
            except Exception as e:
                yield event.plain_result(f"失败: {e}")
                try:
                    os.remove(o_path)
                except OSError:
                    pass
                return

            self._quota.commit(sender_qq, reserved=reserved_quota)
            committed = True
            yield event.chain_result([Comp.Image(file=str(o_path))])
            out = o_path
            async def _cleanup():
                await asyncio.sleep(10)
                try:
                    os.remove(out)
                    logger.debug(f"[pic_toolbox] 清理临时文件: {os.path.basename(out)}")
                except OSError:
                    pass
            asyncio.ensure_future(_cleanup())
        finally:
            _clean_inputs()
            if not committed:
                self._quota.release(sender_qq, reserved=reserved_quota)

    @staticmethod
    def _cleanup_stale_tempfiles():
        """清除进程崩溃后残留的旧临时文件（超过 1 小时的）。"""
        import time
        now = time.time()
        cutoff = now - 3600
        try:
            for fname in os.listdir(TMP_DIR):
                if fname.startswith("pt_") and not fname.endswith((".py", ".pyc")):
                    fpath = os.path.join(TMP_DIR, fname)
                    try:
                        if os.path.getmtime(fpath) < cutoff:
                            os.remove(fpath)
                            logger.info(f"[pic_toolbox] 清理残留: {fname}")
                    except OSError:
                        pass
        except OSError:
            pass

    async def _ingest_guard_refs(
        self,
        event: AstrMessageEvent,
        scope_id: str,
        label_name: str,
        sources: list[str],
        *,
        session: dict | None = None,
    ):
        loop = asyncio.get_event_loop()
        added = 0
        dup = 0
        failed = 0
        last_id = ""
        embedded = False
        for image_url in sources:
            uid = uuid.uuid4().hex[:8]
            tmp_path = os.path.join(TMP_DIR, f"pt_guard_{os.getpid()}_{uid}.tmp")
            try:
                ok = await loop.run_in_executor(None, _download_sync, image_url, tmp_path)
                if not ok:
                    failed += 1
                    continue
                raw_bytes = Path(tmp_path).read_bytes()
                item = await loop.run_in_executor(
                    None, self._guard.add_ref, scope_id, raw_bytes, "qq_upload.png"
                )
                last_id = item["id"]
                embedded = bool(item.get("embedded"))
                if item.get("duplicate"):
                    dup += 1
                else:
                    added += 1
            except Exception as exc:
                logger.warning(f"[pic_toolbox] 录入参考图失败: {exc}")
                failed += 1
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        if session is not None:
            session["added"] += added
            session["dup"] += dup
            parts = []
            if added:
                parts.append(f"新增 {added} 张")
            if dup:
                parts.append(f"重复跳过 {dup} 张")
            if failed:
                parts.append(f"失败 {failed} 张")
            summary = "，".join(parts) or "未识别到有效图片"
            yield event.plain_result(
                f"已录入「{label_name}」（{summary}；本次累计 {session['added']} 张）。可继续发图，或发「完成」结束。"
            )
            return

        if len(sources) == 1 and failed == 0:
            if dup:
                yield event.plain_result(f"该图片已在「{label_name}」参考库中（ID: {last_id}）。")
            else:
                state_tip = "已完成 DINOv2 特征提取" if embedded else "已保存（当前仅 dHash 模式）"
                yield event.plain_result(f"已加入「{label_name}」参考库（ID: {last_id}，{state_tip}）。")
        else:
            yield event.plain_result(
                f"已处理「{label_name}」参考图：新增 {added} 张，重复跳过 {dup} 张，失败 {failed} 张。"
            )

    async def _handle_guard_admin(
        self,
        event: AstrMessageEvent,
        head: str,
        arg: str,
        quoted_image_url: str | None,
        *,
        session_key: tuple[str, str] = ("private", "unknown"),
    ):
        if head == "黑图列表":
            state = self._guard.get_state()
            prob_pct = int(round(self._guard_ban_probability * 100))
            lines = [
                f"拦截开关：{'开启' if self._enable_content_guard else '关闭'} | 模型：{state['model'].get('name') or state['model'].get('engine')}",
                f"默认阈值：{self._guard.default_threshold:.2f} | 默认禁言：{self._guard_ban_seconds}s | 禁言概率：{prob_pct}%（与文案二选一） | 扣次：{'是' if self._guard_deduct_quota else '否'}",
            ]
            for rule in state["rules"]:
                status = "启用" if rule["enabled"] else "停用"
                lines.append(f"- {rule['name']} ({rule['id']}, {status}): {len(rule['refs'])} 张 | 回复「{rule['reply']}」")
            lines.append(f"- 防误杀对照图 ({ALLOW_SCOPE}): {len(state['allow_refs'])} 张")
            yield event.plain_result("\n".join(lines))
            return

        if head == "删黑图":
            parts = arg.split(maxsplit=1)
            if len(parts) != 2:
                yield event.plain_result("用法：/删黑图 <分类名或allow> <参考图ID或文件名>")
                return
            scope_key, ref_key = parts[0].strip(), parts[1].strip()
            if scope_key == ALLOW_SCOPE:
                scope_id = ALLOW_SCOPE
            else:
                rule = self._guard.get_rule(scope_key)
                if rule is None:
                    yield event.plain_result(f"未找到分类：{scope_key}")
                    return
                scope_id = rule.id
            ok = self._guard.delete_ref(scope_id, ref_key)
            yield event.plain_result("已删除参考图。" if ok else "未找到对应参考图。")
            return

        if head in {"禁止", "拉黑图"}:
            if not arg:
                yield event.plain_result("用法：/禁止 <关键词>（可附带/引用图片，或不带图进入连续传图模式），例如 /禁止 鼠鼠")
                return
            rule = self._guard.get_rule(arg)
            existed = rule is not None
            if rule is None:
                rule = self._guard.upsert_rule(name=arg, reply=f"禁止{arg}")

            sources = [quoted_image_url] if quoted_image_url else self._extract_all_image_urls(event)
            if sources:
                async for r in self._ingest_guard_refs(event, rule.id, rule.name, sources):
                    yield r
                return

            self._pending_guard_uploads[session_key] = {
                "rule_id": rule.id,
                "rule_name": rule.name,
                "expires_at": time.time() + 120.0,
                "added": 0,
                "dup": 0,
            }
            prefix = f"已选中分类「{rule.name}」（回复「{rule.reply}」）" if existed else f"已创建分类「{rule.name}」（回复「{rule.reply}」）"
            yield event.plain_result(
                f"{prefix}。已进入连续上传代表图模式（120 秒内直接发送图片，可多张；发送「完成」或「取消」结束）。"
            )
            return

        image_url = quoted_image_url or self._extract_image_url(event)
        if not image_url:
            yield event.plain_result("请引用或附带一张图片。")
            return

        uid = uuid.uuid4().hex[:8]
        tmp_path = os.path.join(TMP_DIR, f"pt_guard_{os.getpid()}_{uid}.tmp")
        loop = asyncio.get_event_loop()
        try:
            ok = await loop.run_in_executor(None, _download_sync, image_url, tmp_path)
            if not ok:
                yield event.plain_result("图片读取失败，请重新发送或稍后重试。")
                return
            if head == "测黑图":
                res = await loop.run_in_executor(
                    None, lambda: self._guard.check_image(tmp_path, "测黑图", record_log=False)
                )
                lines = [
                    f"结论：{'会拦截' if res.blocked else '放行'}（{res.match_type}，{res.elapsed_ms} ms）",
                    f"白名单对照分：{res.allow_score:.4f}",
                ]
                for info in res.scores_by_rule.values():
                    lines.append(f"- {info['name']}: {info['score']:.4f} / 阈值 {info['threshold']:.2f}（{info['count']} 张）")
                if res.blocked:
                    lines.append(f"命中：{res.rule_name} → 回复「{res.reply}」（参考图 {res.matched_ref}）")
                yield event.plain_result("\n".join(lines))
                return

            raw_bytes = Path(tmp_path).read_bytes()
            item = await loop.run_in_executor(
                None, self._guard.add_ref, ALLOW_SCOPE, raw_bytes, "qq_upload.png"
            )
            tip = "已存在（自动去重）" if item.get("duplicate") else f"已加入防误杀对照图（ID: {item['id']}）"
            yield event.plain_result(tip)
        except Exception as exc:
            yield event.plain_result(f"操作失败：{exc}")
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    async def terminate(self):
        self._webui.closed = True
