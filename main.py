"""图片处理工具箱：反色、调速、@用户反色（参照 pic_mirror 的指令解析模式）"""

import asyncio
import os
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
        self._enable_at_avatar = config.get("enable_at_avatar", True)
        self._match_mode = config.get("match_mode", False)
        self._gif_speed_allow_frame_drop = config.get("gif_speed_allow_frame_drop", False)
        self._quota = DailyQuotaManager(
            TMP_DIR / "daily_usage.json",
            daily_limit=parse_daily_limit(config.get("daily_user_limit", 10), 10),
            whitelist=parse_whitelist(config.get("limit_whitelist_users", "")),
            user_limits=config.get("user_daily_limits", ""),
            group_limits=config.get("group_daily_limits", ""),
        )
        # 启动时清理旧临时文件（进程崩溃残留）
        self._cleanup_stale_tempfiles()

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
                actual_cmd = parts[1].strip()

        # 去掉可能的前导 /
        cmd_text = actual_cmd.lstrip("/").strip()

        # 单独发送图片或 QQ 表情时 message_str 可能为空。
        # 没有指令文本就直接忽略，避免后续 split()[0] 越界。
        if not cmd_text:
            return

        image_commands = {
            "万花筒", "像素化", "浮雕", "油画", "故障风", "反色",
            "左右翻转", "上下翻转", "顺时针", "逆时针", "对称",
            "左对称", "右对称", "上对称", "下对称", "摸头", "发射", "调速", "加速", "倒放",
        }
        if (
            (not quoted_image_url or quoted_image_url.startswith("qqface://"))
            and cmd_text.split(maxsplit=1)[0] in image_commands
        ):
            onebot_source = await self._extract_onebot_quoted_source(event)
            if onebot_source:
                quoted_image_url = onebot_source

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

    async def terminate(self):
        pass
