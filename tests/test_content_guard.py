import asyncio
import base64
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from meme.content_guard import ALLOW_SCOPE, ContentGuard, sample_image_frames
from meme.moderation import check_ban_permission, try_group_ban
from test_reverse import _load_plugin_module


def _img_bytes(color, size=(64, 64), fmt="PNG", pattern=None) -> bytes:
    im = Image.new("RGB", size, color)
    if pattern == "blob":
        draw = ImageDraw.Draw(im)
        w, h = size
        draw.ellipse((int(w * 0.12), int(h * 0.10), int(w * 0.68), int(h * 0.72)), fill=(250, 240, 220))
        draw.rectangle((int(w * 0.55), int(h * 0.58), int(w * 0.92), int(h * 0.92)), fill=(30, 40, 90))
    elif pattern == "stripe":
        draw = ImageDraw.Draw(im)
        for x in range(0, size[0], 8):
            draw.rectangle((x, 0, x + 3, size[1]), fill=(255 - color[0], 255 - color[1], 255 - color[2]))
    elif pattern == "circle":
        draw = ImageDraw.Draw(im)
        draw.ellipse((10, 10, size[0] - 10, size[1] - 10), fill=(255, 255, 255))
    buf = BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def _animated_gif_bytes(colors) -> bytes:
    frames = [Image.new("RGB", (48, 48), c) for c in colors]
    buf = BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
    )
    return buf.getvalue()


def _color_embedder(im: Image.Image) -> np.ndarray:
    """确定性轻量向量桩：用平均 RGB 方向模拟余弦相似度。"""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    mean = arr.mean(axis=(0, 1)) + 1.0
    vec = np.zeros(8, dtype=np.float32)
    vec[:3] = mean
    return vec


class _FakeBot:
    def __init__(self, roles: dict[str, str], fail_ban: bool = False):
        self.roles = roles
        self.fail_ban = fail_ban
        self.bans: list[tuple[int, int, int]] = []

    async def get_group_member_info(self, group_id: int, user_id: int):
        return {"role": self.roles.get(str(user_id), "member")}

    async def set_group_ban(self, group_id: int, user_id: int, duration: int):
        if self.fail_ban:
            raise RuntimeError("boom")
        self.bans.append((group_id, user_id, duration))


class _FakeEvent:
    def __init__(
        self,
        *,
        sender_id="20002",
        group_id="10001",
        self_id="99999",
        message_str="",
        messages=None,
        bot=None,
        admin=False,
    ):
        self._sender_id = str(sender_id)
        self._group_id = str(group_id)
        self._self_id = str(self_id)
        self.message_str = message_str
        self._messages = messages or []
        self.bot = bot
        self._admin = admin
        self.stopped = False

    def get_sender_id(self):
        return self._sender_id

    def get_group_id(self):
        return self._group_id

    def get_self_id(self):
        return self._self_id

    def get_messages(self):
        return self._messages

    def is_admin(self):
        return self._admin

    def stop_event(self):
        self.stopped = True

    def plain_result(self, text: str):
        return ("plain", text)

    def chain_result(self, chain):
        return ("chain", chain)


class ContentGuardUnitTests(unittest.TestCase):
    def test_default_rules_and_empty_bank_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = ContentGuard(tmp, embedder=_color_embedder)
            state = guard.get_state()
            self.assertEqual([r["name"] for r in state["rules"]], ["熊喵喵", "鼠鼠"])

            img_path = Path(tmp) / "query.png"
            img_path.write_bytes(_img_bytes((220, 40, 40)))
            res = guard.check_image(img_path, "对称")
            self.assertFalse(res.blocked)
            self.assertEqual(res.reason, "no_refs")

    def test_rule_crud_and_empty_rules_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = ContentGuard(tmp, embedder=_color_embedder)
            custom = guard.upsert_rule(name="测试分类", reply="禁止测试", ban_seconds=45, threshold=0.75)
            self.assertEqual(custom.ban_seconds, 45)
            self.assertEqual(custom.threshold, 0.75)

            self.assertTrue(guard.delete_rule("xiongmiao"))
            self.assertTrue(guard.delete_rule("shushu"))
            self.assertTrue(guard.delete_rule(custom.id))

            reloaded = ContentGuard(tmp, embedder=_color_embedder)
            self.assertEqual(reloaded.get_state()["rules"], [])

    def test_upload_dedup_exact_sha256_and_allow_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = ContentGuard(tmp, embedder=_color_embedder)
            red_bytes = _img_bytes((220, 30, 30), pattern="stripe")
            first = guard.add_ref("xiongmiao", red_bytes, "ref.png")
            dup = guard.add_ref("xiongmiao", red_bytes, "ref2.png")
            self.assertFalse(first["duplicate"])
            self.assertTrue(dup["duplicate"])

            q_path = Path(tmp) / "q.png"
            q_path.write_bytes(red_bytes)
            res = guard.check_image(q_path, "对称")
            self.assertTrue(res.blocked)
            self.assertEqual(res.rule_name, "熊喵喵")
            self.assertEqual(res.reply, "禁止熊喵喵")
            self.assertEqual(res.match_type, "sha256")

            # 添加到白名单对照图后优先放行
            guard.add_ref(ALLOW_SCOPE, red_bytes, "allow.png")
            res2 = guard.check_image(q_path, "对称")
            self.assertFalse(res2.blocked)
            self.assertEqual(res2.match_type, "allow_sha256")

    def test_embedding_match_margin_and_animated_frame_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = ContentGuard(tmp, embedder=_color_embedder, default_threshold=0.95, allow_margin=0.05)
            guard.add_ref("shushu", _img_bytes((240, 20, 20)), "red.png")
            # 动图中间帧为红色，应被抽帧命中
            gif_path = Path(tmp) / "anim.gif"
            gif_path.write_bytes(_animated_gif_bytes([(20, 200, 20), (238, 22, 22), (20, 20, 200)]))
            frames = sample_image_frames(gif_path, max_frames=3)
            self.assertEqual(len(frames), 3)

            res = guard.check_image(gif_path, "加速")
            self.assertTrue(res.blocked)
            self.assertEqual(res.rule_name, "鼠鼠")
            self.assertEqual(res.match_type, "dinov2")

            # 8 帧动图中目标仅出现在非首/中/尾的第 2 帧（idx=1），默认多帧采样仍应命中
            multi_colors = [
                (20, 200, 20),
                (239, 21, 21),
                (20, 120, 210),
                (200, 200, 30),
                (140, 30, 190),
                (30, 200, 190),
                (110, 110, 110),
                (25, 45, 160),
            ]
            multi_gif = Path(tmp) / "anim8.gif"
            multi_gif.write_bytes(_animated_gif_bytes(multi_colors))
            self.assertEqual(len(sample_image_frames(multi_gif)), 8)
            res8 = guard.check_image(multi_gif, "加速")
            self.assertTrue(res8.blocked)
            self.assertEqual(res8.rule_name, "鼠鼠")

            # 加入极相近白名单图，触发 margin 放行
            guard.add_ref(ALLOW_SCOPE, _img_bytes((236, 24, 24)), "near_allow.png")
            res_allow = guard.check_image(gif_path, "加速")
            self.assertFalse(res_allow.blocked)
            self.assertEqual(res_allow.reason, "allow_margin")

    def test_dhash_fallback_without_onnx_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = ContentGuard(tmp, model_path=str(Path(tmp) / "missing.onnx"))
            base = _img_bytes((200, 120, 40), size=(128, 128), pattern="blob")
            guard.add_ref("xiongmiao", base, "base.png")

            # 缩小尺寸 + JPEG 重压缩，无 ONNX 仍能通过 dHash 拦截
            im = Image.open(BytesIO(base)).resize((64, 64), Image.BICUBIC)
            q_path = Path(tmp) / "recompressed.jpg"
            im.save(q_path, format="JPEG", quality=80)
            res = guard.check_image(q_path, "对称")
            self.assertTrue(res.blocked)
            self.assertEqual(res.match_type, "dhash")

    def test_moderation_permissions_and_graceful_fallback(self):
        async def run():
            # 普通成员 -> Bot 管理员可禁言
            bot_ok = _FakeBot({"99999": "admin", "20002": "member"})
            evt_ok = _FakeEvent(bot=bot_ok)
            banned, reason = await try_group_ban(evt_ok, 30)
            self.assertTrue(banned)
            self.assertEqual(reason, "")
            self.assertEqual(bot_ok.bans, [(10001, 20002, 30)])

            # Bot 非管理员 -> 降级
            bot_member = _FakeBot({"99999": "member", "20002": "member"})
            banned2, reason2 = await try_group_ban(_FakeEvent(bot=bot_member), 30)
            self.assertFalse(banned2)
            self.assertIn("管理员", reason2)

            # 目标为群主 -> 降级
            bot_owner_target = _FakeBot({"99999": "admin", "20002": "owner"})
            can_ban, reason3 = await check_ban_permission(bot_owner_target, 10001, 20002, 99999)
            self.assertFalse(can_ban)
            self.assertIn("群主", reason3)

            # 禁用禁言（0 秒）或私聊
            self.assertEqual(await try_group_ban(evt_ok, 0), (False, "disabled"))
            self.assertEqual(await try_group_ban(_FakeEvent(group_id="", bot=bot_ok), 30), (False, "not_group"))

        asyncio.run(run())

    def test_plugin_blocks_without_deducting_quota_and_respects_mirror_scope(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                mod, comp_mod = _load_plugin_module(tmp_path)
                bot = _FakeBot({"99999": "admin", "20002": "member"})
                plugin = mod.PicToolboxPlugin(
                    types.SimpleNamespace(),
                    config={
                        "daily_user_limit": 1,
                        "enable_content_guard": True,
                        "guard_scope": "all",
                        "guard_ban_seconds": 30,
                        "guard_ban_probability": 1.0,
                        "guard_deduct_quota": False,
                    },
                )
                plugin._guard._custom_embedder = _color_embedder

                bad_bytes = _img_bytes((220, 40, 40), pattern="stripe")
                bad_path = tmp_path / "bad.png"
                bad_path.write_bytes(bad_bytes)
                plugin._guard.add_ref("xiongmiao", bad_bytes, "ref.png")

                # 命中拦截（概率 1.0 且权限足够）：仅禁言 30s，不发「禁止熊喵喵」，不扣次
                evt = _FakeEvent(
                    bot=bot,
                    message_str="对称",
                    messages=[comp_mod.Reply(chain=[comp_mod.Image(file=str(bad_path))])],
                )
                results = [item async for item in plugin.handle_all_commands(evt)]
                self.assertEqual(results, [])
                self.assertEqual(bot.bans, [(10001, 20002, 30)])
                self.assertEqual(plugin._quota.usage_of("20002")[0], 0)
                self.assertEqual(len(plugin._guard.get_state()["recent"]), 1)
                self.assertTrue(plugin._guard.get_state()["recent"][0]["banned"])

                # 概率 0.0：仅发固定文案，不触发禁言
                plugin.apply_guard_settings({"guard_ban_probability": 0.0})
                evt_text = _FakeEvent(
                    bot=bot,
                    message_str="对称",
                    messages=[comp_mod.Reply(chain=[comp_mod.Image(file=str(bad_path))])],
                )
                text_results = [item async for item in plugin.handle_all_commands(evt_text)]
                self.assertEqual(text_results, [("plain", "禁止熊喵喵")])
                self.assertEqual(len(bot.bans), 1)

                # 概率 1.0 但 Bot 无权限：自动降级为发送固定文案
                plugin.apply_guard_settings({"guard_ban_probability": 1.0})
                no_perm_bot = _FakeBot({"99999": "member", "20002": "member"})
                evt_fallback = _FakeEvent(
                    bot=no_perm_bot,
                    message_str="对称",
                    messages=[comp_mod.Reply(chain=[comp_mod.Image(file=str(bad_path))])],
                )
                fb_results = [item async for item in plugin.handle_all_commands(evt_fallback)]
                self.assertEqual(fb_results, [("plain", "禁止熊喵喵")])
                self.assertEqual(no_perm_bot.bans, [])

                # 改为 mirror_only 后，非对称指令 /反色 应正常放行并扣次
                plugin.apply_guard_settings({"guard_scope": "mirror_only"})
                evt2 = _FakeEvent(
                    bot=bot,
                    message_str="/反色",
                    messages=[comp_mod.Reply(chain=[comp_mod.Image(file=str(bad_path))])],
                )
                results2 = [item async for item in plugin.handle_all_commands(evt2)]
                self.assertEqual(len(results2), 1)
                self.assertEqual(results2[0][0], "chain")
                self.assertEqual(plugin._quota.usage_of("20002")[0], 1)

                # 管理员 /黑图列表 与 /测黑图
                evt_list = _FakeEvent(admin=True, message_str="/黑图列表")
                list_res = [item async for item in plugin.handle_all_commands(evt_list)]
                self.assertIn("熊喵喵", list_res[0][1])

                evt_test = _FakeEvent(
                    admin=True,
                    message_str="/测黑图",
                    messages=[comp_mod.Reply(chain=[comp_mod.Image(file=str(bad_path))])],
                )
                test_res = [item async for item in plugin.handle_all_commands(evt_test)]
                self.assertIn("会拦截", test_res[0][1])

                # 非管理员不能调用 /拉黑图
                evt_non_admin = _FakeEvent(
                    admin=False,
                    message_str="/拉黑图 熊喵喵",
                    messages=[comp_mod.Reply(chain=[comp_mod.Image(file=str(bad_path))])],
                )
                non_admin_res = [item async for item in plugin.handle_all_commands(evt_non_admin)]
                self.assertEqual(non_admin_res, [])
                self.assertFalse(evt_non_admin.stopped)

                # WebUI 鉴权拒绝未登录或 api_key 会话
                fake_req = types.SimpleNamespace(username="api_key:bad", query={})
                with patch.dict(plugin._webui.authorize.__globals__, {"request": fake_req}):
                    res_denied = await plugin._webui.state()
                    self.assertEqual(res_denied["status"], "error")
                fake_req.username = "admin"
                with patch.dict(plugin._webui.authorize.__globals__, {"request": fake_req}):
                    res_ok = await plugin._webui.state()
                    self.assertEqual(res_ok["status"], "ok")
                    self.assertEqual(res_ok["data"]["settings"]["guard_ban_seconds"], 30)
                    self.assertEqual(res_ok["data"]["settings"]["guard_ban_probability"], 1.0)

        asyncio.run(run())

    def test_ban_keyword_command_and_continuous_upload_session(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                mod, comp_mod = _load_plugin_module(tmp_path)
                plugin = mod.PicToolboxPlugin(types.SimpleNamespace(), config={})
                plugin._guard._custom_embedder = _color_embedder

                p1 = tmp_path / "r1.png"
                p2 = tmp_path / "r2.png"
                p3 = tmp_path / "r3.png"
                p1.write_bytes(_img_bytes((20, 180, 60), pattern="blob"))
                p2.write_bytes(_img_bytes((20, 60, 210), pattern="circle"))
                p3.write_bytes(_img_bytes((180, 40, 180), pattern="blob"))

                # 1. 不带图发 /禁止 鼠鼠 -> 进入连续上传模式
                evt_start = _FakeEvent(sender_id="8888", admin=True, message_str="/禁止 鼠鼠")
                start_res = [item async for item in plugin.handle_all_commands(evt_start)]
                self.assertIn("连续上传代表图模式", start_res[0][1])

                # 2. 管理员发裸图（message_str=""）-> 自动入库
                evt_img1 = _FakeEvent(sender_id="8888", admin=True, message_str="", messages=[comp_mod.Image(file=str(p1))])
                img1_res = [item async for item in plugin.handle_all_commands(evt_img1)]
                self.assertTrue(evt_img1.stopped)
                self.assertIn("新增 1 张", img1_res[0][1])

                # 3. 同群非管理员发图 -> 不被捕获
                evt_other = _FakeEvent(sender_id="7777", admin=False, message_str="", messages=[comp_mod.Image(file=str(p2))])
                other_res = [item async for item in plugin.handle_all_commands(evt_other)]
                self.assertEqual(other_res, [])
                self.assertFalse(evt_other.stopped)

                # 4. 管理员一条消息发 2 张图（含重复）-> 新增 1 + 重复 1
                evt_multi = _FakeEvent(
                    sender_id="8888",
                    admin=True,
                    message_str="",
                    messages=[comp_mod.Image(file=str(p1)), comp_mod.Image(file=str(p2))],
                )
                multi_res = [item async for item in plugin.handle_all_commands(evt_multi)]
                self.assertIn("新增 1 张", multi_res[0][1])
                self.assertIn("重复跳过 1 张", multi_res[0][1])

                # 5. 发「完成」退出会话
                evt_done = _FakeEvent(sender_id="8888", admin=True, message_str="完成")
                done_res = [item async for item in plugin.handle_all_commands(evt_done)]
                self.assertIn("新增 2 张", done_res[0][1])
                self.assertIn("重复跳过 1 张", done_res[0][1])
                self.assertEqual(len(plugin._guard.get_state()["rules"][1]["refs"]), 2)

                # 6. 带图发 /禁止 新梗 -> 自动创建分类「新梗」(回复「禁止新梗」) 并立即入库
                evt_inline = _FakeEvent(
                    sender_id="8888",
                    admin=True,
                    message_str="/禁止 新梗",
                    messages=[comp_mod.Image(file=str(p3))],
                )
                inline_res = [item async for item in plugin.handle_all_commands(evt_inline)]
                self.assertIn("已加入「新梗」", inline_res[0][1])
                rule = plugin._guard.get_rule("新梗")
                self.assertIsNotNone(rule)
                self.assertEqual(rule.reply, "禁止新梗")

                # 7. 引用图片 + QQ 自动 @ 前缀发 @原发送者 /禁止 鼠鼠 -> 不截断关键词并直接入库
                p4 = tmp_path / "r4.png"
                p4.write_bytes(_img_bytes((240, 180, 20), pattern="blob"))
                evt_quoted_at = _FakeEvent(
                    sender_id="8888",
                    admin=True,
                    message_str="@原发送者 /禁止 鼠鼠",
                    messages=[comp_mod.At(qq="12345"), comp_mod.Reply(chain=[comp_mod.Image(file=str(p4))])],
                )
                quoted_at_res = [item async for item in plugin.handle_all_commands(evt_quoted_at)]
                self.assertIn("已加入「鼠鼠」", quoted_at_res[0][1])
                self.assertEqual(len(plugin._guard.get_state()["rules"][1]["refs"]), 3)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
