from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from meme.quota import DailyQuotaManager, parse_daily_limit, parse_whitelist
from test_reverse import _load_plugin_module, _make_colored_frames


class _QuotaEvent:
    def __init__(self, sender_id: str, message_str: str, messages: list):
        self._sender_id = str(sender_id)
        self.message_str = message_str
        self._messages = messages
        self.stopped = False

    def get_sender_id(self):
        return self._sender_id

    def get_messages(self):
        return self._messages

    def stop_event(self):
        self.stopped = True

    def plain_result(self, text: str):
        return ("plain", text)

    def chain_result(self, chain: list):
        return ("chain", chain)


class DailyQuotaManagerTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.usage_file = self.root / "daily_usage.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_helpers_parse_limit_and_whitelist(self):
        self.assertEqual(parse_daily_limit(None, 10), 10)
        self.assertEqual(parse_daily_limit(True, 10), 10)
        self.assertEqual(parse_daily_limit("-5", 10), 0)
        self.assertEqual(parse_daily_limit("15", 10), 15)
        self.assertEqual(parse_daily_limit(0, 10), 0)
        self.assertEqual(parse_whitelist("10001\n10002, 10003；10004 10005"), {"10001", "10002", "10003", "10004", "10005"})
        self.assertEqual(parse_whitelist(["u1", " u2 "]), {"u1", "u2"})

    def test_unified_limit_blocks_at_ten_and_persists_across_restarts(self):
        fixed_ts = datetime(2026, 12, 7, 14, 0, tzinfo=timezone(timedelta(hours=8))).timestamp()
        mgr = DailyQuotaManager(self.usage_file, daily_limit=10, clock=lambda: fixed_ts)

        for i in range(10):
            allowed, used, limit, reserved = mgr.reserve("10001")
            self.assertTrue(allowed)
            self.assertEqual((used, limit, reserved), (i, 10, True))
            self.assertEqual(mgr.commit("10001", reserved=reserved), i + 1)

        self.assertEqual(mgr.reserve("10001"), (False, 10, 10, False))
        # 其他用户独立计数
        allowed_other, used_other, limit_other, reserved_other = mgr.reserve("20002")
        self.assertTrue(allowed_other)
        self.assertEqual((used_other, limit_other, reserved_other), (0, 10, True))
        mgr.release("20002", reserved=reserved_other)
        self.assertEqual(mgr.usage_of("20002"), (0, 10))

        # 重启后加载同一持久化文件
        mgr_reloaded = DailyQuotaManager(self.usage_file, daily_limit=10, clock=lambda: fixed_ts)
        self.assertEqual(mgr_reloaded.usage_of("10001"), (10, 10))
        self.assertEqual(mgr_reloaded.reserve("10001"), (False, 10, 10, False))

    def test_beijing_midnight_rollover_resets_usage(self):
        bj = timezone(timedelta(hours=8))
        now = [datetime(2026, 12, 7, 23, 59, 55, tzinfo=bj).timestamp()]
        mgr = DailyQuotaManager(self.usage_file, daily_limit=2, clock=lambda: now[0])

        for _ in range(2):
            allowed, _, _, reserved = mgr.reserve("10001")
            self.assertTrue(allowed)
            mgr.commit("10001", reserved=reserved)
        self.assertFalse(mgr.reserve("10001")[0])

        # 跨越北京时间 00:00:00 后自动重置
        now[0] = datetime(2026, 12, 8, 0, 0, 1, tzinfo=bj).timestamp()
        self.assertEqual(mgr.usage_of("10001"), (0, 2))
        allowed, used, limit, reserved = mgr.reserve("10001")
        self.assertTrue(allowed)
        self.assertEqual((used, limit, reserved), (0, 2, True))

    def test_concurrent_reservation_is_atomic(self):
        mgr = DailyQuotaManager(self.usage_file, daily_limit=1)
        barrier = threading.Barrier(4)
        outcomes = []
        lock = threading.Lock()

        def worker():
            barrier.wait(timeout=5)
            res = mgr.reserve("10001")
            with lock:
                outcomes.append(res[0])

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(outcomes.count(True), 1)
        self.assertEqual(outcomes.count(False), 3)

    def test_zero_limit_and_whitelist_bypass_quota(self):
        mgr_unlim = DailyQuotaManager(self.usage_file, daily_limit=0)
        self.assertEqual(mgr_unlim.reserve("10001"), (True, 0, 0, False))

        mgr_wl = DailyQuotaManager(self.root / "wl.json", daily_limit=1, whitelist="10001")
        self.assertEqual(mgr_wl.reserve("10001"), (True, 0, 0, False))
        self.assertEqual(mgr_wl.reserve("10002"), (True, 0, 1, True))


class PluginUnifiedQuotaIntegrationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.data_dir = self.root / "astrbot_data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.plugin_mod, self.comp_mod = _load_plugin_module(self.data_dir)

        self.png_path = self.root / "pic.png"
        Image.new("RGBA", (32, 32), (120, 80, 200, 255)).save(self.png_path)

        self.gif_path = self.root / "anim.gif"
        frames = _make_colored_frames()
        frames[0].save(
            self.gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=[60, 100, 140],
            loop=0,
            disposal=2,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    async def _run_cmd(self, plugin, event):
        results = []
        with patch.object(self.plugin_mod.asyncio, "ensure_future", side_effect=lambda coro: coro.close()):
            async for item in plugin.handle_all_commands(event):
                results.append(item)
        return results

    async def test_all_features_share_daily_limit_and_failures_do_not_charge(self):
        plugin = self.plugin_mod.PicToolboxPlugin(
            context=None,
            config={"enable_at_avatar": True, "match_mode": False, "daily_user_limit": 4},
        )
        sender = "10001"

        # 0. 静态图执行倒放失败，不应扣除次数
        fail_ev = _QuotaEvent(
            sender,
            "倒放",
            [self.comp_mod.Reply(id="1", chain=[self.comp_mod.Image(file=str(self.png_path))]), self.comp_mod.Plain("倒放")],
        )
        fail_res = await self._run_cmd(plugin, fail_ev)
        self.assertEqual(fail_res[0][0], "plain")
        self.assertIn("处理失败", fail_res[0][1])
        self.assertEqual(plugin._quota.usage_of(sender), (0, 4))

        # 1. 反色（静态图） -> 1/4
        r1 = await self._run_cmd(
            plugin,
            _QuotaEvent(sender, "/反色", [self.comp_mod.Plain("/反色"), self.comp_mod.Image(file=str(self.png_path))]),
        )
        self.assertEqual(r1[0][0], "chain")
        Path(r1[0][1][0].file).unlink(missing_ok=True)

        # 2. 左右翻转 -> 2/4
        r2 = await self._run_cmd(
            plugin,
            _QuotaEvent(sender, "/左右翻转", [self.comp_mod.Plain("/左右翻转"), self.comp_mod.Image(file=str(self.png_path))]),
        )
        self.assertEqual(r2[0][0], "chain")
        Path(r2[0][1][0].file).unlink(missing_ok=True)

        # 3. 倒放（引用 GIF） -> 3/4
        r3 = await self._run_cmd(
            plugin,
            _QuotaEvent(
                sender,
                "倒放",
                [self.comp_mod.Reply(id="2", chain=[self.comp_mod.Image(file=str(self.gif_path))]), self.comp_mod.Plain("倒放")],
            ),
        )
        self.assertEqual(r3[0][0], "chain")
        Path(r3[0][1][0].file).unlink(missing_ok=True)

        # 4. 双头像 /操你 -> 4/4（覆盖 _dual_avatar 路径）
        def _fake_download(url, dst):
            Image.new("RGBA", (32, 32), (200, 100, 50, 255)).save(dst)
            return True

        with patch.object(self.plugin_mod, "_download_sync", side_effect=_fake_download), \
                patch.object(self.plugin_mod.do, "generate_do", side_effect=lambda c, t, o: Image.new("RGBA", (32, 32)).save(o, "GIF")):
            r4 = await self._run_cmd(
                plugin,
                _QuotaEvent(sender, "/操你 @20002", [self.comp_mod.Plain("/操你 "), self.comp_mod.At(qq="20002")]),
            )
        self.assertEqual(r4[0][0], "chain")
        Path(r4[0][1][0].file).unlink(missing_ok=True)
        self.assertEqual(plugin._quota.usage_of(sender), (4, 4))

        # 5. 第 5 次无论任何功能都应直接拦截且不下载图片
        with patch.object(self.plugin_mod, "_download_sync", side_effect=AssertionError("should not download over quota")):
            r5 = await self._run_cmd(
                plugin,
                _QuotaEvent(sender, "/万花筒", [self.comp_mod.Plain("/万花筒"), self.comp_mod.Image(file=str(self.png_path))]),
            )
            r5_dual = await self._run_cmd(
                plugin,
                _QuotaEvent(sender, "/抽你 @20002", [self.comp_mod.Plain("/抽你 "), self.comp_mod.At(qq="20002")]),
            )
        self.assertEqual(r5[0], ("plain", "今日图片处理工具箱使用次数已达上限（4/4 次），请明日零点后再试。"))
        self.assertEqual(r5_dual[0], ("plain", "今日图片处理工具箱使用次数已达上限（4/4 次），请明日零点后再试。"))

        # 6. 其他用户仍有自己的独立额度
        r_other = await self._run_cmd(
            plugin,
            _QuotaEvent("20002", "/反色", [self.comp_mod.Plain("/反色"), self.comp_mod.Image(file=str(self.png_path))]),
        )
        self.assertEqual(r_other[0][0], "chain")
        Path(r_other[0][1][0].file).unlink(missing_ok=True)
        self.assertEqual(plugin._quota.usage_of("20002"), (1, 4))

    async def test_whitelist_user_and_stale_cleanup_preserves_usage_file(self):
        plugin = self.plugin_mod.PicToolboxPlugin(
            context=None,
            config={"daily_user_limit": 1, "limit_whitelist_users": "10001"},
        )
        for _ in range(3):
            res = await self._run_cmd(
                plugin,
                _QuotaEvent("10001", "/反色", [self.comp_mod.Plain("/反色"), self.comp_mod.Image(file=str(self.png_path))]),
            )
            self.assertEqual(res[0][0], "chain")
            Path(res[0][1][0].file).unlink(missing_ok=True)

        # 验证 daily_usage.json 即使过期也不会被 _cleanup_stale_tempfiles 误删
        usage_file = plugin._quota.storage_path
        self.assertTrue(usage_file.exists())
        old_time = time.time() - 7200
        import os
        os.utime(usage_file, (old_time, old_time))
        plugin._cleanup_stale_tempfiles()
        self.assertTrue(usage_file.exists())


if __name__ == "__main__":
    unittest.main()
