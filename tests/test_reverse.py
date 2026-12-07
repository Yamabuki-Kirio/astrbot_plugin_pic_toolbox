import importlib.util
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from meme.gif_reverse import reverse_gif


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_colored_frames(size=(32, 32)):
    colors = [
        (230, 30, 30, 255),
        (30, 210, 40, 255),
        (30, 70, 235, 255),
    ]
    frames = []
    for color in colors:
        frames.append(Image.new("RGBA", size, color))
    return frames


def _load_plugin_module(data_dir: Path):
    """在隔离的 astrbot 桩环境下加载主插件模块，避免影响其他测试。"""
    comp_mod = types.ModuleType("astrbot.api.message_components")

    class Plain:
        def __init__(self, text: str = ""):
            self.text = text

    class CompImage:
        def __init__(self, file: str = "", url: str | None = None):
            self.file = file
            self.url = url

    class Face:
        def __init__(self, id: int | str = 0):
            self.id = id

    class Reply:
        def __init__(self, id=None, chain=None):
            self.id = id
            self.chain = chain if chain is not None else []

    class At:
        def __init__(self, qq=None, target=None, user_id=None, id=None):
            self.qq = qq
            self.target = target
            self.user_id = user_id
            self.id = id

    comp_mod.Plain = Plain
    comp_mod.Image = CompImage
    comp_mod.Face = Face
    comp_mod.Reply = Reply
    comp_mod.At = At

    logger_obj = types.SimpleNamespace(
        info=lambda *a, **kw: None,
        debug=lambda *a, **kw: None,
        warning=lambda *a, **kw: None,
        error=lambda *a, **kw: None,
    )

    filter_mod = types.ModuleType("astrbot.api.event.filter")

    class EventMessageType:
        ALL = "ALL"

    def _decorator(*args, **kwargs):
        return lambda fn: fn

    filter_mod.EventMessageType = EventMessageType
    filter_mod.event_message_type = _decorator

    class AstrMessageEvent:
        pass

    event_mod = types.ModuleType("astrbot.api.event")
    event_mod.filter = filter_mod
    event_mod.AstrMessageEvent = AstrMessageEvent

    class Context:
        pass

    class Star:
        def __init__(self, context=None):
            self.context = context

    star_mod = types.ModuleType("astrbot.api.star")
    star_mod.Context = Context
    star_mod.Star = Star

    api_mod = types.ModuleType("astrbot.api")
    api_mod.message_components = comp_mod
    api_mod.logger = logger_obj
    api_mod.event = event_mod
    api_mod.star = star_mod

    astrbot_path_mod = types.ModuleType("astrbot.core.utils.astrbot_path")
    astrbot_path_mod.get_astrbot_data_path = lambda: str(data_dir)

    utils_mod = types.ModuleType("astrbot.core.utils")
    utils_mod.astrbot_path = astrbot_path_mod
    core_mod = types.ModuleType("astrbot.core")
    core_mod.utils = utils_mod

    astrbot_mod = types.ModuleType("astrbot")
    astrbot_mod.api = api_mod
    astrbot_mod.core = core_mod

    pkg_mod = types.ModuleType("pic_toolbox_testpkg")
    pkg_mod.__path__ = [str(REPO_ROOT)]

    patched_modules = {
        "astrbot": astrbot_mod,
        "astrbot.api": api_mod,
        "astrbot.api.message_components": comp_mod,
        "astrbot.api.event": event_mod,
        "astrbot.api.event.filter": filter_mod,
        "astrbot.api.star": star_mod,
        "astrbot.core": core_mod,
        "astrbot.core.utils": utils_mod,
        "astrbot.core.utils.astrbot_path": astrbot_path_mod,
        "pic_toolbox_testpkg": pkg_mod,
    }

    spec = importlib.util.spec_from_file_location(
        "pic_toolbox_testpkg.main",
        str(REPO_ROOT / "main.py"),
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, patched_modules):
        sys.modules["pic_toolbox_testpkg.main"] = module
        spec.loader.exec_module(module)
    return module, comp_mod


class _FakeEvent:
    def __init__(self, message_str: str, messages: list, bot=None):
        self.message_str = message_str
        self._messages = messages
        self.bot = bot
        self.stopped = False

    def get_messages(self):
        return self._messages

    def stop_event(self):
        self.stopped = True

    def plain_result(self, text: str):
        return ("plain", text)

    def chain_result(self, chain: list):
        return ("chain", chain)


class ReverseGifTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_reverse_variable_duration_gif_preserves_order_and_durations(self):
        src = self.root / "var.gif"
        dst = self.root / "var_rev.gif"
        frames = _make_colored_frames()
        frames[0].save(
            src,
            save_all=True,
            append_images=frames[1:],
            duration=[60, 100, 180],
            loop=0,
            disposal=2,
        )

        reverse_gif(str(src), str(dst))

        with Image.open(dst) as result:
            self.assertEqual(result.format, "GIF")
            self.assertEqual(result.n_frames, 3)
            self.assertEqual(result.info.get("loop"), 0)

            actual_colors = []
            actual_durations = []
            for idx in range(result.n_frames):
                result.seek(idx)
                actual_colors.append(result.convert("RGB").getpixel((16, 16)))
                actual_durations.append(result.info.get("duration"))

        self.assertEqual(actual_durations, [180, 100, 60])
        # 第0帧应为原末帧(蓝)，末帧应为原首帧(红)
        self.assertGreater(actual_colors[0][2], 200)
        self.assertGreater(actual_colors[1][1], 170)
        self.assertGreater(actual_colors[2][0], 200)

    def test_reverse_constant_duration_gif_uses_gifski_with_reversed_frames(self):
        src = self.root / "const.gif"
        dst = self.root / "const_rev.gif"
        frames = _make_colored_frames()
        frames[0].save(
            src,
            save_all=True,
            append_images=frames[1:],
            duration=[50, 50, 50],
            loop=0,
            disposal=2,
        )

        captured = {}

        def fake_gif_merge(images, duration):
            captured["images"] = images
            captured["duration"] = duration
            return b"GIF89a-reversed-gifski"

        module = types.ModuleType("meme_generator.tools.image_operations")
        module.gif_merge = fake_gif_merge
        packages = {
            "meme_generator": types.ModuleType("meme_generator"),
            "meme_generator.tools": types.ModuleType("meme_generator.tools"),
            "meme_generator.tools.image_operations": module,
        }
        with patch.dict(sys.modules, packages):
            reverse_gif(str(src), str(dst))

        self.assertEqual(dst.read_bytes(), b"GIF89a-reversed-gifski")
        self.assertEqual(len(captured["images"]), 3)
        self.assertAlmostEqual(captured["duration"], 0.05, places=3)

        merged_colors = []
        for raw_png in captured["images"]:
            with Image.open(BytesIO(raw_png)) as f:
                merged_colors.append(f.convert("RGB").getpixel((16, 16)))
        self.assertGreater(merged_colors[0][2], 200)
        self.assertGreater(merged_colors[1][1], 170)
        self.assertGreater(merged_colors[2][0], 200)

    def test_reverse_transparent_apng_without_ghosting(self):
        apng = self.root / "anim.png"
        dst = self.root / "anim_rev.gif"
        xs = (8, 24, 40)
        frames = []
        for x in xs:
            frame = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((x, 8, x + 10, 24), fill=(255, 60, 90, 255))
            frames.append(frame)

        frames[0].save(
            apng,
            save_all=True,
            append_images=frames[1:],
            duration=[41.666666666666664] * 3,
            loop=0,
            disposal=[1, 1, 1],
            blend=[0, 0, 0],
        )

        # 屏蔽可能存在的 gif_merge，实测内置 PNG/APNG 编码链路
        with patch("meme.gif_utils._save_with_meme_generator", return_value=False):
            reverse_gif(str(apng), str(dst))

        with Image.open(dst) as result:
            self.assertEqual(result.format, "GIF")
            self.assertEqual(result.n_frames, 3)
            # 验证第 0 帧仅在原第 3 帧位置 (x=40) 不透明，无原第 1/2 帧残留拖影
            expected_centers = (45, 29, 13)
            for idx, center_x in enumerate(expected_centers):
                result.seek(idx)
                rgba = result.convert("RGBA")
                self.assertGreater(rgba.getpixel((center_x, 16))[3], 200)
                for other_x in expected_centers:
                    if other_x != center_x:
                        self.assertEqual(rgba.getpixel((other_x, 16))[3], 0)

    def test_reverse_static_image_raises_value_error(self):
        static_png = self.root / "static.png"
        dst = self.root / "static_rev.gif"
        Image.new("RGBA", (32, 32), (100, 150, 200, 255)).save(static_png)

        with self.assertRaisesRegex(ValueError, "仅支持动图"):
            reverse_gif(str(static_png), str(dst))
        self.assertFalse(dst.exists())


class ReverseCommandRouterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.data_dir = self.root / "astrbot_data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.plugin_mod, self.comp_mod = _load_plugin_module(self.data_dir)
        self.plugin = self.plugin_mod.PicToolboxPlugin(
            context=None,
            config={"enable_at_avatar": True, "match_mode": False},
        )

        self.gif_path = self.root / "sample.gif"
        frames = _make_colored_frames()
        frames[0].save(
            self.gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=[60, 120, 180],
            loop=0,
            disposal=2,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    async def _run_command(self, event):
        results = []
        with patch.object(self.plugin_mod.asyncio, "ensure_future", side_effect=lambda coro: coro.close()):
            async for item in self.plugin.handle_all_commands(event):
                results.append(item)
        return results

    async def test_quoted_image_with_bare_reverse_triggers_and_returns_image_only(self):
        event = _FakeEvent(
            message_str="倒放 @10001",
            messages=[
                self.comp_mod.Reply(
                    id="9001",
                    chain=[self.comp_mod.Image(file=str(self.gif_path))],
                ),
                self.comp_mod.At(qq="10001"),
                self.comp_mod.Plain("倒放"),
            ],
        )

        results = await self._run_command(event)

        self.assertTrue(event.stopped)
        self.assertEqual(len(results), 1)
        kind, chain = results[0]
        self.assertEqual(kind, "chain")
        self.assertEqual(len(chain), 1)
        self.assertIsInstance(chain[0], self.comp_mod.Image)
        out_path = Path(chain[0].file)
        self.assertTrue(out_path.exists())
        with Image.open(out_path) as out_gif:
            self.assertEqual(out_gif.n_frames, 3)
            out_gif.seek(0)
            self.assertEqual(out_gif.info.get("duration"), 180)
            self.assertGreater(out_gif.convert("RGB").getpixel((16, 16))[2], 200)
        out_path.unlink(missing_ok=True)

    async def test_quoted_image_with_slash_reverse_triggers(self):
        event = _FakeEvent(
            message_str="/倒放",
            messages=[
                self.comp_mod.Reply(
                    id="9002",
                    chain=[self.comp_mod.Image(file=str(self.gif_path))],
                ),
                self.comp_mod.Plain("/倒放"),
            ],
        )

        results = await self._run_command(event)

        self.assertTrue(event.stopped)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "chain")
        Path(results[0][1][0].file).unlink(missing_ok=True)

    async def test_quoted_onebot_mface_with_bare_reverse_resolves_via_get_msg(self):
        class _FakeBot:
            def __init__(self, target_file: str):
                self.target_file = target_file
                self.calls = []

            async def call_action(self, action: str, **kwargs):
                self.calls.append((action, kwargs))
                return {
                    "message": [
                        {
                            "type": "mface",
                            "data": {"file": self.target_file},
                        }
                    ]
                }

        bot = _FakeBot(self.gif_path.resolve().as_uri())
        event = _FakeEvent(
            message_str="倒放",
            messages=[
                self.comp_mod.Reply(id="12345", chain=[]),
                self.comp_mod.Plain("倒放"),
            ],
            bot=bot,
        )

        results = await self._run_command(event)

        self.assertEqual(bot.calls, [("get_msg", {"message_id": 12345})])
        self.assertTrue(event.stopped)
        self.assertEqual(len(results), 1)
        out_path = Path(results[0][1][0].file)
        with Image.open(out_path) as out_gif:
            self.assertEqual(out_gif.n_frames, 3)
            out_gif.seek(0)
            self.assertEqual(out_gif.info.get("duration"), 180)
        out_path.unlink(missing_ok=True)

    async def test_plain_reverse_without_media_or_quote_is_ignored(self):
        event = _FakeEvent(
            message_str="倒放",
            messages=[self.comp_mod.Plain("倒放")],
        )

        results = await self._run_command(event)

        self.assertFalse(event.stopped)
        self.assertEqual(results, [])

    async def test_direct_image_with_slash_reverse_triggers(self):
        event = _FakeEvent(
            message_str="/倒放",
            messages=[
                self.comp_mod.Plain("/倒放"),
                self.comp_mod.Image(file=str(self.gif_path)),
            ],
        )

        results = await self._run_command(event)

        self.assertTrue(event.stopped)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "chain")
        Path(results[0][1][0].file).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
