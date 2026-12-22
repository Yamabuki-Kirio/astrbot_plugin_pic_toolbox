"""AstrBot 原生 Views 管理接口：参考图上传、规则管理、阈值调试与拦截记录。"""

from __future__ import annotations

import asyncio
import base64
import os
import tempfile

from astrbot.api import logger
try:
    from astrbot.api.web import request
except Exception:  # pragma: no cover - 独立单元测试回退
    request = None

from .content_guard import ALLOW_SCOPE, MAX_REF_BYTES

PREFIX = "/pic_toolbox"


def _decode_image_b64(raw_b64: object) -> bytes:
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError("缺少图片数据")
    text = raw_b64.strip()
    if "," in text and text.startswith("data:"):
        text = text.split(",", 1)[1]
    if len(text) > int(MAX_REF_BYTES * 1.45):
        raise ValueError("单张图片不能超过 15 MB")
    try:
        data = base64.b64decode(text, validate=True)
    except Exception as exc:
        raise ValueError(f"图片 Base64 解码失败: {exc}") from exc
    if len(data) > MAX_REF_BYTES:
        raise ValueError("单张图片不能超过 15 MB")
    return data


class PicToolboxWebUI:
    def __init__(self, plugin):
        self.plugin = plugin
        self.closed = False
        self.lock = asyncio.Lock()

    def register(self) -> None:
        context = getattr(self.plugin, "context", None)
        register_api = getattr(context, "register_web_api", None)
        if not callable(register_api):
            return
        routes = (
            ("state", self.state, ["GET"]),
            ("thumb", self.thumb, ["GET"]),
            ("settings", self.save_settings, ["POST"]),
            ("rule_upsert", self.rule_upsert, ["POST"]),
            ("rule_delete", self.rule_delete, ["POST"]),
            ("upload", self.upload, ["POST"]),
            ("delete_ref", self.delete_ref, ["POST"]),
            ("test", self.test_image, ["POST"]),
        )
        for path, handler, methods in routes:
            register_api(
                f"{PREFIX}/{path}",
                handler,
                methods,
                "Pic Toolbox image content guard management",
            )

    def authorize(self) -> None:
        username = getattr(request, "username", None)
        if (
            self.closed
            or not isinstance(username, str)
            or not username.strip()
            or username.startswith("api_key:")
        ):
            raise ValueError("请通过 AstrBot 管理面板登录后操作")

    def _document(self) -> dict:
        guard_state = self.plugin._guard.get_state()
        return {
            **guard_state,
            "settings": self.plugin.get_guard_settings(),
        }

    async def state(self):
        try:
            self.authorize()
            return {"status": "ok", "data": self._document()}
        except Exception as exc:
            return {"status": "error", "message": str(exc)[:200] or "读取失败"}

    async def thumb(self):
        try:
            self.authorize()
            scope = str(request.query.get("scope", "") or "").strip()
            ref_id = str(request.query.get("id", "") or "").strip()
            if not scope or not ref_id:
                raise ValueError("缺少 scope 或 id")
            loop = asyncio.get_running_loop()
            data_url = await loop.run_in_executor(
                None, self.plugin._guard.make_thumbnail_data_url, scope, ref_id, 220
            )
            return {"status": "ok", "data": {"data_url": data_url}}
        except FileNotFoundError:
            return {"status": "error", "message": "参考图不存在"}
        except Exception as exc:
            return {"status": "error", "message": str(exc)[:200]}

    async def save_settings(self):
        try:
            self.authorize()
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("请求格式错误")
            async with self.lock:
                self.plugin.apply_guard_settings(body)
            return {
                "status": "ok",
                "data": {**self._document(), "message": "设置已保存并立即生效"},
                "message": "设置已保存并立即生效",
            }
        except Exception as exc:
            return {"status": "error", "message": str(exc)[:200]}

    async def rule_upsert(self):
        try:
            self.authorize()
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("请求格式错误")
            async with self.lock:
                rule = self.plugin._guard.upsert_rule(
                    rule_id=str(body.get("id") or ""),
                    name=str(body.get("name") or ""),
                    reply=str(body.get("reply") or ""),
                    ban_seconds=body.get("ban_seconds"),
                    threshold=body.get("threshold"),
                    enabled=bool(body.get("enabled", True)),
                )
            msg = f"分类「{rule.name}」已保存"
            return {
                "status": "ok",
                "data": {**self._document(), "rule": rule.to_dict(), "message": msg},
                "rule": rule.to_dict(),
                "message": msg,
            }
        except Exception as exc:
            return {"status": "error", "message": str(exc)[:200]}

    async def rule_delete(self):
        try:
            self.authorize()
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("请求格式错误")
            rule_id = str(body.get("id") or "").strip()
            if not rule_id or rule_id == ALLOW_SCOPE:
                raise ValueError("不能删除该分类")
            async with self.lock:
                ok = self.plugin._guard.delete_rule(rule_id, remove_files=True)
            if not ok:
                raise ValueError("分类不存在")
            return {
                "status": "ok",
                "data": {**self._document(), "message": "分类已删除"},
                "message": "分类已删除",
            }
        except Exception as exc:
            return {"status": "error", "message": str(exc)[:200]}

    async def upload(self):
        try:
            self.authorize()
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("请求格式错误")
            scope = str(body.get("scope") or "").strip()
            filename = str(body.get("filename") or "image.png").strip()
            raw_bytes = _decode_image_b64(body.get("data_base64"))
            loop = asyncio.get_running_loop()
            async with self.lock:
                item = await loop.run_in_executor(
                    None, self.plugin._guard.add_ref, scope, raw_bytes, filename
                )
            msg = "该参考图已存在（自动去重）" if item.get("duplicate") else "参考图已上传并完成特征提取"
            return {
                "status": "ok",
                "data": {**self._document(), "item": item, "message": msg},
                "item": item,
                "message": msg,
            }
        except Exception as exc:
            logger.warning(f"[pic_toolbox] 上传参考图失败: {exc}")
            return {"status": "error", "message": str(exc)[:200]}

    async def delete_ref(self):
        try:
            self.authorize()
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("请求格式错误")
            scope = str(body.get("scope") or "").strip()
            ref_id = str(body.get("id") or "").strip()
            async with self.lock:
                ok = self.plugin._guard.delete_ref(scope, ref_id)
            if not ok:
                raise ValueError("参考图不存在")
            return {
                "status": "ok",
                "data": {**self._document(), "message": "参考图已删除"},
                "message": "参考图已删除",
            }
        except Exception as exc:
            return {"status": "error", "message": str(exc)[:200]}

    async def test_image(self):
        try:
            self.authorize()
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("请求格式错误")
            raw_bytes = _decode_image_b64(body.get("data_base64"))
            tmp_path = ""
            try:
                fd, tmp_path = tempfile.mkstemp(prefix="pt_guard_test_", suffix=".bin")
                with os.fdopen(fd, "wb") as fp:
                    fp.write(raw_bytes)
                loop = asyncio.get_running_loop()
                result = await loop.run_in_executor(
                    None, lambda: self.plugin._guard.check_image(tmp_path, "webui_test", record_log=False)
                )
            finally:
                if tmp_path:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
            return {"status": "ok", "data": result.to_dict()}
        except Exception as exc:
            return {"status": "error", "message": str(exc)[:200]}
