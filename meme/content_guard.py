"""纯 CPU 图片黑名单拦截引擎：SHA-256 + dHash + DINOv2-small ONNX。"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

import numpy as np
from PIL import Image, ImageOps

try:
    from astrbot.api import logger
except Exception:  # pragma: no cover - 独立单元测试回退
    import logging

    logger = logging.getLogger("pic_toolbox.content_guard")

_BEIJING_TZ = timezone(timedelta(hours=8))
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_RULE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")
_REF_ID_RE = re.compile(r"^[a-f0-9]{16}$")
_FORMAT_EXT = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
}

ALLOW_SCOPE = "allow"
DEFAULT_THRESHOLD = 0.68
DEFAULT_ALLOW_MARGIN = 0.05
DEFAULT_DHASH_MAX_DIST = 4
MAX_REF_BYTES = 15 * 1024 * 1024
MAX_REFS_PER_SCOPE = 200
MAX_SAMPLED_FRAMES = 8
CACHE_VERSION = "dinov2s-cls224-v2"
RECENT_LOG_LIMIT = 30

MIRROR_COMMAND_LABELS = {"对称", "左对称", "右对称", "上对称", "下对称"}


@dataclass
class GuardRule:
    id: str
    name: str
    reply: str
    ban_seconds: int | None = None
    threshold: float | None = None
    enabled: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuardResult:
    blocked: bool
    rule_id: str = ""
    rule_name: str = ""
    reply: str = ""
    ban_seconds: int | None = None
    score: float = 0.0
    threshold: float = DEFAULT_THRESHOLD
    allow_score: float = 0.0
    matched_ref: str = ""
    match_type: str = "none"
    scores_by_rule: dict[str, dict] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    model_ready: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _encode_vec(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _decode_vec(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=np.float32).copy()


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def _image_to_rgb(im: Image.Image) -> Image.Image:
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return im.convert("RGB")


def sample_image_frames(source: str | Path | bytes, max_frames: int = MAX_SAMPLED_FRAMES) -> list[Image.Image]:
    """抽取静态图或动图（GIF/APNG/WebP）的代表帧，统一转为白底 RGB。"""
    max_frames = max(1, int(max_frames))
    opener = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with Image.open(opener) as im:
        is_animated = bool(getattr(im, "is_animated", False))
        n_frames = int(getattr(im, "n_frames", 1) or 1)
        if not is_animated or n_frames <= 1:
            fixed = ImageOps.exif_transpose(im)
            return [_image_to_rgb(fixed)]

        if n_frames <= max_frames:
            target_indices = set(range(n_frames))
        elif max_frames == 1:
            target_indices = {0}
        else:
            target_indices = {round(i * (n_frames - 1) / (max_frames - 1)) for i in range(max_frames)}

        # 顺序逐帧 seek 并转为完整 RGBA 再合成到白底，避免跳帧读取 GIF 增量帧导致残影或空白帧。
        frames: list[Image.Image] = []
        last_needed = max(target_indices)
        for idx in range(last_needed + 1):
            im.seek(idx)
            frame_rgba = im.convert("RGBA")
            if idx in target_indices:
                canvas = Image.new("RGBA", frame_rgba.size, (255, 255, 255, 255))
                canvas.alpha_composite(frame_rgba)
                frames.append(ImageOps.exif_transpose(canvas.convert("RGB")))
        return frames


def compute_dhash(im: Image.Image, hash_size: int = 8) -> tuple[int, bool]:
    """计算 64-bit dHash。返回 (hash_int, is_informative)。"""
    gray = im.convert("L").resize((hash_size + 1, hash_size), Image.BICUBIC)
    arr = np.asarray(gray, dtype=np.float32)
    informative = float(np.std(arr)) >= 4.0
    diff = arr[:, 1:] > arr[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value, informative


def hamming_distance(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def preprocess_dinov2(im: Image.Image, size: int = 224) -> np.ndarray:
    """直接缩放至 224x224 并执行 ImageNet 标准化，保持与实测基准一致。"""
    resized = im.convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def default_rules() -> list[GuardRule]:
    return [
        GuardRule(id="xiongmiao", name="熊喵喵", reply="禁止熊喵喵"),
        GuardRule(id="shushu", name="鼠鼠", reply="禁止鼠鼠"),
    ]


def _clamp_threshold(value, default: float = DEFAULT_THRESHOLD) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.30, min(0.98, round(num, 4)))


def _clamp_optional_threshold(value) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return _clamp_threshold(value, DEFAULT_THRESHOLD)


def _clamp_optional_ban(value) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    if isinstance(value, bool):
        return None
    try:
        num = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    return max(0, min(2592000, num))


class ContentGuard:
    """管理参考图库、特征缓存与纯 CPU 相似度拦截。"""

    def __init__(
        self,
        data_root: str | Path,
        *,
        model_path: str | Path = "",
        default_threshold: float = DEFAULT_THRESHOLD,
        allow_margin: float = DEFAULT_ALLOW_MARGIN,
        dhash_max_dist: int = DEFAULT_DHASH_MAX_DIST,
        embedder=None,
    ):
        self.data_root = Path(data_root)
        self.guard_dir = self.data_root / "content_guard"
        self.refs_dir = self.guard_dir / "refs"
        self.allow_dir = self.guard_dir / ALLOW_SCOPE
        self.rules_path = self.guard_dir / "rules.json"
        self.cache_path = self.guard_dir / "embeddings_cache.json"
        self.configured_model_path = str(model_path or "").strip()
        self.default_threshold = _clamp_threshold(default_threshold, DEFAULT_THRESHOLD)
        self.allow_margin = max(0.0, min(0.50, float(allow_margin)))
        self.dhash_max_dist = max(0, min(16, int(dhash_max_dist)))
        self._custom_embedder = embedder

        self._lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self._session = None
        self._session_path: str = ""
        self._session_input_name: str = ""
        self._model_warned = False
        self._model_error = ""
        self._rules: list[GuardRule] = []
        self._cache: dict[str, dict] = {}
        self._rules_mtime_ns: int = -1
        self._cache_mtime_ns: int = -1
        self._recent: deque[dict] = deque(maxlen=RECENT_LOG_LIMIT)

        self.refs_dir.mkdir(parents=True, exist_ok=True)
        self.allow_dir.mkdir(parents=True, exist_ok=True)
        self._load_rules_locked()
        self._load_cache_locked()

    @staticmethod
    def _file_mtime_ns(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return -1

    def _reload_if_changed_locked(self) -> None:
        rules_mtime = self._file_mtime_ns(self.rules_path)
        if rules_mtime != self._rules_mtime_ns:
            self._load_rules_locked()
        cache_mtime = self._file_mtime_ns(self.cache_path)
        if cache_mtime != self._cache_mtime_ns:
            self._load_cache_locked()

    # ── 配置与状态 ───────────────────────────────────

    def update_defaults(
        self,
        *,
        default_threshold: float | None = None,
        allow_margin: float | None = None,
        model_path: str | None = None,
    ) -> None:
        with self._lock:
            if default_threshold is not None:
                self.default_threshold = _clamp_threshold(default_threshold, self.default_threshold)
            if allow_margin is not None:
                try:
                    self.allow_margin = max(0.0, min(0.50, float(allow_margin)))
                except (TypeError, ValueError):
                    pass
            if model_path is not None:
                next_path = str(model_path or "").strip()
                if next_path != self.configured_model_path:
                    self.configured_model_path = next_path
                    self._session = None
                    self._session_path = ""
                    self._model_warned = False
                    self._model_error = ""

    def _load_rules_locked(self) -> None:
        if not self.rules_path.exists():
            self._rules = default_rules()
            self._save_rules_locked()
            return
        try:
            raw = json.loads(self.rules_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"[pic_toolbox] 读取 rules.json 失败，使用默认规则: {exc}")
            self._rules = default_rules()
            return
        raw_rules = raw.get("rules", []) if isinstance(raw, dict) else []
        loaded: list[GuardRule] = []
        seen: set[str] = set()
        for item in raw_rules:
            if not isinstance(item, dict):
                continue
            rid = str(item.get("id") or "").strip()
            name = str(item.get("name") or "").strip()
            if not rid or rid == ALLOW_SCOPE or not _RULE_ID_RE.match(rid) or rid in seen or not name:
                continue
            seen.add(rid)
            reply = str(item.get("reply") or f"禁止{name}").strip() or f"禁止{name}"
            loaded.append(
                GuardRule(
                    id=rid,
                    name=name[:40],
                    reply=reply[:200],
                    ban_seconds=_clamp_optional_ban(item.get("ban_seconds")),
                    threshold=_clamp_optional_threshold(item.get("threshold")),
                    enabled=bool(item.get("enabled", True)),
                )
            )
        self._rules = loaded
        self._rules_mtime_ns = self._file_mtime_ns(self.rules_path)
        for rule in self._rules:
            (self.refs_dir / rule.id).mkdir(parents=True, exist_ok=True)

    def _save_rules_locked(self) -> None:
        _write_json_atomic(
            self.rules_path,
            {"version": 1, "rules": [rule.to_dict() for rule in self._rules]},
        )
        self._rules_mtime_ns = self._file_mtime_ns(self.rules_path)
        for rule in self._rules:
            (self.refs_dir / rule.id).mkdir(parents=True, exist_ok=True)

    def _load_cache_locked(self) -> None:
        if not self.cache_path.exists():
            self._cache = {}
            self._cache_mtime_ns = -1
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            self._cache = {}
            self._cache_mtime_ns = self._file_mtime_ns(self.cache_path)
            return
        if not isinstance(raw, dict) or raw.get("version") != CACHE_VERSION:
            self._cache = {}
            self._cache_mtime_ns = self._file_mtime_ns(self.cache_path)
            return
        entries = raw.get("entries")
        self._cache = entries if isinstance(entries, dict) else {}
        self._cache_mtime_ns = self._file_mtime_ns(self.cache_path)

    def _save_cache_locked(self) -> None:
        _write_json_atomic(self.cache_path, {"version": CACHE_VERSION, "entries": self._cache})
        self._cache_mtime_ns = self._file_mtime_ns(self.cache_path)

    def _resolve_model_path(self) -> Path | None:
        candidates: list[Path] = []
        if self.configured_model_path:
            candidates.append(Path(self.configured_model_path))
        model_dir = self.data_root / "models" / "dinov2-small"
        candidates.extend([model_dir / "model_int8.onnx", model_dir / "model.onnx"])
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def model_status(self) -> dict:
        if self._custom_embedder is not None:
            return {"ready": True, "engine": "custom", "path": "custom", "size_mb": 0.0, "error": ""}
        path = self._resolve_model_path()
        if path is None:
            return {
                "ready": False,
                "engine": "dhash_only",
                "path": "",
                "size_mb": 0.0,
                "error": self._model_error or "未找到 DINOv2-small ONNX 模型文件",
            }
        try:
            import onnxruntime  # noqa: F401
        except Exception as exc:
            return {
                "ready": False,
                "engine": "dhash_only",
                "path": str(path),
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                "error": f"缺少 onnxruntime: {exc}",
            }
        return {
            "ready": True,
            "engine": "dinov2-small-onnx",
            "path": str(path),
            "name": path.name,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "error": self._model_error,
        }

    def _ensure_session(self) -> bool:
        if self._custom_embedder is not None:
            return True
        path = self._resolve_model_path()
        if path is None:
            if not self._model_warned:
                self._model_warned = True
                logger.warning(
                    "[pic_toolbox] 未找到 DINOv2-small ONNX 模型，当前仅启用 SHA-256 / dHash 匹配。"
                    "请放置 model_int8.onnx 或 model.onnx 到 plugin_data/pic_toolbox/models/dinov2-small/"
                )
            return False
        path_str = str(path)
        with self._lock:
            if self._session is not None and self._session_path == path_str:
                return True
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session = ort.InferenceSession(path_str, opts, providers=["CPUExecutionProvider"])
                self._session = session
                self._session_path = path_str
                self._session_input_name = session.get_inputs()[0].name
                self._model_error = ""
                logger.info(f"[pic_toolbox] 已加载图片拦截模型: {path.name}")
                return True
            except Exception as exc:
                self._model_error = str(exc)
                if not self._model_warned:
                    self._model_warned = True
                    logger.warning(f"[pic_toolbox] 加载 ONNX 模型失败，回退到 dHash 模式: {exc}")
                return False

    def _embed_frame(self, frame: Image.Image) -> np.ndarray | None:
        if self._custom_embedder is not None:
            vec = self._custom_embedder(frame)
            return None if vec is None else _normalize_vec(vec)
        if not self._ensure_session():
            return None
        tensor = preprocess_dinov2(frame)
        with self._infer_lock:
            outputs = self._session.run(None, {self._session_input_name: tensor})
        first = outputs[0]
        cls_vec = first[0, 0] if first.ndim == 3 else first[0]
        return _normalize_vec(cls_vec)

    # ── 分类与参考图管理 ──────────────────────────────

    def _scope_dir(self, scope: str) -> Path:
        scope = str(scope or "").strip()
        if scope == ALLOW_SCOPE:
            self.allow_dir.mkdir(parents=True, exist_ok=True)
            return self.allow_dir
        if not _RULE_ID_RE.match(scope):
            raise ValueError("分类 ID 格式不合法")
        with self._lock:
            if not any(rule.id == scope for rule in self._rules):
                raise ValueError(f"未找到分类: {scope}")
        target = self.refs_dir / scope
        target.mkdir(parents=True, exist_ok=True)
        return target

    def get_rule(self, rule_id_or_name: str) -> GuardRule | None:
        key = str(rule_id_or_name or "").strip()
        if not key:
            return None
        with self._lock:
            self._reload_if_changed_locked()
            for rule in self._rules:
                if rule.id == key or rule.name == key:
                    return rule
        return None

    def upsert_rule(
        self,
        *,
        name: str,
        reply: str = "",
        rule_id: str = "",
        ban_seconds=None,
        threshold=None,
        enabled: bool = True,
    ) -> GuardRule:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("分类名称不能为空")
        if len(clean_name) > 40:
            raise ValueError("分类名称过长（最多 40 字）")
        clean_reply = str(reply or f"禁止{clean_name}").strip() or f"禁止{clean_name}"
        if len(clean_reply) > 200:
            raise ValueError("拦截文案过长（最多 200 字）")

        with self._lock:
            target_id = str(rule_id or "").strip()
            existing = None
            if target_id:
                if target_id == ALLOW_SCOPE or not _RULE_ID_RE.match(target_id):
                    raise ValueError("分类 ID 仅支持字母、数字、下划线和短横线")
                existing = next((r for r in self._rules if r.id == target_id), None)
            else:
                existing = next((r for r in self._rules if r.name == clean_name), None)

            if existing is not None:
                existing.name = clean_name
                existing.reply = clean_reply
                existing.ban_seconds = _clamp_optional_ban(ban_seconds)
                existing.threshold = _clamp_optional_threshold(threshold)
                existing.enabled = bool(enabled)
                self._save_rules_locked()
                return GuardRule(**existing.to_dict())

            new_id = target_id or f"rule_{uuid.uuid4().hex[:8]}"
            rule = GuardRule(
                id=new_id,
                name=clean_name,
                reply=clean_reply,
                ban_seconds=_clamp_optional_ban(ban_seconds),
                threshold=_clamp_optional_threshold(threshold),
                enabled=bool(enabled),
            )
            self._rules.append(rule)
            self._save_rules_locked()
            return GuardRule(**rule.to_dict())

    def delete_rule(self, rule_id: str, *, remove_files: bool = True) -> bool:
        rid = str(rule_id or "").strip()
        with self._lock:
            idx = next((i for i, r in enumerate(self._rules) if r.id == rid), None)
            if idx is None:
                return False
            self._rules.pop(idx)
            self._save_rules_locked()
            prefix = f"{rid}/"
            for key in [k for k in self._cache if k.startswith(prefix)]:
                self._cache.pop(key, None)
            self._save_cache_locked()

        if remove_files and _RULE_ID_RE.match(rid):
            folder = (self.refs_dir / rid).resolve()
            if folder.parent == self.refs_dir.resolve() and folder.is_dir():
                for child in folder.iterdir():
                    if child.is_file():
                        try:
                            child.unlink()
                        except OSError:
                            pass
                try:
                    folder.rmdir()
                except OSError:
                    pass
        return True

    def _list_scope_files(self, scope: str) -> list[Path]:
        folder = self._scope_dir(scope)
        files = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in _ALLOWED_EXTS
        ]
        files.sort(key=lambda p: p.name)
        return files

    def _ensure_ref_entry(self, scope: str, path: Path) -> tuple[str, dict]:
        cache_key = f"{scope}/{path.name}"
        stat = path.stat()
        mtime = int(stat.st_mtime)
        size = int(stat.st_size)

        with self._lock:
            cached = self._cache.get(cache_key)
            if (
                isinstance(cached, dict)
                and cached.get("mtime") == mtime
                and cached.get("size") == size
                and cached.get("sha256")
                and isinstance(cached.get("dhashes"), list)
            ):
                need_embed = not cached.get("vectors") and (
                    self._custom_embedder is not None or self._resolve_model_path() is not None
                )
                if not need_embed:
                    return cache_key, cached

        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        frames = sample_image_frames(raw, MAX_SAMPLED_FRAMES)
        dhashes: list[list] = []
        vectors: list[str] = []
        for frame in frames:
            dh, informative = compute_dhash(frame)
            dhashes.append([f"{dh:016x}", bool(informative)])
            vec = self._embed_frame(frame)
            if vec is not None:
                vectors.append(_encode_vec(vec))

        entry = {
            "scope": scope,
            "file": path.name,
            "id": path.stem,
            "mtime": mtime,
            "size": size,
            "sha256": sha,
            "dhashes": dhashes,
            "vectors": vectors,
        }
        with self._lock:
            self._cache[cache_key] = entry
        return cache_key, entry

    def add_ref(self, scope: str, raw_bytes: bytes, filename: str = "image.png") -> dict:
        if not raw_bytes:
            raise ValueError("图片内容为空")
        if len(raw_bytes) > MAX_REF_BYTES:
            raise ValueError("单张参考图不能超过 15 MB")

        folder = self._scope_dir(scope)
        existing_files = self._list_scope_files(scope)

        # 验证图片合法性并推断真实格式扩展名
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                fmt = (im.format or "").upper()
                im.verify()
        except Exception as exc:
            raise ValueError(f"无效的图片文件: {exc}") from exc

        ext = _FORMAT_EXT.get(fmt)
        if not ext:
            suffix = Path(filename or "").suffix.lower()
            ext = suffix if suffix in _ALLOWED_EXTS else ".png"

        sha = hashlib.sha256(raw_bytes).hexdigest()
        ref_id = sha[:16]
        # 按内容去重
        for existing in existing_files:
            if existing.stem == ref_id:
                _, entry = self._ensure_ref_entry(scope, existing)
                with self._lock:
                    self._save_cache_locked()
                return {
                    "id": existing.stem,
                    "scope": scope,
                    "file": existing.name,
                    "size": len(raw_bytes),
                    "duplicate": True,
                    "embedded": bool(entry.get("vectors")),
                }

        if len(existing_files) >= MAX_REFS_PER_SCOPE:
            raise ValueError(f"单个分类最多保存 {MAX_REFS_PER_SCOPE} 张参考图")

        dest = folder / f"{ref_id}{ext}"
        dest.write_bytes(raw_bytes)
        _, entry = self._ensure_ref_entry(scope, dest)
        with self._lock:
            self._save_cache_locked()
        return {
            "id": ref_id,
            "scope": scope,
            "file": dest.name,
            "size": len(raw_bytes),
            "duplicate": False,
            "embedded": bool(entry.get("vectors")),
        }

    def delete_ref(self, scope: str, ref_id: str) -> bool:
        rid = str(ref_id or "").strip().lower()
        if not _REF_ID_RE.match(rid):
            # 兼容用户从文件夹直接丢入的文件名
            safe_name = Path(str(ref_id or "")).name
            folder = self._scope_dir(scope)
            target = (folder / safe_name).resolve()
            if target.parent != folder.resolve() or not target.is_file():
                return False
            targets = [target]
        else:
            folder = self._scope_dir(scope)
            targets = [
                p for p in folder.iterdir()
                if p.is_file() and p.stem == rid and p.suffix.lower() in _ALLOWED_EXTS
            ]
        if not targets:
            return False
        for target in targets:
            try:
                target.unlink()
            except OSError:
                pass
            with self._lock:
                self._cache.pop(f"{scope}/{target.name}", None)
        with self._lock:
            self._save_cache_locked()
        return True

    def get_ref_path(self, scope: str, ref_id: str) -> Path | None:
        folder = self._scope_dir(scope).resolve()
        raw = str(ref_id or "").strip()
        if _REF_ID_RE.match(raw.lower()):
            for path in folder.iterdir():
                if path.is_file() and path.stem == raw.lower() and path.suffix.lower() in _ALLOWED_EXTS:
                    return path
            return None
        safe_name = Path(raw).name
        if not safe_name:
            return None
        candidate = (folder / safe_name).resolve()
        if candidate.parent == folder and candidate.is_file() and candidate.suffix.lower() in _ALLOWED_EXTS:
            return candidate
        return None

    def make_thumbnail_data_url(self, scope: str, ref_id: str, max_side: int = 220) -> str:
        path = self.get_ref_path(scope, ref_id)
        if path is None:
            raise FileNotFoundError("参考图不存在")
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            thumb = _image_to_rgb(im)
            thumb.thumbnail((max_side, max_side), Image.LANCZOS)
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=82, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    # ── 检测核心 ─────────────────────────────────────

    def _collect_entries(self) -> tuple[dict[str, list[dict]], list[dict], bool]:
        cache_dirty = False
        with self._lock:
            self._reload_if_changed_locked()
            rules = [GuardRule(**r.to_dict()) for r in self._rules]
            active_keys: set[str] = set()

        by_rule: dict[str, list[dict]] = {}
        for rule in rules:
            files = self._list_scope_files(rule.id)
            items: list[dict] = []
            for path in files:
                key = f"{rule.id}/{path.name}"
                active_keys.add(key)
                before = self._cache.get(key)
                _, entry = self._ensure_ref_entry(rule.id, path)
                if entry is not before:
                    cache_dirty = True
                items.append(entry)
            by_rule[rule.id] = items

        allow_items: list[dict] = []
        for path in self._list_scope_files(ALLOW_SCOPE):
            key = f"{ALLOW_SCOPE}/{path.name}"
            active_keys.add(key)
            before = self._cache.get(key)
            _, entry = self._ensure_ref_entry(ALLOW_SCOPE, path)
            if entry is not before:
                cache_dirty = True
            allow_items.append(entry)

        with self._lock:
            stale = [k for k in self._cache if k not in active_keys]
            if stale:
                for key in stale:
                    self._cache.pop(key, None)
                cache_dirty = True
            if cache_dirty:
                self._save_cache_locked()

        return by_rule, allow_items, cache_dirty

    def check_image(
        self,
        image_path: str | Path,
        cmd_label: str = "",
        *,
        record_log: bool = False,
    ) -> GuardResult:
        t0 = time.perf_counter()
        path = Path(image_path)
        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()

        with self._lock:
            self._reload_if_changed_locked()
            rules = [GuardRule(**r.to_dict()) for r in self._rules]
            default_threshold = self.default_threshold
            margin = self.allow_margin

        enabled_rules = [r for r in rules if r.enabled]
        if not enabled_rules:
            return GuardResult(blocked=False, elapsed_ms=round((time.perf_counter() - t0) * 1000, 1))

        by_rule, allow_items, _ = self._collect_entries()
        has_any_ref = any(by_rule.get(r.id) for r in enabled_rules)
        if not has_any_ref:
            return GuardResult(
                blocked=False,
                model_ready=self.model_status()["ready"],
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
                reason="no_refs",
            )

        # 1. 白名单精确哈希优先放行
        for item in allow_items:
            if item.get("sha256") == sha:
                result = GuardResult(
                    blocked=False,
                    allow_score=1.0,
                    matched_ref=item.get("id", ""),
                    match_type="allow_sha256",
                    model_ready=self.model_status()["ready"],
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
                    reason="allow_exact",
                )
                if record_log:
                    self.record_check(cmd_label, result, banned=False, ban_reason="")
                return result

        # 2. 黑名单精确哈希秒拦
        for rule in enabled_rules:
            eff_th = rule.threshold if rule.threshold is not None else default_threshold
            for item in by_rule.get(rule.id, []):
                if item.get("sha256") == sha:
                    scores = {
                        r.id: {
                            "name": r.name,
                            "score": 1.0 if r.id == rule.id else 0.0,
                            "threshold": r.threshold if r.threshold is not None else default_threshold,
                            "ref_id": item.get("id", "") if r.id == rule.id else "",
                            "count": len(by_rule.get(r.id, [])),
                        }
                        for r in rules
                    }
                    result = GuardResult(
                        blocked=True,
                        rule_id=rule.id,
                        rule_name=rule.name,
                        reply=rule.reply,
                        ban_seconds=rule.ban_seconds,
                        score=1.0,
                        threshold=eff_th,
                        matched_ref=item.get("id", ""),
                        match_type="sha256",
                        scores_by_rule=scores,
                        model_ready=self.model_status()["ready"],
                        elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
                        reason="sha256_hit",
                    )
                    if record_log:
                        self.record_check(cmd_label, result, banned=False, ban_reason="")
                    return result

        # 3. 抽帧计算 dHash 与 DINOv2-small 向量
        frames = sample_image_frames(raw_bytes, MAX_SAMPLED_FRAMES)
        frame_dhashes = [compute_dhash(frame) for frame in frames]
        frame_vecs: list[np.ndarray] = []
        for frame in frames:
            vec = self._embed_frame(frame)
            if vec is not None:
                frame_vecs.append(vec)
        model_ready = bool(frame_vecs)

        def _best_dhash_score(items: list[dict]) -> tuple[float, str, int]:
            best_score = 0.0
            best_ref = ""
            best_dist = 65
            for dh, informative in frame_dhashes:
                if not informative:
                    continue
                for item in items:
                    for ref_hex, ref_ok in item.get("dhashes", []):
                        if not ref_ok:
                            continue
                        dist = hamming_distance(dh, int(ref_hex, 16))
                        if dist < best_dist:
                            best_dist = dist
                            best_score = max(0.0, 1.0 - dist / 64.0)
                            best_ref = item.get("id", "")
            return best_score, best_ref, best_dist

        def _best_vec_score(items: list[dict]) -> tuple[float, str]:
            if not frame_vecs:
                return 0.0, ""
            q_mat = np.stack(frame_vecs, axis=0)
            best_score = -1.0
            best_ref = ""
            for item in items:
                raw_vecs = item.get("vectors") or []
                if not raw_vecs:
                    continue
                for encoded in raw_vecs:
                    ref_vec = _decode_vec(encoded)
                    if ref_vec.shape[0] != q_mat.shape[1]:
                        continue
                    score = float(np.max(q_mat @ ref_vec))
                    if score > best_score:
                        best_score = score
                        best_ref = item.get("id", "")
            return (0.0 if best_score < 0 else best_score), best_ref

        allow_dhash_score, _, allow_dhash_dist = _best_dhash_score(allow_items)
        allow_vec_score, _ = _best_vec_score(allow_items)
        allow_score = allow_vec_score if model_ready else allow_dhash_score

        if allow_dhash_dist <= self.dhash_max_dist and allow_dhash_dist <= 2:
            result = GuardResult(
                blocked=False,
                allow_score=round(allow_dhash_score, 4),
                match_type="allow_dhash",
                model_ready=model_ready,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
                reason="allow_dhash",
            )
            if record_log:
                self.record_check(cmd_label, result, banned=False, ban_reason="")
            return result

        scores_by_rule: dict[str, dict] = {}
        best_rule: GuardRule | None = None
        best_score = -1.0
        best_ref = ""
        best_type = "none"
        best_threshold = default_threshold

        for rule in rules:
            items = by_rule.get(rule.id, [])
            eff_th = rule.threshold if rule.threshold is not None else default_threshold
            d_score, d_ref, d_dist = _best_dhash_score(items)
            v_score, v_ref = _best_vec_score(items)
            if d_dist <= self.dhash_max_dist and d_score >= v_score:
                r_score, r_ref, r_type = d_score, d_ref, "dhash"
            elif model_ready:
                r_score, r_ref, r_type = v_score, v_ref, "dinov2"
            else:
                r_score, r_ref, r_type = d_score, d_ref, "dhash"

            scores_by_rule[rule.id] = {
                "name": rule.name,
                "score": round(r_score, 4),
                "threshold": eff_th,
                "ref_id": r_ref,
                "match_type": r_type,
                "enabled": rule.enabled,
                "count": len(items),
            }
            if rule.enabled and items and r_score > best_score:
                best_rule = rule
                best_score = r_score
                best_ref = r_ref
                best_type = r_type
                best_threshold = eff_th

        blocked = False
        reason = "below_threshold"
        if best_rule is not None:
            if best_type == "dhash" and best_score >= (1.0 - self.dhash_max_dist / 64.0):
                if allow_items and allow_dhash_dist <= self.dhash_max_dist and allow_dhash_score >= best_score:
                    blocked = False
                    reason = "allow_closer"
                else:
                    blocked = True
                    reason = "dhash_hit"
            elif best_score >= best_threshold:
                if allow_items and (best_score - allow_score) < margin:
                    blocked = False
                    reason = "allow_margin"
                else:
                    blocked = True
                    reason = "dinov2_hit"

        result = GuardResult(
            blocked=blocked,
            rule_id=best_rule.id if blocked and best_rule else "",
            rule_name=best_rule.name if blocked and best_rule else "",
            reply=best_rule.reply if blocked and best_rule else "",
            ban_seconds=best_rule.ban_seconds if blocked and best_rule else None,
            score=round(max(0.0, best_score), 4),
            threshold=best_threshold,
            allow_score=round(allow_score, 4),
            matched_ref=best_ref if blocked else "",
            match_type=best_type if blocked else "none",
            scores_by_rule=scores_by_rule,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
            model_ready=model_ready,
            reason=reason,
        )
        if record_log:
            self.record_check(cmd_label, result, banned=False, ban_reason="")
        return result

    def record_check(self, cmd_label: str, result: GuardResult, *, banned: bool, ban_reason: str) -> None:
        stamp = datetime.now(_BEIJING_TZ).strftime("%m-%d %H:%M:%S")
        entry = {
            "time": stamp,
            "cmd": str(cmd_label or "-")[:20],
            "blocked": bool(result.blocked),
            "rule_name": result.rule_name,
            "score": round(float(result.score), 4),
            "threshold": round(float(result.threshold), 4),
            "allow_score": round(float(result.allow_score), 4),
            "match_type": result.match_type,
            "banned": bool(banned),
            "ban_reason": str(ban_reason or "")[:60],
            "elapsed_ms": round(float(result.elapsed_ms), 1),
        }
        with self._lock:
            self._recent.append(entry)

    def get_state(self) -> dict:
        with self._lock:
            self._reload_if_changed_locked()
            rules = [GuardRule(**r.to_dict()) for r in self._rules]
            recent = list(reversed(self._recent))
        rule_docs = []
        for rule in rules:
            files = self._list_scope_files(rule.id)
            rule_docs.append({
                **rule.to_dict(),
                "refs": [
                    {
                        "id": p.stem,
                        "file": p.name,
                        "size": p.stat().st_size,
                    }
                    for p in files
                ],
            })
        allow_files = self._list_scope_files(ALLOW_SCOPE)
        return {
            "model": self.model_status(),
            "rules": rule_docs,
            "allow_refs": [
                {
                    "id": p.stem,
                    "file": p.name,
                    "size": p.stat().st_size,
                }
                for p in allow_files
            ],
            "recent": recent,
        }
