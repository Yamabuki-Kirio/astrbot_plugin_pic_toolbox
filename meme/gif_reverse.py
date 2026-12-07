"""动图倒放模块：支持 GIF 与动态 APNG 帧序反转"""

import numpy as np
from PIL import Image
from .gif_utils import unfold_frames, save_rgba_gif

_PALETTE_SAMPLE_MAX_SIDE = 96


def _pad_palette(palette: list[int]) -> list[int]:
    """将调色板规范化为 768 字节，缺失槽位用首色填充以避免误命中保留透明索引。"""
    padded = list(palette)[:768]
    fill = padded[:3] if len(padded) >= 3 else [0, 0, 0]
    while len(padded) < 768:
        padded.extend(fill)
    return padded[:768]


def _downsampled_rgba_and_mask(frame: Image.Image) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    rgba = frame.convert("RGBA")
    if max(rgba.size) > _PALETTE_SAMPLE_MAX_SIDE:
        rgba = rgba.copy()
        rgba.thumbnail((_PALETTE_SAMPLE_MAX_SIDE, _PALETTE_SAMPLE_MAX_SIDE), Image.Resampling.NEAREST)
    arr = np.asarray(rgba, dtype=np.uint8)
    mask = arr[..., 3] >= 128
    return rgba, arr, mask


def _palette_fits_all_frames(
    src_palette: list[int] | None,
    src_trans,
    frames: list[Image.Image],
    has_alpha: bool,
) -> bool:
    """判断原图 Frame 0 调色板是否足以无损覆盖所有帧，区分全局调色板与逐帧局部调色板。"""
    if not src_palette:
        return False
    if has_alpha and (not isinstance(src_trans, int) or not 0 <= src_trans <= 255):
        return False

    tpl = Image.new("P", (1, 1))
    tpl.putpalette(_pad_palette(src_palette))
    for frame in frames:
        rgba, arr, mask = _downsampled_rgba_and_mask(frame)
        if not mask.any():
            continue
        mapped = np.asarray(
            rgba.convert("RGB").quantize(palette=tpl, dither=Image.Dither.NONE).convert("RGB"),
            dtype=np.int16,
        )
        max_diff = int(np.abs(arr[..., :3].astype(np.int16) - mapped)[mask].max())
        if max_diff > 8:
            return False
    return True


def _build_shared_palette(frames: list[Image.Image], has_alpha: bool) -> tuple[list[int] | None, int | None]:
    """跨全部帧采样不透明像素生成共享调色板，避免倒放首帧缺色导致其余帧失真。"""
    samples = []
    for frame in frames:
        _, arr, mask = _downsampled_rgba_and_mask(frame)
        if mask.any():
            samples.append(arr[mask][..., :3])
    if not samples:
        return None, None
    pixels = np.concatenate(samples, axis=0)
    if len(pixels) > 65536:
        step = max(1, len(pixels) // 65536)
        pixels = pixels[::step][:65536]

    quantized = Image.fromarray(pixels.reshape(1, -1, 3), mode="RGB").quantize(
        colors=255, method=Image.Quantize.FASTOCTREE
    )
    palette = _pad_palette(list(quantized.getpalette() or [])[:765])
    return palette, (255 if has_alpha else None)


def reverse_gif(input_path: str, output_path: str) -> str:
    """将动图（GIF/APNG）按完整帧展开后倒序保存为 GIF。"""
    with Image.open(input_path) as gif:
        src_palette = gif.getpalette()
        src_trans = gif.info.get("transparency")
        loop = gif.info.get("loop", 0)
        frames, durations = unfold_frames(gif)

    if len(frames) <= 1:
        raise ValueError("仅支持动图（GIF/APNG）倒放")

    reversed_frames = list(reversed(frames))
    reversed_durations = list(reversed(durations))
    has_alpha = any(
        (np.asarray(f.convert("RGBA"), dtype=np.uint8)[..., 3] < 128).any()
        for f in reversed_frames
    )
    if _palette_fits_all_frames(src_palette, src_trans, reversed_frames, has_alpha):
        target_palette, target_trans = src_palette, src_trans
    else:
        target_palette, target_trans = _build_shared_palette(reversed_frames, has_alpha)

    save_rgba_gif(
        reversed_frames,
        reversed_durations,
        output_path,
        loop=loop,
        source_palette=target_palette,
        source_trans_idx=target_trans,
    )
    return output_path
