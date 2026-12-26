from __future__ import annotations

import argparse
import binascii
import math
import os
import struct
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from typing import Callable, TypeVar

import imagequant
from PIL import Image

import lz77
import lz77_v0
import lzs2

GRID_W = 256
GRID_H = 128
TILE_W = 258
TILE_H = 130

_FRAG_HDR_FMT = "<HHHHHHHHI"
_FRAG_HDR_SIZE = struct.calcsize(_FRAG_HDR_FMT)

_T = TypeVar("_T")


@dataclass(frozen=True)
class _Pic4Spec:
    version: int
    do_swap: bool
    allow_diff_fallback: bool
    align_fragments: bool
    has_pid: bool
    hdr_fmt: str
    entry_fmt: str
    entry_has_size: bool
    entry_size_first: bool
    compress: Callable[[bytes], bytes]
    decompress: Callable[[bytes], bytes]

    @property
    def hdr_size(self) -> int:
        return struct.calcsize(self.hdr_fmt)

    @property
    def entry_size(self) -> int:
        return struct.calcsize(self.entry_fmt)


@dataclass(frozen=True)
class _Pic4Header:
    origin_x: int
    origin_y: int
    canvas_w: int
    canvas_h: int
    hdr_flags: int
    entry_count: int
    pid: int | None


@dataclass(frozen=True)
class _PicTile:
    x: int
    y: int
    w: int
    h: int
    tile_flags: int
    op_verts: int
    tr_verts: int
    offset_x: int
    offset_y: int
    mask_bytes: bytes = b""


@dataclass(frozen=True)
class _PicLayout:
    canvas_w: int
    canvas_h: int
    origin_x: int
    origin_y: int
    left: int
    top: int
    width: int
    height: int
    pid: int | None = None
    hdr_flags: int = 1
    tiles: tuple[_PicTile, ...] = ()


@dataclass(frozen=True)
class _PackedFragment:
    x: int
    y: int
    data: bytes


_PIC4_SPECS: dict[int, _Pic4Spec] = {
    0: _Pic4Spec(
        version=0, do_swap=True, allow_diff_fallback=False, align_fragments=True, has_pid=False,
        hdr_fmt="<IhhHHII", entry_fmt="<HHI", entry_has_size=False, entry_size_first=False,
        compress=lz77_v0.compress, decompress=lz77_v0.decompress,
    ),
    1: _Pic4Spec(
        version=1, do_swap=True, allow_diff_fallback=False, align_fragments=True, has_pid=True,
        hdr_fmt="<IIhhHHIII", entry_fmt="<HHI", entry_has_size=False, entry_size_first=False,
        compress=partial(lz77.compress, offset_bits=12),
        decompress=partial(lz77.decompress, seek_bits=12, backseek_nbyte=2),
    ),
    2: _Pic4Spec(
        version=2, do_swap=False, allow_diff_fallback=True, align_fragments=False, has_pid=True,
        hdr_fmt="<IIhhHHIII", entry_fmt="<HHII", entry_has_size=True, entry_size_first=False,
        compress=partial(lz77.compress, offset_bits=12),
        decompress=partial(lz77.decompress, seek_bits=12, backseek_nbyte=2),
    ),
    3: _Pic4Spec(
        version=3, do_swap=False, allow_diff_fallback=True, align_fragments=False, has_pid=True,
        hdr_fmt="<IIhhHHIII", entry_fmt="<IHHI", entry_has_size=True, entry_size_first=True,
        compress=partial(lz77.compress, offset_bits=12),
        decompress=partial(lz77.decompress, seek_bits=12, backseek_nbyte=2),
    ),
}


def _zero_transparent_rgb(buf: bytearray) -> None:
    for i in range(0, len(buf), 4):
        if buf[i + 3] == 0:
            buf[i] = buf[i + 1] = buf[i + 2] = 0


def _quantize_palette(img: Image.Image, max_colors: int = 256) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    if img.width * img.height > 0 and img.getcolors(maxcolors=max_colors) is None:
        q_indices, q_pal = imagequant.quantize_raw_rgba_bytes(
            img.tobytes(),
            img.width,
            img.height,
            dithering_level=1.0,
            max_colors=max_colors,
        )
        pal = [
            (0, 0, 0, 0) if q_pal[i * 4 + 3] == 0
            else (q_pal[i * 4], q_pal[i * 4 + 1], q_pal[i * 4 + 2], q_pal[i * 4 + 3])
            for i in range(max_colors)
        ]
        return pal, list(q_indices)

    raw = img.tobytes()
    pal_map: dict[tuple[int, int, int, int], int] = {}
    pal: list[tuple[int, int, int, int]] = []
    indices: list[int] = [0] * (img.width * img.height)
    for i in range(img.width * img.height):
        pos = i * 4
        a = raw[pos + 3]
        col = (0, 0, 0, 0) if a == 0 else (raw[pos], raw[pos + 1], raw[pos + 2], a)
        idx = pal_map.get(col)
        if idx is None:
            if len(pal) < max_colors:
                idx = len(pal)
                pal_map[col] = idx
                pal.append(col)
            else:
                idx = 0
        indices[i] = idx

    pal.extend([(0, 0, 0, 0)] * (max_colors - len(pal)))
    return pal, indices


def _detect_pic_format(data: bytes) -> str | int | None:
    if len(data) >= 0x20 and data[:8] == b"PIC2PS2 ":
        return "pic2"
    if len(data) >= 12 and data[:4] == b"PIC4":
        val0, val1 = struct.unpack_from("<II", data, 4)
        ver = val0 if val1 == len(data) else 0
        return ver if ver in _PIC4_SPECS else None
    return None


def _write_output(output_path: str, payload: bytes) -> None:
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(payload)


def _save_image(output_path: str, img: Image.Image) -> None:
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    img.save(output_path)


# ---------------------------------------------------------------------------
# PIC4 pixel block codecs & tiling
# ---------------------------------------------------------------------------


def decode_dict_block(data: bytes, w: int, h: int, flags: int, do_swap: bool = True) -> bytearray | None:
    stride = (w + 3) & ~3
    need = 1024 + stride * h
    if not (flags & 2) or len(data) < need:
        return None

    palette_bytes = data[:1024]
    index_bytes = data[1024:need]
    alpha_bytes = data[need:] if (flags & 1) == 0 and need < len(data) else None
    ri, bi = (2, 0) if do_swap else (0, 2)

    pixels = bytearray(w * h * 4)
    for row in range(h):
        row_off = row * stride
        for col in range(w):
            src_i = row_off + col
            pi = index_bytes[src_i] * 4
            po = (row * w + col) * 4
            a = alpha_bytes[src_i] if alpha_bytes is not None else palette_bytes[pi + 3]
            if a == 0:
                continue
            pixels[po] = palette_bytes[pi + ri]
            pixels[po + 1] = palette_bytes[pi + 1]
            pixels[po + 2] = palette_bytes[pi + bi]
            pixels[po + 3] = a
    return pixels


def decode_diff_block(data: bytes, w: int, h: int) -> bytearray:
    stride = (w * 4 + 0xF) & ~0xF
    row_size = w * 4
    pixels = bytearray(w * h * 4)
    if h > 0:
        pixels[:row_size] = data[:row_size]
        off = stride
        for j in range(1, h):
            prev_start = (j - 1) * row_size
            cur_start = j * row_size
            for i in range(row_size):
                pixels[cur_start + i] = (pixels[prev_start + i] + data[off + i]) & 0xFF
            off += stride
    _zero_transparent_rgb(pixels)
    return pixels


def encode_diff_block(pixels: bytes, w: int, h: int) -> bytes:
    buf = bytearray(pixels)
    _zero_transparent_rgb(buf)
    stride = (w * 4 + 0xF) & ~0xF
    row_size = w * 4
    result = bytearray(stride * h)
    if h > 0:
        result[:row_size] = buf[:row_size]
        off = stride
        for j in range(1, h):
            prev_start = (j - 1) * row_size
            cur_start = j * row_size
            for i in range(row_size):
                result[off + i] = (buf[cur_start + i] - buf[prev_start + i]) & 0xFF
            off += stride
    return bytes(result)


def encode_dict_block(pixels: bytes, w: int, h: int, flags: int, do_swap: bool = True) -> bytes:
    stride = (w + 3) & ~3
    use_inline_alpha = (flags & 1) != 0
    ri, bi = (2, 0) if do_swap else (0, 2)

    palette_map: dict[tuple[int, int, int, int], int] = {}
    palette_order: list[tuple[int, int, int, int]] = []
    index_bytes = bytearray(stride * h)
    alpha_bytes = bytearray(stride * h) if not use_inline_alpha else None

    for row in range(h):
        row_off = row * stride
        for col in range(w):
            pos = (row * w + col) * 4
            a = pixels[pos + 3]
            if alpha_bytes is not None:
                alpha_bytes[row_off + col] = a
            if a == 0:
                if not use_inline_alpha:
                    # Separate alpha channel already stores 0; reuse slot 0 without consuming a palette entry.
                    index_bytes[row_off + col] = 0
                    continue
                color = (0, 0, 0, 0)
            elif use_inline_alpha:
                color = (pixels[pos], pixels[pos + 1], pixels[pos + 2], a)
            else:
                color = (pixels[pos], pixels[pos + 1], pixels[pos + 2], 255)
            idx = palette_map.get(color)
            if idx is None:
                idx = len(palette_order)
                if idx >= 256:
                    raise ValueError("tile has more than 256 colors")
                palette_map[color] = idx
                palette_order.append(color)
            index_bytes[row_off + col] = idx

    palette_order.extend([(0, 0, 0, 0)] * (256 - len(palette_order)))
    palette_bytes = bytearray(1024)
    for i, (r, g, b, a) in enumerate(palette_order):
        palette_bytes[i * 4 + ri] = r
        palette_bytes[i * 4 + 1] = g
        palette_bytes[i * 4 + bi] = b
        palette_bytes[i * 4 + 3] = a

    out = bytes(palette_bytes) + bytes(index_bytes)
    return out + bytes(alpha_bytes) if alpha_bytes is not None else out


def _content_bounds(img: Image.Image) -> tuple[int, int, int, int] | None:
    pixels = img.load()
    w, h = img.size
    x0, y0, x1, y1 = w, h, 0, 0
    found = False
    for y in range(h):
        for x in range(w):
            px = pixels[x, y]
            if px[3] == 0 or all(c == 0 for c in px):
                continue
            x0, y0 = min(x0, x), min(y0, y)
            x1, y1 = max(x1, x), max(y1, y)
            found = True
    return (x0, y0, x1 + 1, y1 + 1) if found else None


def _tile_has_alpha(img: Image.Image, x: int, y: int, w: int, h: int) -> bool:
    pixels = img.load()
    iw, ih = img.size
    for ry in range(y, min(y + h, ih)):
        for rx in range(x, min(x + w, iw)):
            if 0 < pixels[rx, ry][3] < 255:
                return True
    return False


def _make_tile(img: Image.Image, x: int, y: int, w: int, h: int) -> _PicTile:
    tile_flags = 2 if _tile_has_alpha(img, x, y, w, h) else 3
    return _PicTile(x=x, y=y, w=w, h=h, tile_flags=tile_flags, op_verts=0, tr_verts=1, offset_x=0, offset_y=0)


def slice_entries(
    img: Image.Image,
    crop: bool = True,
    canvas_w: int | None = None,
    canvas_h: int | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[_PicTile]:
    w, h = img.size
    cw = w if canvas_w is None else canvas_w
    ch = h if canvas_h is None else canvas_h
    bounds = _content_bounds(img) if crop else None
    content_ratio = ((bounds[2] - bounds[0]) * (bounds[3] - bounds[1])) / (w * h) if bounds else 0.0

    tiles: list[_PicTile] = []
    if bounds and content_ratio <= 0.5:
        x_base = max(0, bounds[0] - 2)
        y_base = max(0, bounds[1] - 2)
        bw_adj = min(w - x_base, bounds[2] - bounds[0] + 4)
        bh_adj = min(h - y_base, bounds[3] - bounds[1] + 4)
        if bw_adj <= TILE_W and bh_adj <= TILE_H:
            return [_make_tile(img, x_base, y_base, bw_adj, bh_adj)]
        for row in range(math.ceil(bh_adj / GRID_H)):
            for col in range(math.ceil(bw_adj / GRID_W)):
                x = x_base + col * GRID_W
                y = y_base + row * GRID_H
                tw = min(TILE_W, x_base + bw_adj - x + 2, w - x)
                th = min(TILE_H, y_base + bh_adj - y + 2, h - y)
                tiles.append(_make_tile(img, x, y, tw, th))
    else:
        pad_x = 2 if offset_x + w == cw else 0
        pad_y = 2 if offset_y + h == ch else 0
        for row in range(math.ceil(h / GRID_H)):
            for col in range(math.ceil(w / GRID_W)):
                x = col * GRID_W
                y = row * GRID_H
                tw = min(TILE_W, w - x + pad_x)
                th = min(TILE_H, h - y + pad_y)
                if tw >= 2 and th >= 2:
                    tiles.append(_make_tile(img, x, y, tw, th))

    return tiles or [_PicTile(0, 0, w, h, tile_flags=3, op_verts=0, tr_verts=1, offset_x=0, offset_y=0)]


def _crop_clamp(img: Image.Image, x: int, y: int, w: int, h: int) -> Image.Image:
    """Crop (x, y, x+w, y+h) from img, replicating nearest edge pixels when out of bounds."""
    iw, ih = img.size
    if x >= 0 and y >= 0 and x + w <= iw and y + h <= ih:
        return img.crop((x, y, x + w, y + h))

    tile = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cx0, cy0 = max(0, x), max(0, y)
    cx1, cy1 = min(iw, x + w), min(ih, y + h)
    if cx0 >= cx1 or cy0 >= cy1:
        return tile

    sub = img.crop((cx0, cy0, cx1, cy1))
    dx, dy = cx0 - x, cy0 - y
    tile.paste(sub, (dx, dy))

    if dx > 0:
        col = sub.crop((0, 0, 1, sub.height))
        for px in range(dx):
            tile.paste(col, (px, dy))
    right_x = dx + sub.width
    if right_x < w:
        col = sub.crop((sub.width - 1, 0, sub.width, sub.height))
        for px in range(right_x, w):
            tile.paste(col, (px, dy))

    if dy > 0:
        row = tile.crop((0, dy, w, dy + 1))
        for py in range(dy):
            tile.paste(row, (0, py))
    bot_y = dy + sub.height
    if bot_y < h:
        row = tile.crop((0, bot_y - 1, w, bot_y))
        for py in range(bot_y, h):
            tile.paste(row, (0, py))
    return tile


# ---------------------------------------------------------------------------
# PIC4 header / entry / fragment helpers
# ---------------------------------------------------------------------------


def _unpack_pic4_header(spec: _Pic4Spec, data: bytes) -> _Pic4Header:
    fields = struct.unpack_from(spec.hdr_fmt, data, 4)
    if spec.version == 0:
        _, origin_x, origin_y, canvas_w, canvas_h, hdr_flags, entry_count = fields
        return _Pic4Header(origin_x, origin_y, canvas_w, canvas_h, hdr_flags, entry_count, None)
    _, _, origin_x, origin_y, canvas_w, canvas_h, hdr_flags, entry_count, pid = fields
    return _Pic4Header(origin_x, origin_y, canvas_w, canvas_h, hdr_flags, entry_count, pid)


def _pack_pic4_header(
    spec: _Pic4Spec,
    file_size: int,
    origin_x: int,
    origin_y: int,
    canvas_w: int,
    canvas_h: int,
    hdr_flags: int,
    count: int,
    pid: int,
) -> bytes:
    if spec.version == 0:
        return struct.pack(spec.hdr_fmt, file_size, origin_x, origin_y, canvas_w, canvas_h, hdr_flags, count)
    return struct.pack(spec.hdr_fmt, spec.version, file_size, origin_x, origin_y, canvas_w, canvas_h, hdr_flags, count, pid)


def _unpack_pic4_entry(spec: _Pic4Spec, data: bytes, off: int) -> tuple[int, int, int, int | None]:
    fields = struct.unpack_from(spec.entry_fmt, data, off)
    if not spec.entry_has_size:
        x, y, offset = fields
        return x, y, offset, None
    if spec.entry_size_first:
        frag_size, x, y, offset = fields
        return x, y, offset, frag_size
    x, y, offset, frag_size = fields
    return x, y, offset, frag_size


def _pack_pic4_entry(spec: _Pic4Spec, x: int, y: int, offset: int, frag_size: int) -> bytes:
    if not spec.entry_has_size:
        return struct.pack(spec.entry_fmt, x, y, offset)
    if spec.entry_size_first:
        return struct.pack(spec.entry_fmt, frag_size, x, y, offset)
    return struct.pack(spec.entry_fmt, x, y, offset, frag_size)


def _parse_pic4(data: bytes, spec: _Pic4Spec) -> tuple[_Pic4Header, list[tuple[int, int, int, int | None]]] | None:
    if len(data) < 4 + spec.hdr_size:
        return None
    hdr = _unpack_pic4_header(spec, data)
    entries: list[tuple[int, int, int, int | None]] = []
    off = 4 + spec.hdr_size
    for _ in range(hdr.entry_count):
        if off + spec.entry_size > len(data):
            break
        entries.append(_unpack_pic4_entry(spec, data, off))
        off += spec.entry_size
    return hdr, entries


def _read_pic4_layout(data: bytes, spec: _Pic4Spec) -> _PicLayout | None:
    parsed = _parse_pic4(data, spec)
    if parsed is None:
        return None
    hdr, entries = parsed
    left = top = 10 ** 9
    right = bottom = -1
    tiles: list[_PicTile] = []

    for x, y, offset, frag_size in entries:
        if offset + _FRAG_HDR_SIZE > len(data):
            continue
        if spec.version == 2 and (frag_size is None or frag_size == 0):
            continue
        frag_hdr = struct.unpack_from(_FRAG_HDR_FMT, data, offset)
        tile_flags, op_verts, tr_verts, _align, frag_ox, frag_oy, tw, th = frag_hdr[:8]
        mask_len = (op_verts + tr_verts) * 8
        mask_start = offset + _FRAG_HDR_SIZE
        mask_bytes = data[mask_start:mask_start + mask_len]
        tiles.append(_PicTile(x, y, tw, th, tile_flags, op_verts, tr_verts, frag_ox, frag_oy, mask_bytes))
        left, top = min(left, x), min(top, y)
        right, bottom = max(right, x + tw), max(bottom, y + th)

    if not tiles:
        return None
    right = min(right, hdr.canvas_w)
    bottom = min(bottom, hdr.canvas_h)
    return _PicLayout(
        hdr.canvas_w, hdr.canvas_h, hdr.origin_x, hdr.origin_y,
        left, top, right - left, bottom - top,
        hdr.pid, hdr.hdr_flags, tuple(tiles),
    )


def _uncompressed_block_size(tile_flags: int, tw: int, th: int) -> int:
    if tile_flags & 2:
        stride = (tw + 3) & ~3
        return 0x400 + stride * th * (1 if (tile_flags & 1) else 2)
    return ((tw * 4 + 0xF) & ~0xF) * th


def _decode_pic4_fragment(
    data: bytes,
    spec: _Pic4Spec,
    x: int,
    y: int,
    offset: int,
    frag_size: int | None,
    img_w: int,
    img_h: int,
    file_path: str,
) -> tuple[int, int, bytearray] | None:
    if offset + _FRAG_HDR_SIZE > len(data):
        return None
    if spec.version == 2 and (frag_size is None or frag_size < _FRAG_HDR_SIZE):
        return None

    frag_hdr = struct.unpack_from(_FRAG_HDR_FMT, data, offset)
    tile_flags, op_verts, tr_verts, alignment, _ox, _oy, tw, th, comp_size = frag_hdr
    if tw > img_w + 2 or th > img_h + 2:
        print(f"[warn] {os.path.abspath(file_path)}: Fragment ({x},{y}) at offset {offset}: suspicious header (w={tw} h={th})")
        return None

    data_start = offset + _FRAG_HDR_SIZE + (op_verts + tr_verts) * 8 + alignment * 2
    if data_start >= len(data):
        return None

    if comp_size > 0:
        try:
            decoded = spec.decompress(data[data_start:data_start + comp_size])
        except Exception as e:
            print(f"[warn] {os.path.abspath(file_path)}: Fragment ({x},{y}): decompress failed: {e}")
            return None
    elif spec.version == 2 and frag_size is not None:
        decoded = data[data_start:offset + frag_size]
    else:
        need = _uncompressed_block_size(tile_flags, tw, th)
        decoded = data[data_start:data_start + need]

    if not decoded:
        return None

    try:
        if tile_flags & 2:
            pixels = decode_dict_block(decoded, tw, th, tile_flags, do_swap=spec.do_swap)
        else:
            pixels = decode_diff_block(decoded, tw, th)
    except Exception as e:
        print(f"[warn] {os.path.abspath(file_path)}: Fragment ({x},{y}) w={tw} h={th}: decode failed: {e}")
        return None

    return (tw, th, pixels) if pixels else None


def _unpack_pic4(file_path: str, output_path: str, data: bytes, spec: _Pic4Spec) -> bool:
    parsed = _parse_pic4(data, spec)
    if parsed is None:
        print(f"[skip] {os.path.abspath(file_path)}: file too small")
        return False
    hdr, entries = parsed

    left = top = 10 ** 9
    right = bottom = -1
    found = False
    for x, y, offset, frag_size in entries:
        if offset + _FRAG_HDR_SIZE > len(data):
            continue
        if spec.version == 2 and (frag_size is None or frag_size == 0):
            continue
        tw, th = struct.unpack_from("<HH", data, offset + 12)
        left, top = min(left, x), min(top, y)
        right, bottom = max(right, x + tw), max(bottom, y + th)
        found = True

    if found:
        right = min(right, hdr.canvas_w)
        bottom = min(bottom, hdr.canvas_h)
    if found and right > left and bottom > top:
        img = Image.new("RGBA", (right - left, bottom - top))
    else:
        img = Image.new("RGBA", (hdr.canvas_w, hdr.canvas_h))
        left = top = 0

    processed = 0
    for x, y, offset, frag_size in entries:
        res = _decode_pic4_fragment(data, spec, x, y, offset, frag_size, hdr.canvas_w, hdr.canvas_h, file_path)
        if res is None:
            continue
        tw, th, pixel_bytes = res
        try:
            tile_img = Image.frombytes("RGBA", (tw, th), bytes(pixel_bytes))
            img.paste(tile_img, (x - left, y - top))
            processed += 1
        except Exception as e:
            print(f"[warn] {os.path.abspath(file_path)}: Fragment ({x},{y}): image build failed: {e}")

    _save_image(output_path, img)
    suffix = f"  [{processed}/{len(entries)} fragments, some skipped]" if processed < len(entries) else ""
    print(f"[PIC4 V{spec.version}] {os.path.abspath(file_path)} -> {os.path.abspath(output_path)}{suffix}")
    return processed > 0


def _nearest_color(
    target: tuple[int, int, int, int],
    palette: list[tuple[int, int, int, int]],
    use_inline_alpha: bool,
) -> tuple[int, int, int, int]:
    tr, tg, tb, ta = target
    best = palette[0]
    best_dist = 1 << 30
    for col in palette:
        dr = tr - col[0]
        dg = tg - col[1]
        db = tb - col[2]
        dist = dr * dr + dg * dg + db * db
        if use_inline_alpha:
            da = ta - col[3]
            dist += da * da
        if dist < best_dist:
            best_dist = dist
            best = col
    return best


def _remap_overlap_to_core_palette(pixels: bytes, w: int, h: int, use_inline_alpha: bool) -> bytes | None:
    """If the non-overlapping interior (excluding right/bottom 2px) fits in 256 colors,
    keep interior pixels lossless and map only the 2px overlap border to the nearest core color."""
    cw = w - 2 if w > 2 else w
    ch = h - 2 if h > 2 else h
    if cw == w and ch == h:
        return None

    core_set: set[tuple[int, int, int, int]] = set()
    for y in range(ch):
        row_off = y * w * 4
        for x in range(cw):
            pos = row_off + x * 4
            a = pixels[pos + 3]
            if a == 0:
                if not use_inline_alpha:
                    continue
                col = (0, 0, 0, 0)
            elif use_inline_alpha:
                col = (pixels[pos], pixels[pos + 1], pixels[pos + 2], a)
            else:
                col = (pixels[pos], pixels[pos + 1], pixels[pos + 2], 255)
            core_set.add(col)
            if len(core_set) > 256:
                return None

    if not core_set:
        return None
    palette = list(core_set)
    out = bytearray(pixels)
    cache: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}
    for y in range(h):
        x_start = cw if y < ch else 0
        row_off = y * w * 4
        for x in range(x_start, w):
            pos = row_off + x * 4
            a = out[pos + 3]
            if a == 0:
                if use_inline_alpha and (0, 0, 0, 0) not in core_set:
                    if len(core_set) >= 256:
                        return None
                    core_set.add((0, 0, 0, 0))
                out[pos] = out[pos + 1] = out[pos + 2] = 0
                continue
            key = (out[pos], out[pos + 1], out[pos + 2], a if use_inline_alpha else 255)
            if key in core_set:
                continue
            mapped = cache.get(key)
            if mapped is None:
                mapped = _nearest_color(key, palette, use_inline_alpha)
                cache[key] = mapped
            out[pos], out[pos + 1], out[pos + 2] = mapped[0], mapped[1], mapped[2]
            if use_inline_alpha:
                out[pos + 3] = mapped[3]
    return bytes(out)


def _quantize_pic4_tile(tile_img: Image.Image, use_inline_alpha: bool) -> bytes:
    w, h = tile_img.size
    raw = tile_img.tobytes()
    remapped = _remap_overlap_to_core_palette(raw, w, h, use_inline_alpha)
    if remapped is not None:
        return remapped

    if use_inline_alpha:
        return imagequant.quantize_pil_image(tile_img, dithering_level=1.0, max_colors=256).convert("RGBA").tobytes()

    # Separate-alpha tile (flags=2): quantize visible RGB only while preserving lossless 8-bit alpha.
    rgb_buf = bytearray(raw)
    for i in range(0, len(rgb_buf), 4):
        if rgb_buf[i + 3] == 0:
            rgb_buf[i] = rgb_buf[i + 1] = rgb_buf[i + 2] = 0
        else:
            rgb_buf[i + 3] = 255
    rgb_img = Image.frombytes("RGBA", (w, h), bytes(rgb_buf))
    q_rgb = bytearray(imagequant.quantize_pil_image(rgb_img, dithering_level=1.0, max_colors=256).convert("RGBA").tobytes())
    for i in range(3, len(q_rgb), 4):
        q_rgb[i] = raw[i]
    _zero_transparent_rgb(q_rgb)
    return bytes(q_rgb)


def _encode_pic4_tile(tile_img: Image.Image, tile_flags: int, spec: _Pic4Spec) -> tuple[bytes, int]:
    tw, th = tile_img.size
    pixels = tile_img.tobytes()
    if not spec.allow_diff_fallback:
        try:
            return encode_dict_block(pixels, tw, th, tile_flags, do_swap=spec.do_swap), tile_flags
        except ValueError:
            use_inline_alpha = (tile_flags & 1) != 0
            q_pixels = _quantize_pic4_tile(tile_img, use_inline_alpha)
            return encode_dict_block(q_pixels, tw, th, tile_flags, do_swap=spec.do_swap), tile_flags

    if not (tile_flags & 2):
        return encode_diff_block(pixels, tw, th), tile_flags
    try:
        return encode_dict_block(pixels, tw, th, tile_flags, do_swap=False), tile_flags
    except ValueError:
        pass
    try:
        return encode_dict_block(pixels, tw, th, 2, do_swap=False), 2
    except ValueError:
        return encode_diff_block(pixels, tw, th), 1


def _pack_pic4(png_path: str, output_path: str, orig_data: bytes, spec: _Pic4Spec) -> bool:
    layout = _read_pic4_layout(orig_data, spec)
    img = Image.open(png_path).convert("RGBA")
    img_w, img_h = img.size

    offset_x = offset_y = 0
    canvas_w, canvas_h = img_w, img_h
    origin_x, origin_y = img_w // 2, img_h // 2
    is_actual_size = False

    if layout is not None:
        origin_x, origin_y = layout.origin_x, layout.origin_y
        if (img_w, img_h) == (layout.width, layout.height):
            offset_x, offset_y = layout.left, layout.top
            canvas_w, canvas_h = layout.canvas_w, layout.canvas_h
            is_actual_size = True
        elif (img_w, img_h) != (layout.canvas_w, layout.canvas_h):
            print(
                f"[skip] {os.path.abspath(png_path)}: image size {img_w}x{img_h} "
                f"does not match original canvas {layout.canvas_w}x{layout.canvas_h} "
                f"or actual size {layout.width}x{layout.height}"
            )
            return False

    if layout is not None and layout.tiles:
        tiles = [
            _PicTile(
                t.x - offset_x, t.y - offset_y, t.w, t.h,
                t.tile_flags, t.op_verts, t.tr_verts, t.offset_x, t.offset_y, t.mask_bytes,
            )
            for t in layout.tiles
        ]
    else:
        tiles = slice_entries(img, crop=not is_actual_size, canvas_w=canvas_w, canvas_h=canvas_h, offset_x=offset_x, offset_y=offset_y)

    fragments: list[_PackedFragment] = []
    pid_data = bytearray()
    for t in tiles:
        tile_img = _crop_clamp(img, t.x, t.y, t.w, t.h)
        encoded, tile_flags = _encode_pic4_tile(tile_img, t.tile_flags, spec)
        compressed = spec.compress(encoded)
        comp_size = len(compressed) if len(compressed) < len(encoded) else 0

        vert_count = t.op_verts + t.tr_verts
        data_align = (-((_FRAG_HDR_SIZE + vert_count * 8) % 0x10)) % 0x10
        frag = bytearray()
        frag.extend(struct.pack(
            _FRAG_HDR_FMT,
            tile_flags, t.op_verts, t.tr_verts, data_align // 2,
            t.offset_x, t.offset_y, t.w, t.h, comp_size,
        ))
        if len(t.mask_bytes) == vert_count * 8:
            frag.extend(t.mask_bytes)
        else:
            frag.extend(struct.pack("<HHHH", 0, 0, t.w - 2, t.h - 2) * vert_count)
        frag.extend(b"\x00" * data_align)
        frag.extend(compressed if comp_size > 0 else encoded)

        if spec.has_pid:
            pid_data.extend(frag)
        fragments.append(_PackedFragment(t.x + offset_x, t.y + offset_y, bytes(frag)))

    header_size = 4 + spec.hdr_size + len(fragments) * spec.entry_size
    chunk_start = (header_size + 15) & ~15
    out = bytearray(chunk_start)
    out[:4] = b"PIC4"

    frag_offsets: list[int] = []
    for frag_info in fragments:
        if spec.align_fragments:
            pad = (-len(out)) & 15
            if pad:
                out.extend(b"\x00" * pad)
        frag_offsets.append(len(out))
        out.extend(frag_info.data)

    if spec.has_pid:
        pid = layout.pid if (layout is not None and layout.pid is not None) else ((binascii.crc32(pid_data) & 0xFFFFFFFF) or 1)
    else:
        pid = 0

    hdr_flags = layout.hdr_flags if layout is not None else 1
    out[4:4 + spec.hdr_size] = _pack_pic4_header(spec, len(out), origin_x, origin_y, canvas_w, canvas_h, hdr_flags, len(fragments), pid)
    for i, (frag_info, offset) in enumerate(zip(fragments, frag_offsets)):
        entry_off = 4 + spec.hdr_size + i * spec.entry_size
        out[entry_off:entry_off + spec.entry_size] = _pack_pic4_entry(spec, frag_info.x, frag_info.y, offset, len(frag_info.data))

    _write_output(output_path, bytes(out))
    print(f"[PIC4 V{spec.version}] {os.path.abspath(png_path)} -> {os.path.abspath(output_path)}")
    return True


# ---------------------------------------------------------------------------
# PIC2 (PS2 CSM1 256-color + raw LZS2)
# ---------------------------------------------------------------------------


def _csm1_swap_idx(i: int) -> int:
    return (i & ~0x18) | ((i & 0x08) << 1) | ((i & 0x10) >> 1)


def _unpack_pic2(file_path: str, output_path: str, data: bytes) -> bool:
    _fsize, _ox, _oy, cw, ch, _flags, pal_off, cnt = struct.unpack_from("<IHHHHIII", data, 8)
    raw_pal = data[pal_off:pal_off + 1024]
    pal: list[tuple[int, int, int, int]] = []
    for i in range(256):
        si = _csm1_swap_idx(i)
        r, g, b, a = raw_pal[si * 4:si * 4 + 4]
        pal.append((r, g, b, min(255, (a * 255 + 64) // 128)))

    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    processed = 0
    for i in range(cnt):
        x, y, w, h, off, csz = struct.unpack_from("<HHHHII", data, 0x20 + i * 16)
        indices = data[off:off + w * h] if csz == 0 else lzs2.decompress_raw(data[off:off + csz], w * h)
        if len(indices) < w * h:
            print(f"[warn] {os.path.abspath(file_path)}: fragment {i} truncated ({len(indices)}/{w * h})")
            continue
        tile = Image.new("RGBA", (w, h))
        tile.putdata([pal[idx] for idx in indices[:w * h]])
        img.paste(tile, (x, y))
        processed += 1

    _save_image(output_path, img)
    suffix = f"  [{processed}/{cnt} fragments, some skipped]" if processed < cnt else ""
    print(f"[PIC2] {os.path.abspath(file_path)} -> {os.path.abspath(output_path)}{suffix}")
    return processed > 0


def _pack_pic2(png_path: str, output_path: str, orig_data: bytes) -> bool:
    _fsize, ox, oy, cw, ch, flags, _pal_off, cnt = struct.unpack_from("<IHHHHIII", orig_data, 8)
    tiles = [struct.unpack_from("<HHHH", orig_data, 0x20 + i * 16) for i in range(cnt)]

    img = Image.open(png_path).convert("RGBA")
    if img.size != (cw, ch):
        print(f"[skip] {os.path.abspath(png_path)}: image size {img.width}x{img.height} does not match original {cw}x{ch}")
        return False

    palette, indices = _quantize_palette(img, 256)
    raw_pal = bytearray(1024)
    for i in range(256):
        si = _csm1_swap_idx(i)
        r, g, b, a = palette[i]
        raw_pal[si * 4] = r
        raw_pal[si * 4 + 1] = g
        raw_pal[si * 4 + 2] = b
        raw_pal[si * 4 + 3] = min(0x80, (a * 128 + 127) // 255)

    pal_off = 0x20 + cnt * 16
    out = bytearray(pal_off)
    out.extend(raw_pal)

    entry_records: list[tuple[int, int, int, int, int, int]] = []
    for x, y, w, h in tiles:
        pad = (-len(out)) & 0x0F
        if pad:
            out.extend(b"\x00" * pad)
        tile_idx = bytearray(w * h)
        for ty in range(h):
            src_row = (y + ty) * cw + x
            tile_idx[ty * w:(ty + 1) * w] = indices[src_row:src_row + w]
        comp = lzs2.compress_raw(bytes(tile_idx))
        data_off = len(out)
        use_comp = len(comp) < len(tile_idx)
        out.extend(comp if use_comp else tile_idx)
        entry_records.append((x, y, w, h, data_off, len(comp) if use_comp else 0))

    struct.pack_into("<4s4sIHHHHIII", out, 0, b"PIC2", b"PS2 ", len(out), ox, oy, cw, ch, flags, pal_off, cnt)
    for i, rec in enumerate(entry_records):
        struct.pack_into("<HHHHII", out, 0x20 + i * 16, *rec)

    _write_output(output_path, bytes(out))
    print(f"[PIC2] {os.path.abspath(png_path)} -> {os.path.abspath(output_path)}")
    return True


# ---------------------------------------------------------------------------
# Public API & CLI
# ---------------------------------------------------------------------------


def unpack_pic(file_path: str, output_path: str) -> bool:
    try:
        with open(file_path, "rb") as f:
            data = f.read()
    except OSError as e:
        print(f"[skip] {os.path.abspath(file_path)}: {e}")
        return False

    fmt = _detect_pic_format(data)
    if fmt == "pic2":
        return _unpack_pic2(file_path, output_path, data)
    if isinstance(fmt, int):
        return _unpack_pic4(file_path, output_path, data, _PIC4_SPECS[fmt])
    print(f"[skip] {os.path.abspath(file_path)}: unsupported PIC format")
    return False


def pack_pic(png_path: str, output_path: str, orig_path: str) -> bool:
    try:
        with open(orig_path, "rb") as f:
            orig_data = f.read()
    except OSError as e:
        print(f"[skip] {os.path.abspath(orig_path)}: {e}")
        return False

    fmt = _detect_pic_format(orig_data)
    if fmt == "pic2":
        return _pack_pic2(png_path, output_path, orig_data)
    if isinstance(fmt, int):
        return _pack_pic4(png_path, output_path, orig_data, _PIC4_SPECS[fmt])
    print(f"[skip] {os.path.abspath(orig_path)}: unsupported PIC format")
    return False


def _run_tasks(tasks: list[tuple[str, ...]], worker: Callable[..., bool], action: str) -> int:
    count = 0
    if len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            fut_to_src = {executor.submit(worker, *task): task[0] for task in tasks}
            for fut in as_completed(fut_to_src):
                src = fut_to_src[fut]
                try:
                    if fut.result():
                        count += 1
                except Exception as e:
                    raise RuntimeError(f"Failed to {action} {os.path.abspath(src)}: {e}") from e
        return count

    for task in tasks:
        try:
            if worker(*task):
                count += 1
        except Exception as e:
            raise RuntimeError(f"Failed to {action} {os.path.abspath(task[0])}: {e}") from e
    return count


def _build_orig_path_map(orig_paths: list[str]) -> dict[str, str]:
    path_map: dict[str, str] = {}
    for p in orig_paths:
        if os.path.isfile(p):
            path_map[os.path.basename(p).replace("\\", "/")] = p
        elif os.path.isdir(p):
            for root, _, files in os.walk(p):
                for file in files:
                    if file.lower().endswith(".pic"):
                        full = os.path.join(root, file)
                        path_map[os.path.relpath(full, p).replace("\\", "/")] = full
        else:
            print(f"[warn] --orig path not found: {p}")
    return path_map


def unpack(input_path: str, output_path: str) -> None:
    abs_input = os.path.abspath(input_path)
    if os.path.isfile(abs_input):
        name = os.path.splitext(os.path.basename(abs_input))[0]
        out_path = output_path if output_path.endswith(".png") else os.path.join(output_path, f"{name}.png")
        unpack_pic(abs_input, out_path)
        return

    if not os.path.isdir(abs_input):
        print(f"[error] input path not found: {input_path}")
        return

    print(f"output dir: {output_path}")
    tasks: list[tuple[str, str]] = []
    for root, _, files in os.walk(abs_input):
        for file in files:
            if not file.lower().endswith(".pic"):
                continue
            src = os.path.join(root, file)
            name = os.path.splitext(file)[0]
            rel = os.path.relpath(root, abs_input)
            dst = os.path.join(output_path, f"{name}.png") if rel == "." else os.path.join(output_path, rel, f"{name}.png")
            tasks.append((src, dst))

    count = _run_tasks(tasks, unpack_pic, "unpack")
    print(f"processed: {count} file(s)")


def pack(input_path: str, output_path: str, orig: list[str]) -> None:
    abs_input = os.path.abspath(input_path)
    if os.path.isfile(abs_input):
        if len(orig) != 1 or not os.path.isfile(orig[0]):
            print("[skip] single file input requires --orig to be a single .pic file")
            return
        name = os.path.splitext(os.path.basename(abs_input))[0]
        out_path = output_path if output_path.endswith(".pic") else os.path.join(output_path, f"{name}.pic")
        pack_pic(abs_input, out_path, orig[0])
        return

    if not os.path.isdir(abs_input):
        print(f"[error] input path not found: {input_path}")
        return

    orig_path_map = _build_orig_path_map(orig)
    print(f"output dir: {output_path}")
    tasks: list[tuple[str, str, str]] = []
    for root, _, files in os.walk(abs_input):
        for file in files:
            if not file.lower().endswith(".png"):
                continue
            src = os.path.join(root, file)
            name = os.path.splitext(file)[0]
            rel = os.path.relpath(root, abs_input)
            if rel == ".":
                dst = os.path.join(output_path, f"{name}.pic")
                key = f"{name}.pic"
            else:
                dst = os.path.join(output_path, rel, f"{name}.pic")
                key = os.path.join(rel, f"{name}.pic").replace("\\", "/")
            orig_file = orig_path_map.get(key)
            if orig_file is None:
                print(f"[skip] no original .pic found in --orig for {key}")
                continue
            tasks.append((src, dst, orig_file))

    count = _run_tasks(tasks, pack_pic, "pack")
    print(f"processed: {count} file(s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="PIC tool")
    sub = parser.add_subparsers(dest="command", required=True)

    unpack_p = sub.add_parser("unpack", help="Convert PIC to PNG")
    unpack_p.add_argument("-i", "--input", required=True, help="Input .pic file or directory")
    unpack_p.add_argument("-o", "--output", required=True, help="Output .png file or directory")

    pack_p = sub.add_parser("pack", help="Convert PNG to PIC")
    pack_p.add_argument("-i", "--input", required=True, help="Input .png file or directory")
    pack_p.add_argument("-o", "--output", required=True, help="Output .pic file or directory")
    pack_p.add_argument("--orig", required=True, help="Original .pic file or directory for format/layout reference")

    args = parser.parse_args()
    if args.command == "unpack":
        unpack(args.input, args.output)
    else:
        orig_list = [s.strip() for s in args.orig.split(",") if s.strip()]
        pack(args.input, args.output, orig_list)


if __name__ == "__main__":
    main()
