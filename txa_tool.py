from __future__ import annotations

import argparse
import os
import struct
from dataclasses import dataclass
from functools import partial
from typing import Callable

import imagequant
from PIL import Image

import lz77
import lz77_v0
import lzs2

_GS_BLOCK_T8: tuple[tuple[int, ...], ...] = (
    ( 0,  1,  4,  5, 16, 17, 20, 21),
    ( 2,  3,  6,  7, 18, 19, 22, 23),
    ( 8,  9, 12, 13, 24, 25, 28, 29),
    (10, 11, 14, 15, 26, 27, 30, 31),
)
_GS_BLOCK_T4: tuple[tuple[int, ...], ...] = (
    ( 0,  2,  8, 10),
    ( 1,  3,  9, 11),
    ( 4,  6, 12, 14),
    ( 5,  7, 13, 15),
    (16, 18, 24, 26),
    (17, 19, 25, 27),
    (20, 22, 28, 30),
    (21, 23, 29, 31),
)
_GS_INV_BLOCK_T8: dict[int, tuple[int, int]] = {
    _GS_BLOCK_T8[r][c]: (r, c) for r in range(4) for c in range(8)
}

_TXA2_PSM_COLORS: dict[int, int] = {
    0x13: 256,  # PSMT8
    0x14: 16,   # PSMT4
}


@dataclass(frozen=True)
class Txa2Entry:
    idx: int
    width: int
    height: int
    tbp: int
    tbw: int
    psm: int
    cbp: int
    name: str


@dataclass(frozen=True)
class _Txa4Spec:
    version: int
    do_swap: bool
    force_palette: bool
    entry_fmt: str
    compress: Callable[[bytes], bytes]
    decompress: Callable[[bytes], bytes]

    @property
    def entry_hdr_size(self) -> int:
        return struct.calcsize(self.entry_fmt)


@dataclass(frozen=True)
class _Txa4Entry:
    idx: int
    virtual_idx: int
    name: str
    width: int
    height: int
    data_offset: int
    comp_size: int
    decomp_size: int


@dataclass(frozen=True)
class _Txa4PackedEntry:
    name_bytes: bytes
    virtual_idx: int
    width: int
    height: int
    data_offset: int
    comp_size: int
    decomp_size: int


_TXA4_SPECS: dict[int, _Txa4Spec] = {
    0: _Txa4Spec(
        version=0,
        do_swap=True,
        force_palette=True,
        entry_fmt="<HHHHII",
        compress=lz77_v0.compress,
        decompress=lz77_v0.decompress,
    ),
    1: _Txa4Spec(
        version=1,
        do_swap=True,
        force_palette=True,
        entry_fmt="<HHHHII",
        compress=partial(lz77.compress, offset_bits=12),
        decompress=partial(lz77.decompress, seek_bits=12, backseek_nbyte=2),
    ),
    2: _Txa4Spec(
        version=2,
        do_swap=False,
        force_palette=False,
        entry_fmt="<HHHHIII",
        compress=partial(lz77.compress, offset_bits=12),
        decompress=partial(lz77.decompress, seek_bits=12, backseek_nbyte=2),
    ),
}


def _swap_rb(buf: bytearray) -> None:
    for i in range(0, len(buf), 4):
        buf[i], buf[i + 2] = buf[i + 2], buf[i]


def _zero_transparent_rgb(buf: bytearray) -> None:
    for i in range(0, len(buf), 4):
        if buf[i + 3] == 0:
            buf[i] = buf[i + 1] = buf[i + 2] = 0


def _quantize_palette(img: Image.Image, max_colors: int) -> tuple[list[tuple[int, int, int, int]], list[int]]:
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


# ---------------------------------------------------------------------------
# TXA2 (PS2 GS VRAM swizzled CLUT textures)
# ---------------------------------------------------------------------------


def _t8_page_off(lx: int, ly: int) -> int:
    block_location = (ly & ~15) * 128 + (lx & ~15) * 2
    swap_selector = (((ly + 2) >> 2) & 1) * 4
    pos_y = (((ly & ~3) >> 1) + (ly & 1)) & 7
    col_loc = pos_y * 256 + ((lx + swap_selector) & 7) * 4
    byte_num = ((ly >> 1) & 1) + ((lx >> 2) & 2)
    return block_location + col_loc + byte_num


def _txa2_t8_addr(tbp: int, tbw: int, x: int, y: int) -> int:
    pages_w = max(1, tbw // 2)
    blk_ptr = tbp + (y >> 6) * (pages_w * 32) + (x >> 7) * 32 + _GS_BLOCK_T8[(y >> 4) & 3][(x >> 4) & 7]
    br, bc = _GS_INV_BLOCK_T8[blk_ptr % 32]
    return (blk_ptr // 32) * 0x2000 + _t8_page_off(bc * 16 + (x & 15), br * 16 + (y & 15))


def _txa2_t4_addr(tbp: int, tbw: int, x: int, y: int) -> tuple[int, int]:
    pages_w = max(1, tbw // 2)
    blk_ptr = tbp + (y >> 7) * (pages_w * 32) + (x >> 7) * 32 + _GS_BLOCK_T4[(y >> 4) & 7][(x >> 5) & 3]
    br, bc = _GS_INV_BLOCK_T8[blk_ptr % 32]
    lx, ly = x & 31, y & 15
    swap = (((ly + 2) >> 2) & 1) * 4
    bx = (lx + swap) & 7
    by = (((ly & ~3) >> 1) + (ly & 1)) & 7
    byte_num = (lx >> 3) & 3
    nib = (ly >> 1) & 1
    off = (blk_ptr // 32) * 0x2000 + (br * 8 + by) * 256 + (bc * 8 + bx) * 4 + byte_num
    return off, nib


def _txa2_clut_slot_addr(cbp: int, count: int, i: int) -> int:
    if count == 256:
        # PS2 GS CSM1 256-color CLUT: swap bits 3 and 4 of palette index.
        si = (i & ~0x18) | ((i & 0x08) << 1) | ((i & 0x10) >> 1)
        cx, cy = si & 15, si >> 4
        blk_ptr = cbp + ((cy >> 3) << 1) + (cx >> 3)
        bx, by = cx & 7, cy & 7
    else:
        # PS2 GS CSM1 16-color CLUT is 8x2 within a single block.
        blk_ptr = cbp
        bx, by = i & 7, i >> 3
    br, bc = _GS_INV_BLOCK_T8[blk_ptr % 32]
    return (blk_ptr // 32) * 0x2000 + (br * 8 + by) * 256 + (bc * 8 + bx) * 4


def _read_txa2_clut(vram: bytes, cbp: int, count: int) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for i in range(count):
        addr = _txa2_clut_slot_addr(cbp, count, i)
        if addr + 4 <= len(vram):
            r, g, b, a = vram[addr:addr + 4]
            out.append((r, g, b, min(255, (a * 255 + 64) // 128)))
        else:
            out.append((0, 0, 0, 0))
    return out


def _write_txa2_clut(vram: bytearray, cbp: int, count: int, palette: list[tuple[int, int, int, int]]) -> None:
    for i in range(count):
        addr = _txa2_clut_slot_addr(cbp, count, i)
        if addr + 4 <= len(vram):
            r, g, b, a = palette[i]
            vram[addr] = r
            vram[addr + 1] = g
            vram[addr + 2] = b
            vram[addr + 3] = min(0x80, (a * 128 + 127) // 255)


def parse_txa2_entries(data: bytes) -> tuple[int, list[Txa2Entry]]:
    _, num_tex, data_off = struct.unpack_from("<HHI", data, 4)
    entries: list[Txa2Entry] = []
    off = 0x10
    for _ in range(num_tex):
        esz, idx, w, h, tbp, tbw, psm, cbp = struct.unpack_from("<HHHHHBBH", data, off)
        name_end = data.index(0, off + 0x0E)
        name = data[off + 0x0E:name_end].decode("ascii", errors="replace")
        entries.append(Txa2Entry(idx=idx, width=w, height=h, tbp=tbp, tbw=tbw, psm=psm, cbp=cbp, name=name))
        off += esz
    return data_off, entries


def _txa2_max_colors(psm: int) -> int:
    max_colors = _TXA2_PSM_COLORS.get(psm)
    if max_colors is None:
        raise ValueError(f"Unsupported TXA2 PSM format: 0x{psm:02X}")
    return max_colors


def decode_txa2_texture(vram: bytes, entry: Txa2Entry) -> Image.Image:
    max_colors = _txa2_max_colors(entry.psm)
    clut = _read_txa2_clut(vram, entry.cbp, max_colors)
    w, h = entry.width, entry.height
    pixels: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * (w * h)

    if entry.psm == 0x13:
        for y in range(h):
            row = y * w
            for x in range(w):
                addr = _txa2_t8_addr(entry.tbp, entry.tbw, x, y)
                if addr < len(vram):
                    pixels[row + x] = clut[vram[addr]]
    else:
        for y in range(h):
            row = y * w
            for x in range(w):
                addr, nib = _txa2_t4_addr(entry.tbp, entry.tbw, x, y)
                if addr < len(vram):
                    b = vram[addr]
                    pixels[row + x] = clut[(b >> 4) if nib else (b & 0x0F)]

    img = Image.new("RGBA", (w, h))
    img.putdata(pixels)
    return img


def encode_txa2_texture(vram: bytearray, entry: Txa2Entry, img: Image.Image) -> None:
    if img.size != (entry.width, entry.height):
        raise ValueError(
            f"Size mismatch for '{entry.name}': got {img.width}x{img.height}, expected {entry.width}x{entry.height}"
        )
    max_colors = _txa2_max_colors(entry.psm)
    palette, indices = _quantize_palette(img, max_colors)
    _write_txa2_clut(vram, entry.cbp, max_colors, palette)

    w, h = entry.width, entry.height
    if entry.psm == 0x13:
        for y in range(h):
            row = y * w
            for x in range(w):
                addr = _txa2_t8_addr(entry.tbp, entry.tbw, x, y)
                if addr < len(vram):
                    vram[addr] = indices[row + x]
    else:
        for y in range(h):
            row = y * w
            for x in range(w):
                addr, nib = _txa2_t4_addr(entry.tbp, entry.tbw, x, y)
                if addr < len(vram):
                    val = indices[row + x] & 0x0F
                    vram[addr] = ((vram[addr] & 0x0F) | (val << 4)) if nib else ((vram[addr] & 0xF0) | val)


def _unpack_txa2(data: bytes, output_dir: str, is_lzs2: bool) -> bool:
    txa_data = lzs2.decompress(data) if is_lzs2 else data
    data_off, entries = parse_txa2_entries(txa_data)
    vram = txa_data[data_off:]
    for i, entry in enumerate(entries):
        print(f"  [{i:03}] {entry.name} ({entry.width}x{entry.height}, psm=0x{entry.psm:02X})")
        img = decode_txa2_texture(vram, entry)
        png_path = os.path.join(output_dir, f"{entry.name}.png")
        os.makedirs(os.path.dirname(png_path), exist_ok=True)
        img.save(png_path)
    return True


def _pack_txa2(source_dir: str, output_path: str, orig_raw: bytes, fmt: str, is_lzs2: bool) -> bool:
    txa_data = bytearray(lzs2.decompress(orig_raw) if is_lzs2 else orig_raw)
    data_off, entries = parse_txa2_entries(bytes(txa_data))
    vram = bytearray(txa_data[data_off:])

    replaced = 0
    reused = 0
    print(f"[{fmt}] {os.path.abspath(source_dir)} -> {os.path.abspath(output_path)}  [{len(entries)} textures]")
    for i, entry in enumerate(entries):
        png_path = os.path.join(source_dir, f"{entry.name}.png")
        if os.path.isfile(png_path):
            img = Image.open(png_path).convert("RGBA")
            encode_txa2_texture(vram, entry, img)
            replaced += 1
            print(f"  [{i:03}] {entry.name} ({entry.width}x{entry.height}) [replaced]")
        else:
            reused += 1
            print(f"  [{i:03}] {entry.name} ({entry.width}x{entry.height}) [kept orig]")

    txa_data[data_off:] = vram
    out_bytes = lzs2.compress(bytes(txa_data)) if is_lzs2 else bytes(txa_data)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(out_bytes)
    print(f"  Done: replaced={replaced}, kept={reused}, size={len(out_bytes)} bytes")
    return True


# ---------------------------------------------------------------------------
# TXA4 (V0 / V1 / V2)
# ---------------------------------------------------------------------------


def decode_dict(data: bytes, w: int, h: int, do_swap: bool = True) -> bytearray:
    stride = (w + 3) & ~3
    palette_bytes = data[:1024]
    index_bytes = data[1024:1024 + stride * h]
    ri, bi = (2, 0) if do_swap else (0, 2)

    pixels = bytearray(w * h * 4)
    for row in range(h):
        row_offset = row * stride
        for col in range(w):
            idx = index_bytes[row_offset + col] * 4
            pos = (row * w + col) * 4
            pixels[pos] = palette_bytes[idx + ri]
            pixels[pos + 1] = palette_bytes[idx + 1]
            pixels[pos + 2] = palette_bytes[idx + bi]
            pixels[pos + 3] = palette_bytes[idx + 3]

    mask = data[1024 + stride * h:]
    for i in range(min(len(mask), w * h)):
        pixels[i * 4 + 3] = mask[i]

    _zero_transparent_rgb(pixels)
    return pixels


def decode_diff(data: bytes, w: int, h: int, do_swap: bool = True) -> bytearray:
    stride = (4 * w + 15) & ~15
    row_bytes = w * 4
    pixels = bytearray(w * h * 4)
    if h > 0:
        pixels[:row_bytes] = data[:row_bytes]
        for row in range(1, h):
            prev_start = (row - 1) * row_bytes
            cur_start = row * row_bytes
            data_start = row * stride
            for i in range(row_bytes):
                pixels[cur_start + i] = (pixels[prev_start + i] + data[data_start + i]) & 0xFF

    if do_swap:
        _swap_rb(pixels)
    _zero_transparent_rgb(pixels)
    return pixels


def eligible_for_dict(img: Image.Image) -> bool:
    return img.getcolors(maxcolors=257) is not None


def encode_dict(img: Image.Image, do_swap: bool = True) -> bytes:
    w, h = img.size
    stride = (w + 3) & ~3
    palette, indices = _quantize_palette(img, 256)
    ri, bi = (2, 0) if do_swap else (0, 2)

    palette_bytes = bytearray(1024)
    for i, (r, g, b, a) in enumerate(palette):
        palette_bytes[i * 4 + ri] = r
        palette_bytes[i * 4 + 1] = g
        palette_bytes[i * 4 + bi] = b
        palette_bytes[i * 4 + 3] = a

    index_bytes = bytearray(stride * h)
    for row in range(h):
        src = row * w
        dst = row * stride
        index_bytes[dst:dst + w] = indices[src:src + w]

    return bytes(palette_bytes) + bytes(index_bytes)


def encode_diff(img: Image.Image, do_swap: bool = True) -> bytes:
    w, h = img.size
    stride = (4 * w + 15) & ~15
    row_bytes = w * 4

    pixels = bytearray(img.tobytes())
    _zero_transparent_rgb(pixels)
    if do_swap:
        _swap_rb(pixels)

    encoded = bytearray(stride * h)
    if h > 0:
        encoded[:row_bytes] = pixels[:row_bytes]
        for row in range(1, h):
            prev_start = (row - 1) * row_bytes
            cur_start = row * row_bytes
            data_start = row * stride
            for i in range(row_bytes):
                encoded[data_start + i] = (pixels[cur_start + i] - pixels[prev_start + i]) & 0xFF

    return bytes(encoded)


def detect_txa4_version(data: bytes) -> tuple[int, int, int]:
    val4, val8 = struct.unpack_from("<II", data, 4)
    if val8 == len(data):
        indexed, cnt = struct.unpack_from("<II", data, 12)
        return val4, indexed, cnt
    cnt = struct.unpack_from("<I", data, 12)[0]
    return 0, val8, cnt


def _parse_txa4(data: bytes) -> tuple[_Txa4Spec, bool, list[_Txa4Entry]]:
    version, indexed_int, count = detect_txa4_version(data)
    spec = _TXA4_SPECS[version]
    indexed = bool(indexed_int)
    entries: list[_Txa4Entry] = []

    offset = 32
    for i in range(count):
        fields = struct.unpack_from(spec.entry_fmt, data, offset)
        entry_len, virtual_idx, width, height, data_off, comp_size = fields[:6]
        if len(fields) == 7:
            decomp_size = fields[6]
        elif indexed:
            decomp_size = 1024 + ((width + 3) & ~3) * height
        else:
            decomp_size = ((4 * width + 15) & ~15) * height

        name_start = offset + spec.entry_hdr_size
        name_end = data.index(0, name_start)
        name = data[name_start:name_end].decode("utf-8", errors="replace")
        entries.append(_Txa4Entry(i, virtual_idx, name, width, height, data_off, comp_size, decomp_size))
        offset += entry_len
    return spec, indexed, entries


def _decode_txa4_image(data: bytes, spec: _Txa4Spec, indexed: bool, entry: _Txa4Entry) -> Image.Image:
    raw_size = entry.comp_size if entry.comp_size > 0 else entry.decomp_size
    raw_data = data[entry.data_offset:entry.data_offset + raw_size]
    dec_data = spec.decompress(raw_data) if entry.comp_size > 0 else raw_data

    decoder = decode_dict if indexed else decode_diff
    pixel_bytes = decoder(dec_data, entry.width, entry.height, spec.do_swap)
    return Image.frombytes("RGBA", (entry.width, entry.height), bytes(pixel_bytes))


def _pack_txa4_header(
    spec: _Txa4Spec,
    file_size: int,
    use_dict: bool,
    count: int,
    max_decomp_size: int,
    index_size: int,
) -> bytes:
    indexed = 1 if use_dict else 0
    if spec.version == 0:
        return struct.pack("<IIIIIIII", 0x34415854, file_size, indexed, count, max_decomp_size, 0, 0, 0)
    return struct.pack(
        "<IIIIIIII",
        0x34415854, spec.version, file_size, indexed, count, max_decomp_size,
        index_size if spec.version == 2 else 0, 0,
    )


def _pack_txa4_entry(spec: _Txa4Spec, info: _Txa4PackedEntry) -> bytes:
    total_size = spec.entry_hdr_size + len(info.name_bytes) + 1
    aligned_size = (total_size + 3) & ~3
    fields: tuple[int, ...] = (
        aligned_size, info.virtual_idx, info.width, info.height, info.data_offset, info.comp_size,
    )
    if spec.version == 2:
        fields += (info.decomp_size,)
    return struct.pack(spec.entry_fmt, *fields) + info.name_bytes + b"\x00" * (aligned_size - total_size + 1)


def _unpack_txa4(data: bytes, output_dir: str) -> bool:
    spec, indexed, entries = _parse_txa4(data)
    for entry in entries:
        print(f"  [{entry.idx:03}] {entry.name} ({entry.width}x{entry.height})")
        img = _decode_txa4_image(data, spec, indexed, entry)
        png_path = os.path.join(output_dir, f"{entry.name}.png")
        os.makedirs(os.path.dirname(png_path), exist_ok=True)
        img.save(png_path)
    return True


def _pack_txa4(source_dir: str, output_path: str, orig_raw: bytes, fmt: str) -> bool:
    spec, orig_indexed, orig_entries = _parse_txa4(orig_raw)
    if not orig_entries:
        print("[error] no entries in original TXA")
        return False

    entries: list[tuple[int, int, str, Image.Image, bool]] = []
    replaced = 0
    reused = 0
    for orig_entry in orig_entries:
        png_path = os.path.join(source_dir, f"{orig_entry.name}.png")
        if os.path.isfile(png_path):
            img = Image.open(png_path).convert("RGBA")
            replaced += 1
            is_replaced = True
        else:
            img = _decode_txa4_image(orig_raw, spec, orig_indexed, orig_entry)
            reused += 1
            is_replaced = False
        entries.append((orig_entry.idx, orig_entry.virtual_idx, orig_entry.name, img, is_replaced))

    if spec.force_palette:
        use_dict = True
        mode_str = "palette (quantized)"
    else:
        use_dict = all(eligible_for_dict(e[3]) for e in entries)
        mode_str = "palette" if use_dict else "diff"

    print(f"[{fmt}] {os.path.abspath(source_dir)} -> {os.path.abspath(output_path)}  [{mode_str}, {len(entries)} textures]")

    head_size = 32
    for _, _, name, _, _ in entries:
        entry_size = (spec.entry_hdr_size + len(name.encode("utf-8")) + 1 + 3) & ~3
        head_size += entry_size
    head_size = (head_size + 15) & ~15

    encoder = encode_dict if use_dict else encode_diff
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(b"\x00" * head_size)

        packed_entries: list[_Txa4PackedEntry] = []
        max_decomp_size = 0
        for idx, virtual_idx, name, img, is_replaced in entries:
            pos = f.tell()
            pad = (-pos) & 15
            if pad:
                f.write(b"\x00" * pad)
            data_offset = f.tell()

            enc_data = encoder(img, spec.do_swap)
            decomp_size = len(enc_data)
            compressed = spec.compress(enc_data)
            use_comp = len(compressed) < decomp_size
            f.write(compressed if use_comp else enc_data)

            packed_entries.append(_Txa4PackedEntry(
                name_bytes=name.encode("utf-8"),
                virtual_idx=virtual_idx,
                width=img.width,
                height=img.height,
                data_offset=data_offset,
                comp_size=len(compressed) if use_comp else 0,
                decomp_size=decomp_size,
            ))
            max_decomp_size = max(max_decomp_size, decomp_size)
            status = "replaced" if is_replaced else "kept orig"
            print(f"  [{idx:03}] {name} ({img.width}x{img.height}) [{status}]")

        end_pos = f.tell()
        end_pad = (-end_pos) & 15
        if end_pad:
            f.write(b"\x00" * end_pad)
        file_size = end_pos + end_pad

        f.seek(0)
        f.write(_pack_txa4_header(spec, file_size, use_dict, len(entries), max_decomp_size, head_size - 32))
        for info in packed_entries:
            f.write(_pack_txa4_entry(spec, info))

    print(f"  Done: replaced={replaced}, kept={reused}, size={file_size} bytes")
    return True


# ---------------------------------------------------------------------------
# Format detection & CLI
# ---------------------------------------------------------------------------


def detect_format(data: bytes) -> str | None:
    if data[:4] == b"LZS2":
        inner = lzs2.decompress(data)
        return "LZS2 TXA2" if inner[:4] == b"TXA2" else None
    if data[:4] == b"TXA2":
        return "TXA2"
    if data[:4] == b"TXA4":
        ver, _, _ = detect_txa4_version(data)
        return f"TXA4 V{ver}" if ver in _TXA4_SPECS else None
    return None


def unpack_txa(file_path: str, output_dir: str) -> bool:
    with open(file_path, "rb") as f:
        data = f.read()

    fmt = detect_format(data)
    if fmt is None:
        print(f"[skip] not a supported TXA/LZS2 file: {os.path.abspath(file_path)}")
        return False

    print(f"[{fmt}] {os.path.abspath(file_path)} -> {os.path.abspath(output_dir)}")
    os.makedirs(output_dir, exist_ok=True)

    if fmt in ("LZS2 TXA2", "TXA2"):
        return _unpack_txa2(data, output_dir, is_lzs2=(fmt == "LZS2 TXA2"))
    return _unpack_txa4(data, output_dir)


def pack_txa(source_dir: str, output_path: str, orig_path: str) -> bool:
    if not os.path.isfile(orig_path):
        print(f"[error] original file not found: {orig_path}")
        return False

    with open(orig_path, "rb") as f:
        orig_raw = f.read()

    fmt = detect_format(orig_raw)
    if fmt is None:
        print(f"[error] unsupported original format: {orig_path}")
        return False

    if fmt in ("LZS2 TXA2", "TXA2"):
        return _pack_txa2(source_dir, output_path, orig_raw, fmt, is_lzs2=(fmt == "LZS2 TXA2"))
    return _pack_txa4(source_dir, output_path, orig_raw, fmt)


def _dir_has_png(d: str) -> bool:
    for _, _, files in os.walk(d):
        if any(f.lower().endswith(".png") for f in files):
            return True
    return False


def _build_orig_map(orig_paths: list[str]) -> dict[str, str]:
    orig_map: dict[str, str] = {}
    for p in orig_paths:
        if not os.path.isdir(p):
            print(f"[warn] --orig directory not found: {p}")
            continue
        for root, _, files in os.walk(p):
            for file in files:
                if file.lower().endswith((".txa", ".lzs")):
                    full = os.path.join(root, file)
                    rel = os.path.splitext(os.path.relpath(full, p))[0].replace("\\", "/")
                    orig_map[rel] = full
    return orig_map


def unpack(args: argparse.Namespace) -> None:
    if not os.path.exists(args.input):
        print("path does not exist")
        return

    abs_input = os.path.abspath(args.input)
    if os.path.isfile(abs_input):
        name = os.path.splitext(os.path.basename(abs_input))[0]
        out_dir = args.output or os.path.join(os.path.dirname(abs_input), name)
        unpack_txa(abs_input, out_dir)
        return

    for root, _, files in os.walk(abs_input):
        for file in files:
            if not file.lower().endswith((".txa", ".lzs")):
                continue
            src = os.path.join(root, file)
            name = os.path.splitext(file)[0]
            if args.output:
                rel = os.path.relpath(root, abs_input)
                out_dir = os.path.join(args.output, rel, name) if rel != "." else os.path.join(args.output, name)
            else:
                out_dir = os.path.join(root, name)
            unpack_txa(src, out_dir)


def pack(args: argparse.Namespace) -> None:
    if not os.path.exists(args.input):
        print("path does not exist")
        return
    abs_input = os.path.abspath(args.input)
    if not os.path.isdir(abs_input):
        print("[error] input must be a directory containing PNG files")
        return

    orig_list = [s.strip() for s in args.orig.split(",") if s.strip()]
    if args.output.lower().endswith((".txa", ".lzs")):
        if len(orig_list) != 1 or not os.path.isfile(orig_list[0]):
            print(f"[error] --orig must be a single file when output is a single file: {args.orig}")
            return
        pack_txa(abs_input, args.output, orig_path=os.path.abspath(orig_list[0]))
        return

    orig_map = _build_orig_map(orig_list)
    if not orig_map:
        print(f"[error] no .txa/.lzs files found in --orig: {args.orig}")
        return

    found = False
    for rel, orig_file in sorted(orig_map.items()):
        src_dir = os.path.join(abs_input, *rel.split("/"))
        if not os.path.isdir(src_dir) or not _dir_has_png(src_dir):
            continue
        ext = os.path.splitext(orig_file)[1]
        out_path = os.path.join(args.output, *rel.split("/")) + ext
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        pack_txa(src_dir, out_path, orig_path=orig_file)
        found = True
    if not found:
        print("[error] no subdirectories matching --orig with PNG files found")


def main() -> None:
    parser = argparse.ArgumentParser(description="TXA / LZS2 TXA2 tool")
    sub = parser.add_subparsers(dest="command", required=True)

    unpack_parser = sub.add_parser("unpack", help="Extract PNGs from a TXA or LZS2 TXA2 file")
    unpack_parser.add_argument("-i", "--input", required=True, help="Input .txa/.lzs file or directory")
    unpack_parser.add_argument("-o", "--output", required=True, help="Output directory")

    pack_parser = sub.add_parser("pack", help="Pack PNGs into TXA/LZS2 TXA2 file(s)")
    pack_parser.add_argument("-i", "--input", required=True, help="Directory with PNG files, or parent of subdirectories to batch")
    pack_parser.add_argument("-o", "--output", required=True, help="Output .txa/.lzs path (single) or directory (batch)")
    pack_parser.add_argument("--orig", required=True, help="Original .txa/.lzs file (single) or directory list (batch); auto-detects format and supplies missing PNGs")

    args = parser.parse_args()
    if args.command == "unpack":
        unpack(args)
    else:
        pack(args)


if __name__ == "__main__":
    main()
