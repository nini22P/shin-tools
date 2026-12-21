from __future__ import annotations

import struct
import os
import argparse
import re
from dataclasses import dataclass
from PIL import Image
import imagequant

import lz77
import lz77_v0
import lzs2

_INDEX_RE = re.compile(r'(\d+)\s*->\s*(\d+)\s+"(.+)"')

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


def parse_index(index_path: str) -> list[tuple[int, int, str]]:
    entries: list[tuple[int, int, str]] = []
    if not os.path.isfile(index_path):
        return entries
    with open(index_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = _INDEX_RE.match(line)
            if m:
                entries.append((int(m.group(1)), int(m.group(2)), m.group(3)))
    return entries


def write_index(index_path: str, entries: list[tuple[int, int, str]]) -> None:
    with open(index_path, "w", encoding="utf-8") as f:
        for pos, vidx, name in entries:
            f.write(f'{pos:03d} -> {vidx:03d} "{name}"\n')


def _dir_has_index(d: str) -> bool:
    try:
        return os.path.isfile(os.path.join(d, "index.txt"))
    except OSError:
        return False


def _bgra_to_rgba(buf: bytearray) -> None:
    for i in range(0, len(buf), 4):
        buf[i], buf[i + 2] = buf[i + 2], buf[i]


def _rgba_to_bgra(buf: bytearray) -> None:
    for i in range(0, len(buf), 4):
        buf[i], buf[i + 2] = buf[i + 2], buf[i]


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
    lx = x & 31
    ly = y & 15
    swap = (((ly + 2) >> 2) & 1) * 4
    bx = (lx + swap) & 7
    by = (((ly & ~3) >> 1) + (ly & 1)) & 7
    byte_num = (lx >> 3) & 3
    nib = (ly >> 1) & 1
    off = (blk_ptr // 32) * 0x2000 + (br * 8 + by) * 256 + (bc * 8 + bx) * 4 + byte_num
    return off, nib


def _txa2_clut_slot_addr(cbp: int, count: int, i: int) -> int:
    if count == 256:
        # Standard PS2 GS CSM1 CLUT swizzle: swap bits 3 and 4 of palette index.
        si = (i & ~0x18) | ((i & 0x08) << 1) | ((i & 0x10) >> 1)
        cx = si & 15
        cy = si >> 4
        blk_ptr = cbp + ((cy >> 3) << 1) + (cx >> 3)
        bx = cx & 7
        by = cy & 7
    else:
        # PS2 GS 16-color CSM1 CLUT is 8x2 within a single block.
        blk_ptr = cbp
        bx = i & 7
        by = i >> 3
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
            ps2_a = min(0x80, (a * 128 + 127) // 255)
            vram[addr] = r
            vram[addr + 1] = g
            vram[addr + 2] = b
            vram[addr + 3] = ps2_a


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


def decode_txa2_texture(vram: bytes, entry: Txa2Entry) -> Image.Image:
    w, h = entry.width, entry.height
    img = Image.new("RGBA", (w, h))
    pixels: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * (w * h)
    if entry.psm == 0x13:
        clut = _read_txa2_clut(vram, entry.cbp, 256)
        for y in range(h):
            row = y * w
            for x in range(w):
                addr = _txa2_t8_addr(entry.tbp, entry.tbw, x, y)
                if addr < len(vram):
                    pixels[row + x] = clut[vram[addr]]
    elif entry.psm == 0x14:
        clut = _read_txa2_clut(vram, entry.cbp, 16)
        for y in range(h):
            row = y * w
            for x in range(w):
                addr, nib = _txa2_t4_addr(entry.tbp, entry.tbw, x, y)
                if addr < len(vram):
                    b = vram[addr]
                    pixels[row + x] = clut[(b >> 4) if nib else (b & 0x0F)]
    else:
        raise ValueError(f"Unsupported TXA2 PSM format: 0x{entry.psm:02X}")
    img.putdata(pixels)
    return img


def _quantize_for_palette(img: Image.Image, max_colors: int) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    if img.size[0] * img.size[1] > 0:
        colors = img.getcolors(maxcolors=max_colors)
        if colors is None:
            q_indices, q_pal = imagequant.quantize_raw_rgba_bytes(
                img.tobytes(),
                img.width,
                img.height,
                dithering_level=1.0,
                max_colors=max_colors,
            )
            pal = [
                (0, 0, 0, 0) if q_pal[i * 4 + 3] == 0 else (q_pal[i * 4], q_pal[i * 4 + 1], q_pal[i * 4 + 2], q_pal[i * 4 + 3])
                for i in range(max_colors)
            ]
            return pal, list(q_indices)

    raw = img.tobytes()
    pal_map: dict[tuple[int, int, int, int], int] = {}
    pal: list[tuple[int, int, int, int]] = []
    indices: list[int] = [0] * (img.width * img.height)

    for i in range(img.width * img.height):
        pos = i * 4
        r, g, b, a = raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]
        col = (0, 0, 0, 0) if a == 0 else (r, g, b, a)
        idx = pal_map.get(col)
        if idx is None:
            if len(pal) < max_colors:
                idx = len(pal)
                pal_map[col] = idx
                pal.append(col)
            else:
                idx = 0
        indices[i] = idx

    while len(pal) < max_colors:
        pal.append((0, 0, 0, 0))
    return pal, indices


def encode_txa2_texture(vram: bytearray, entry: Txa2Entry, img: Image.Image) -> None:
    if img.size != (entry.width, entry.height):
        raise ValueError(
            f"Size mismatch for '{entry.name}': got {img.width}x{img.height}, expected {entry.width}x{entry.height}"
        )
    max_colors = 256 if entry.psm == 0x13 else 16 if entry.psm == 0x14 else 0
    if max_colors == 0:
        raise ValueError(f"Unsupported TXA2 PSM format: 0x{entry.psm:02X}")

    palette, indices = _quantize_for_palette(img, max_colors)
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
                    if nib:
                        vram[addr] = (vram[addr] & 0x0F) | (val << 4)
                    else:
                        vram[addr] = (vram[addr] & 0xF0) | val


def decode_dict(data: bytes, w: int, h: int, do_swap: bool = True) -> bytearray:
    stride = (w + 3) & ~3

    palette_bytes = data[:1024]
    index_bytes = data[1024:1024 + stride * h]

    pixels = bytearray(w * h * 4)
    for row in range(h):
        row_offset = row * stride
        for col in range(w):
            idx = index_bytes[row_offset + col]
            pos = (row * w + col) * 4
            if do_swap:
                pixels[pos]     = palette_bytes[idx * 4 + 2]
                pixels[pos + 1] = palette_bytes[idx * 4 + 1]
                pixels[pos + 2] = palette_bytes[idx * 4]
                pixels[pos + 3] = palette_bytes[idx * 4 + 3]
            else:
                pixels[pos]     = palette_bytes[idx * 4]
                pixels[pos + 1] = palette_bytes[idx * 4 + 1]
                pixels[pos + 2] = palette_bytes[idx * 4 + 2]
                pixels[pos + 3] = palette_bytes[idx * 4 + 3]

    mask = data[1024 + stride * h:]
    if mask:
        for i in range(min(len(mask), w * h)):
            pixels[i * 4 + 3] = mask[i]

    for i in range(w * h):
        if pixels[i * 4 + 3] == 0:
            pixels[i * 4] = 0
            pixels[i * 4 + 1] = 0
            pixels[i * 4 + 2] = 0

    return pixels


def decode_diff(data: bytes, w: int, h: int, do_swap: bool = True) -> bytearray:
    stride = (4 * w + 15) & ~15

    pixels = bytearray(w * h * 4)
    row_bytes = w * 4

    pixels[0:row_bytes] = data[0:row_bytes]

    for row in range(1, h):
        prev_start = (row - 1) * row_bytes
        cur_start = row * row_bytes
        data_start = row * stride
        for i in range(row_bytes):
            pixels[cur_start + i] = (pixels[prev_start + i] + data[data_start + i]) & 0xFF

    if do_swap:
        _bgra_to_rgba(pixels)

    for i in range(w * h):
        if pixels[i * 4 + 3] == 0:
            pixels[i * 4] = 0
            pixels[i * 4 + 1] = 0
            pixels[i * 4 + 2] = 0

    return pixels


def detect_txa4_version(data: bytes) -> tuple[int, int, int]:
    file_size = len(data)
    val4 = struct.unpack_from('<I', data, 4)[0]
    val8 = struct.unpack_from('<I', data, 8)[0]

    if val8 == file_size:
        version = val4
        indexed = struct.unpack_from('<I', data, 12)[0]
        cnt = struct.unpack_from('<I', data, 16)[0]
        return version, indexed, cnt
    else:
        indexed = val8
        cnt = struct.unpack_from('<I', data, 12)[0]
        return 0, indexed, cnt


def detect_format(data: bytes) -> str | None:
    if data[:4] == b"LZS2":
        inner = lzs2.decompress(data)
        if inner[:4] == b"TXA2":
            return "LZS2 TXA2"
        return None
    if data[:4] == b"TXA2":
        return "TXA2"
    if data[:4] == b"TXA4":
        ver, _, _ = detect_txa4_version(data)
        if ver in (0, 1, 2):
            return f"TXA4 V{ver}"
    return None


def eligible_for_dict(img: Image.Image) -> bool:
    colors = img.getcolors(maxcolors=257)
    return colors is not None


def encode_dict(img: Image.Image, do_swap: bool = True) -> bytes:
    w, h = img.size
    stride = (w + 3) & ~3

    pixels = img.tobytes()

    palette_map: dict[tuple[int, ...], int] = {}
    palette_order: list[tuple[int, ...]] = []
    for y in range(h):
        for x in range(w):
            pos = (y * w + x) * 4
            color = (pixels[pos], pixels[pos + 1], pixels[pos + 2], pixels[pos + 3])
            if color[3] == 0:
                color = (0, 0, 0, 0)
            if color not in palette_map:
                palette_map[color] = len(palette_order)
                palette_order.append(color)

    while len(palette_order) < 256:
        palette_order.append((0, 0, 0, 0))

    palette_bytes = bytearray(1024)
    for i, (r, g, b, a) in enumerate(palette_order):
        if do_swap:
            palette_bytes[i * 4]     = b
            palette_bytes[i * 4 + 1] = g
            palette_bytes[i * 4 + 2] = r
        else:
            palette_bytes[i * 4]     = r
            palette_bytes[i * 4 + 1] = g
            palette_bytes[i * 4 + 2] = b
        palette_bytes[i * 4 + 3] = a

    index_bytes = bytearray(stride * h)
    for y in range(h):
        for x in range(w):
            pos = (y * w + x) * 4
            color = (pixels[pos], pixels[pos + 1], pixels[pos + 2], pixels[pos + 3])
            if color[3] == 0:
                color = (0, 0, 0, 0)
            index_bytes[y * stride + x] = palette_map[color]

    return bytes(palette_bytes + index_bytes)


def encode_diff(img: Image.Image, do_swap: bool = True) -> bytes:
    w, h = img.size
    stride = (4 * w + 15) & ~15

    pixels = bytearray(img.tobytes())
    for i in range(w * h):
        if pixels[i * 4 + 3] == 0:
            pixels[i * 4] = 0
            pixels[i * 4 + 1] = 0
            pixels[i * 4 + 2] = 0
    if do_swap:
        _rgba_to_bgra(pixels)

    encoded_bytes = bytearray(stride * h)
    row_bytes = w * 4

    encoded_bytes[0:row_bytes] = pixels[0:row_bytes]

    for row in range(1, h):
        prev_start = (row - 1) * row_bytes
        cur_start = row * row_bytes
        data_start = row * stride
        for i in range(row_bytes):
            encoded_bytes[data_start + i] = (pixels[cur_start + i] - pixels[prev_start + i]) & 0xFF

    return bytes(encoded_bytes)


def _decode_txa4_entries(data: bytes) -> tuple[int, bool, list[dict]]:
    version, indexed, count = detect_txa4_version(data)
    entry_hdr_size = 16 if version in (0, 1) else 20
    entries: list[dict] = []

    offset = 32
    for i in range(count):
        if version == 2:
            entry_len, virtual_idx, width, height, data_off, comp_size, decomp_size = \
                struct.unpack_from("<HHHHIII", data, offset)
        else:
            entry_len, virtual_idx, width, height, data_off, comp_size = \
                struct.unpack_from("<HHHHII", data, offset)
            if indexed:
                stride = (width + 3) & ~3
                decomp_size = 1024 + stride * height
            else:
                stride = (4 * width + 15) & ~15
                decomp_size = stride * height

        name_start = offset + entry_hdr_size
        name_end = name_start
        while data[name_end] != 0:
            name_end += 1
        name = data[name_start:name_end].decode('utf-8', errors='replace')

        entries.append({
            'idx': i, 'virtual_idx': virtual_idx, 'name': name,
            'width': width, 'height': height, 'data_offset': data_off,
            'comp_size': comp_size, 'decomp_size': decomp_size,
        })
        offset += entry_len
    return version, bool(indexed), entries


def _decode_txa4_image(data: bytes, version: int, indexed: bool, entry: dict) -> Image.Image:
    width, height = entry['width'], entry['height']
    comp_size, decomp_size = entry['comp_size'], entry['decomp_size']
    raw_size = comp_size if comp_size > 0 else decomp_size
    raw_data = data[entry['data_offset']:entry['data_offset'] + raw_size]

    if version == 0:
        dec_data = lz77_v0.decompress(raw_data) if comp_size > 0 else raw_data
    elif comp_size > 0:
        dec_data = lz77.decompress(raw_data, seek_bits=12, backseek_nbyte=2)
    else:
        dec_data = raw_data

    do_swap = version in (0, 1)
    if indexed:
        pixel_bytes = decode_dict(dec_data, width, height, do_swap)
    else:
        pixel_bytes = decode_diff(dec_data, width, height, do_swap)

    return Image.frombytes("RGBA", (width, height), bytes(pixel_bytes))


def _clear_old_pngs(output_dir: str) -> None:
    old_index_path = os.path.join(output_dir, "index.txt")
    for _, _, old_name in parse_index(old_index_path):
        old_png = os.path.join(output_dir, f"{old_name}.png")
        if os.path.isfile(old_png):
            os.remove(old_png)


def unpack_txa(file_path: str, output_dir: str) -> bool:
    with open(file_path, 'rb') as f:
        data = f.read()

    fmt = detect_format(data)
    if fmt is None:
        print(f"[skip] not a supported TXA/LZS2 file: {os.path.abspath(file_path)}")
        return False

    print(f"[{fmt}] {os.path.abspath(file_path)} -> {os.path.abspath(output_dir)}")
    os.makedirs(output_dir, exist_ok=True)
    _clear_old_pngs(output_dir)

    if fmt in ("LZS2 TXA2", "TXA2"):
        txa_data = lzs2.decompress(data) if fmt == "LZS2 TXA2" else data
        data_off, entries = parse_txa2_entries(txa_data)
        vram = txa_data[data_off:]
        write_index(
            os.path.join(output_dir, "index.txt"),
            [(i, e.idx, e.name) for i, e in enumerate(entries)],
        )
        for i, entry in enumerate(entries):
            print(f"  [{i:03}] {entry.name} ({entry.width}x{entry.height}, psm=0x{entry.psm:02X})")
            img = decode_txa2_texture(vram, entry)
            png_path = os.path.join(output_dir, f"{entry.name}.png")
            os.makedirs(os.path.dirname(png_path), exist_ok=True)
            img.save(png_path)
        return True

    version, indexed, entries = _decode_txa4_entries(data)
    write_index(
        os.path.join(output_dir, "index.txt"),
        [(e['idx'], e['virtual_idx'], e['name']) for e in entries],
    )
    for entry in entries:
        print(f"  [{entry['idx']:03}] {entry['name']} ({entry['width']}x{entry['height']})")
        img = _decode_txa4_image(data, version, indexed, entry)
        png_path = os.path.join(output_dir, f"{entry['name']}.png")
        os.makedirs(os.path.dirname(png_path), exist_ok=True)
        img.save(png_path)
    return True


def _pack_txa2(source_dir: str, output_path: str, orig_path: str, fmt: str) -> bool:
    with open(orig_path, "rb") as f:
        orig_raw = f.read()
    txa_data = bytearray(lzs2.decompress(orig_raw) if fmt == "LZS2 TXA2" else orig_raw)
    data_off, entries = parse_txa2_entries(bytes(txa_data))
    vram = bytearray(txa_data[data_off:])

    index_entries = parse_index(os.path.join(source_dir, "index.txt"))
    allowed_names = {name for _, _, name in index_entries} if index_entries else {e.name for e in entries}

    replaced = 0
    reused = 0
    print(f"[{fmt}] {os.path.abspath(source_dir)} -> {os.path.abspath(output_path)}  [{len(entries)} textures]")
    for i, entry in enumerate(entries):
        png_path = os.path.join(source_dir, f"{entry.name}.png")
        if entry.name in allowed_names and os.path.isfile(png_path):
            img = Image.open(png_path).convert("RGBA")
            encode_txa2_texture(vram, entry, img)
            replaced += 1
            print(f"  [{i:03}] {entry.name} ({entry.width}x{entry.height}) [replaced]")
        else:
            reused += 1
            print(f"  [{i:03}] {entry.name} ({entry.width}x{entry.height}) [kept orig]")

    txa_data[data_off:] = vram
    out_bytes = lzs2.compress(bytes(txa_data)) if fmt == "LZS2 TXA2" else bytes(txa_data)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(out_bytes)
    print(f"  Done: replaced={replaced}, kept={reused}, size={len(out_bytes)} bytes")
    return True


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
        return _pack_txa2(source_dir, output_path, orig_path, fmt)

    version, orig_indexed, orig_entries = _decode_txa4_entries(orig_raw)
    orig_by_name: dict[str, dict] = {e['name']: e for e in orig_entries}

    index_entries = parse_index(os.path.join(source_dir, "index.txt"))
    if not index_entries:
        index_entries = [(e['idx'], e['virtual_idx'], e['name']) for e in orig_entries]

    entries: list[tuple[int, int, str, Image.Image]] = []
    reused = 0
    for pos, vidx, name in index_entries:
        png_path = os.path.join(source_dir, f"{name}.png")
        if os.path.isfile(png_path):
            img = Image.open(png_path).convert("RGBA")
        elif name in orig_by_name:
            img = _decode_txa4_image(orig_raw, version, orig_indexed, orig_by_name[name])
            reused += 1
        else:
            print(f"[error] PNG not found and missing in orig: {png_path}")
            return False
        entries.append((pos, vidx, name, img))

    if not entries:
        print("[error] no entries to pack")
        return False

    entries.sort(key=lambda x: x[0])

    if version in (0, 1):
        for i, e in enumerate(entries):
            pos, vidx, name, img = e
            if not eligible_for_dict(img):
                img = imagequant.quantize_pil_image(img, dithering_level=1.0, max_colors=256).convert("RGBA")
                entries[i] = (pos, vidx, name, img)
        use_dict = True
        mode_str = "palette (quantized)"
    else:
        use_dict = all(eligible_for_dict(e[3]) for e in entries)
        mode_str = "palette" if use_dict else "diff"

    print(f"[{fmt}] {os.path.abspath(source_dir)} -> {os.path.abspath(output_path)}  [{mode_str}, {len(entries)} textures, kept={reused}]")

    entry_hdr_size = 16 if version in (0, 1) else 20

    head_size = 32
    for _, _, name, _ in entries:
        name_bytes = name.encode('utf-8')
        entry_size = entry_hdr_size + len(name_bytes) + 1
        entry_size = (entry_size + 3) & ~3
        head_size += entry_size
    head_size = (head_size + 15) & ~15

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(b'\x00' * head_size)

        entry_infos: list[dict[str, int | bytes]] = []
        max_decomp_size = 0

        do_swap = version in (0, 1)
        for i, (idx, virtual_idx, name, img) in enumerate(entries):
            pos = f.tell()
            aligned = (pos + 15) & ~15
            if aligned > pos:
                f.write(b'\x00' * (aligned - pos))
            data_offset = f.tell()

            if use_dict:
                enc_data = encode_dict(img, do_swap)
            else:
                enc_data = encode_diff(img, do_swap)

            decomp_size = len(enc_data)

            if version == 0:
                compressed = lz77_v0.compress(enc_data)
            else:
                compressed = lz77.compress(enc_data, offset_bits=12)
            comp_size = len(compressed)

            use_comp = comp_size < decomp_size

            entry_infos.append({
                'name_bytes': name.encode('utf-8'),
                'virtual_idx': virtual_idx,
                'width': img.width,
                'height': img.height,
                'data_offset': data_offset,
                'comp_size': comp_size if use_comp else 0,
                'decomp_size': decomp_size,
            })

            if use_comp:
                f.write(compressed)
            else:
                f.write(enc_data)

            max_decomp_size = max(max_decomp_size, decomp_size)
            print(f"  [{i:03}] {name} ({img.width}x{img.height})")

        file_size = f.tell()
        aligned_size = (file_size + 15) & ~15
        if aligned_size > file_size:
            f.write(b'\x00' * (aligned_size - file_size))
            file_size = aligned_size
        index_size = head_size - 32

        f.seek(0)
        if version == 0:
            header = struct.pack(
                "<IIIIIIII",
                0x34415854, file_size,
                1 if use_dict else 0, len(entries),
                max_decomp_size, 0, 0, 0,
            )
        else:
            header = struct.pack(
                "<IIIIIIII",
                0x34415854, version, file_size,
                1 if use_dict else 0, len(entries),
                max_decomp_size,
                index_size if version == 2 else 0, 0,
            )
        f.write(header)

        for info in entry_infos:
            name_bytes = info['name_bytes']
            total_size = entry_hdr_size + len(name_bytes) + 1
            aligned_size = (total_size + 3) & ~3
            padding = aligned_size - total_size

            if version in (0, 1):
                hdr = struct.pack(
                    "<HHHHII",
                    aligned_size, info['virtual_idx'],
                    info['width'], info['height'],
                    info['data_offset'], info['comp_size'],
                )
            else:
                hdr = struct.pack(
                    "<HHHHIII",
                    aligned_size, info['virtual_idx'],
                    info['width'], info['height'],
                    info['data_offset'], info['comp_size'],
                    info['decomp_size'],
                )
            f.write(hdr)
            f.write(name_bytes)
            f.write(b'\x00')
            if padding > 0:
                f.write(b'\x00' * padding)

    return True


def _find_orig_file(orig_root: str, rel: str) -> str | None:
    for ext in (".txa", ".lzs"):
        candidate = os.path.join(orig_root, f"{rel}{ext}")
        if os.path.isfile(candidate):
            return candidate
    return None


def unpack(args: argparse.Namespace) -> None:
    if not os.path.exists(args.input):
        print("path does not exist")
        return

    abs_input = os.path.abspath(args.input)

    if os.path.isfile(abs_input):
        name = os.path.splitext(os.path.basename(abs_input))[0]
        out_dir = args.output or os.path.join(os.path.dirname(abs_input), name)
        unpack_txa(abs_input, out_dir)

    elif os.path.isdir(abs_input):
        for root, _, files in os.walk(abs_input):
            for file in files:
                if file.lower().endswith((".txa", ".lzs")):
                    src = os.path.join(root, file)
                    name = os.path.splitext(file)[0]
                    if args.output:
                        rel = os.path.relpath(root, abs_input)
                        out_dir = os.path.join(args.output, rel, name) if rel != '.' else os.path.join(args.output, name)
                    else:
                        out_dir = os.path.join(root, name)
                    unpack_txa(src, out_dir)


def pack(args: argparse.Namespace) -> None:
    if not os.path.exists(args.input):
        print("path does not exist")
        return
    abs_input = os.path.abspath(args.input)
    if not os.path.isdir(abs_input):
        print("[error] input must be a directory (containing index.txt and PNG files)")
        return
    if not os.path.exists(args.orig):
        print(f"[error] --orig path does not exist: {args.orig}")
        return

    abs_orig = os.path.abspath(args.orig)
    is_single = args.output.lower().endswith(('.txa', '.lzs'))

    if is_single:
        if not os.path.isfile(abs_orig):
            print(f"[error] --orig must be a file when output is a single file: {abs_orig}")
            return
        pack_txa(abs_input, args.output, orig_path=abs_orig)
        return

    if not os.path.isdir(abs_orig):
        print(f"[error] --orig must be a directory for batch packing: {abs_orig}")
        return

    found = False
    for root, _, _ in os.walk(abs_input):
        if _dir_has_index(root):
            rel = os.path.relpath(root, abs_input)
            orig_file = _find_orig_file(abs_orig, rel)
            if orig_file is None:
                print(f"[skip] original file not found for {rel}")
                continue
            ext = os.path.splitext(orig_file)[1]
            out_path = os.path.join(args.output, f"{rel}{ext}")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            pack_txa(root, out_path, orig_path=orig_file)
            found = True
    if not found:
        print("[error] no directories with index.txt (and matching --orig) found")


def main() -> None:
    parser = argparse.ArgumentParser(description="TXA / LZS2 TXA2 tool")
    sub = parser.add_subparsers(dest="command", required=True)

    unpack_parser = sub.add_parser("unpack", help="Extract PNGs from a TXA or LZS2 TXA2 file")
    unpack_parser.add_argument("-i", "--input", required=True, help="Input .txa/.lzs file or directory")
    unpack_parser.add_argument("-o", "--output", required=True, help="Output directory")

    pack_parser = sub.add_parser("pack", help="Pack PNGs into TXA/LZS2 TXA2 file(s)")
    pack_parser.add_argument("-i", "--input", required=True, help="Directory with index.txt, or parent of subdirectories to batch")
    pack_parser.add_argument("-o", "--output", required=True, help="Output .txa/.lzs path (single) or directory (batch)")
    pack_parser.add_argument("--orig", required=True, help="Original .txa/.lzs file (single) or directory (batch); auto-detects format and supplies missing PNGs")

    args = parser.parse_args()

    if args.command == "unpack":
        unpack(args)
    elif args.command == "pack":
        pack(args)


if __name__ == "__main__":
    main()
