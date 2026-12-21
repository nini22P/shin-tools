from __future__ import annotations

import struct


def decompress_raw(src: bytes, uncomp_size: int) -> bytes:
    """Decompress a raw LZS2 stream (12-bit distance, 4-bit length+3, LSB-first flags)."""
    out = bytearray()
    ip = 0
    end = len(src)
    while ip < end and len(out) < uncomp_size:
        flags = src[ip]
        ip += 1
        for bit in range(8):
            if ip >= end or len(out) >= uncomp_size:
                break
            if ((flags >> bit) & 1) == 0:
                out.append(src[ip])
                ip += 1
            else:
                if ip + 1 >= end:
                    break
                b0 = src[ip]
                b1 = src[ip + 1]
                ip += 2
                length = (b0 & 0x0F) + 3
                dist = (((b0 & 0xF0) << 4) | b1) + 1
                for _ in range(length):
                    if len(out) >= uncomp_size:
                        break
                    out.append(out[-dist])
    return bytes(out)


def compress_raw(raw: bytes) -> bytes:
    """Compress raw bytes into a raw LZS2 stream (without the 16-byte container header)."""
    n = len(raw)
    out = bytearray()
    pos = 0
    window = 4096
    max_len = 18
    head: dict[bytes, int] = {}

    while pos < n:
        flag_pos = len(out)
        out.append(0)
        flags = 0
        for bit in range(8):
            if pos >= n:
                break
            best_len = 0
            best_dist = 0
            if pos + 3 <= n:
                key = raw[pos:pos + 3]
                prev = head.get(key)
                head[key] = pos
                if prev is not None and 1 <= pos - prev <= window:
                    limit = min(max_len, n - pos)
                    match_len = 3
                    while match_len < limit and raw[prev + match_len] == raw[pos + match_len]:
                        match_len += 1
                    best_len = match_len
                    best_dist = pos - prev

            if best_len >= 3:
                flags |= 1 << bit
                d = best_dist - 1
                b0 = ((d >> 4) & 0xF0) | (best_len - 3)
                b1 = d & 0xFF
                out.append(b0)
                out.append(b1)
                for k in range(1, best_len):
                    if pos + k + 3 <= n:
                        head[raw[pos + k:pos + k + 3]] = pos + k
                pos += best_len
            else:
                out.append(raw[pos])
                pos += 1
        out[flag_pos] = flags

    return bytes(out)


def decompress(src: bytes) -> bytes:
    """Decompress an LZS2 container (16-byte header + raw LZS2 stream)."""
    if src[:4] != b"LZS2":
        raise ValueError(f"Expected LZS2 magic, got {src[:4]!r}")
    comp_size, uncomp_size = struct.unpack_from("<II", src, 0x04)
    return decompress_raw(src[0x10:0x10 + comp_size], uncomp_size)


def compress(raw: bytes) -> bytes:
    """Compress raw bytes into an LZS2 container (16-byte header + raw LZS2 stream)."""
    body = compress_raw(raw)
    header = struct.pack("<4sIII", b"LZS2", len(body), len(raw), 0)
    return header + body
