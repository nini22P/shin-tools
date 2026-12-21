from __future__ import annotations

import argparse
import os
import shutil
import struct
import zlib
from dataclasses import dataclass
from typing import BinaryIO

SECTOR_SIZE = 0x800
LCG_MUL = 0x000343FD
LCG_ADD = 0x00269EC3
DVD_ID_OFFSET = 0x83071
PVD_VOL_SPACE_OFFSET = 16 * SECTOR_SIZE + 80

KNOWN_ROM_LBAS: dict[str, int] = {
    "HGRSMTRR": 0x445C0,
}


@dataclass(frozen=True)
class RomHeader:
    rom_lba: int
    version: int
    rom_sectors: int
    global_key: int

    @property
    def rom_offset(self) -> int:
        return self.rom_lba * SECTOR_SIZE

    @property
    def rom_size(self) -> int:
        return self.rom_sectors * SECTOR_SIZE


@dataclass(frozen=True)
class RomEntry:
    table_offset: int
    entry_offset: int
    path: str
    sector: int
    size: int


def xor_rom_header_piago(rom: bytes, global_key: int) -> bytes:
    buf = bytearray(rom)
    total = struct.unpack_from("<I", buf, 0x08)[0] * SECTOR_SIZE
    a1 = global_key
    limit = min(total, len(buf))
    for pos in range(0x10, limit):
        a1 = (a1 * LCG_MUL + LCG_ADD) & 0xFFFFFFFF
        buf[pos] ^= ((a1 >> 16) ^ a1) & 0xFF
    return bytes(buf)


def patch_rom_crc32(rom_bin: bytearray, target_crc: int) -> None:
    """Adjust the last 4 padding bytes so CRC32(rom_bin[0x10:]) matches target_crc.

    SLPM_669.13 verifies CRC32(ROM[0x10:]) == header[0x0C] (global_key).
    Compensating the trailing zeros preserves global_key so untouched files
    do not need to be re-encrypted.
    """
    cur = zlib.crc32(rom_bin[0x10:-4]) ^ 0xFFFFFFFF
    tgt = target_crc ^ 0xFFFFFFFF
    for _ in range(32):
        if tgt & 0x80000000:
            tgt = (((tgt ^ 0xEDB88320) << 1) | 1) & 0xFFFFFFFF
        else:
            tgt = (tgt << 1) & 0xFFFFFFFF
    rom_bin[-4:] = struct.pack("<I", tgt ^ cur)
    actual = zlib.crc32(rom_bin[0x10:]) & 0xFFFFFFFF
    if actual != target_crc:
        raise RuntimeError(f"CRC32 compensation failed: got 0x{actual:08X}, expected 0x{target_crc:08X}")


def xor_file_piago(data: bytes, global_key: int, sector_start: int) -> bytes:
    buf = bytearray(data)
    total = len(buf)
    for off in range(0, total, SECTOR_SIZE):
        sector = off // SECTOR_SIZE
        a1 = (sector_start + sector + global_key) & 0xFFFFFFFF
        a1 = (a1 * LCG_MUL + LCG_ADD) & 0xFFFFFFFF
        end = min(off + 0x10, total)
        for i in range(off, end):
            a1 = (a1 * LCG_MUL + LCG_ADD) & 0xFFFFFFFF
            buf[i] ^= (a1 ^ (a1 >> 16)) & 0xFF
    return bytes(buf)


def read_dvd_id(f: BinaryIO) -> str:
    f.seek(DVD_ID_OFFSET)
    return f.read(8).decode("ascii", errors="replace").strip("\x00 ")


def read_rom_header(f: BinaryIO) -> tuple[str, RomHeader]:
    dvd_id = read_dvd_id(f)
    if dvd_id not in KNOWN_ROM_LBAS:
        raise ValueError(f"Unsupported DVD ID: {dvd_id!r} (known: {sorted(KNOWN_ROM_LBAS)})")
    rom_lba = KNOWN_ROM_LBAS[dvd_id]
    f.seek(rom_lba * SECTOR_SIZE)
    raw = f.read(16)
    if raw[:4] != b"ROM ":
        raise ValueError(f"Expected 'ROM ' magic at LBA 0x{rom_lba:X}, got {raw[:4]!r}")
    version, rom_sectors, global_key = struct.unpack_from("<III", raw, 4)
    return dvd_id, RomHeader(rom_lba=rom_lba, version=version, rom_sectors=rom_sectors, global_key=global_key)


def read_decrypted_rom_table(f: BinaryIO, hdr: RomHeader) -> bytes:
    f.seek(hdr.rom_offset)
    return xor_rom_header_piago(f.read(hdr.rom_size), hdr.global_key)


def _read_cstr(data: bytes, offset: int) -> tuple[str, int]:
    end = data.index(0, offset)
    return data[offset:end].decode("shift_jis", errors="replace"), end + 1


def read_all_entries(rom_bin: bytes) -> dict[str, RomEntry]:
    """Walk sequential directory tables in ROM.BIN and return {posix_rel_path: RomEntry}."""
    entries: dict[str, RomEntry] = {}
    dir_paths: dict[tuple[int, int], str] = {}
    pos = 0x10
    table_idx = 0

    while pos + 4 <= len(rom_bin):
        num = struct.unpack_from("<I", rom_bin, pos)[0]
        if num == 0 or num > 100_000:
            break
        max_end = pos + 4 + num * 12
        if max_end > len(rom_bin):
            break

        # First pass: collect raw entries & determine this table's directory path
        raw_dirs: list[tuple[str, int, int]] = []
        raw_files: list[tuple[int, str, int, int]] = []
        ok = True
        for i in range(num):
            eoff = pos + 4 + i * 12
            name_off, f_sec, f_sz = struct.unpack_from("<III", rom_bin, eoff)
            is_dir = bool(name_off & 0x80000000)
            name_pos = pos + (name_off & 0x7FFFFFFF)
            if name_pos >= len(rom_bin):
                ok = False
                break
            try:
                name, end_pos = _read_cstr(rom_bin, name_pos)
            except ValueError:
                ok = False
                break
            if end_pos > max_end:
                max_end = end_pos
            if is_dir:
                raw_dirs.append((name, f_sec, f_sz))
            else:
                raw_files.append((eoff, name, f_sec, f_sz))

        if not ok:
            break

        if table_idx == 0:
            cur_dir = ""
        else:
            cur_dir = ""
            for dname, dsec, dsz in raw_dirs:
                if dname in (".", ""):
                    cur_dir = dir_paths.get((dsec, dsz), "")
                    break

        for dname, dsec, dsz in raw_dirs:
            if dname not in (".", "..", ""):
                sub_path = f"{cur_dir}/{dname}" if cur_dir else dname
                dir_paths[(dsec, dsz)] = sub_path

        for eoff, fname, f_sec, f_sz in raw_files:
            rel_path = f"{cur_dir}/{fname}" if cur_dir else fname
            entries[rel_path] = RomEntry(
                table_offset=pos,
                entry_offset=eoff,
                path=rel_path,
                sector=f_sec,
                size=f_sz,
            )

        table_idx += 1
        pos = (max_end + 15) & ~15

    return entries


def align_up_sectors(size: int) -> int:
    return (size + SECTOR_SIZE - 1) // SECTOR_SIZE


def collect_patch_files(patch_dir: str) -> list[tuple[str, str]]:
    """Return list of (posix_rel_path, abs_file_path) for every file under patch_dir."""
    if not os.path.isdir(patch_dir):
        raise NotADirectoryError(f"Patch directory not found: {patch_dir}")
    result: list[tuple[str, str]] = []
    for root, _, files in os.walk(patch_dir):
        for fname in sorted(files):
            abs_path = os.path.join(root, fname)
            rel_path = os.path.relpath(abs_path, patch_dir).replace("\\", "/")
            result.append((rel_path, abs_path))
    result.sort(key=lambda item: item[0])
    return result


def cmd_info(args: argparse.Namespace) -> None:
    with open(args.iso, "rb") as f:
        dvd_id, hdr = read_rom_header(f)
        rom_bin = read_decrypted_rom_table(f, hdr)
        entries = read_all_entries(rom_bin)
        f.seek(0, 2)
        iso_size = f.tell()

    root_files = sorted(e for e in entries.values() if "/" not in e.path)
    print(f"DVD ID     : {dvd_id}")
    print(f"ISO size   : {iso_size} bytes ({iso_size // SECTOR_SIZE} sectors)")
    print(f"ROM LBA    : 0x{hdr.rom_lba:X} (offset 0x{hdr.rom_offset:X})")
    print(f"ROM version: 0x{hdr.version:08X}")
    print(f"ROM table  : {hdr.rom_sectors} sectors ({hdr.rom_size} bytes)")
    print(f"Global key : 0x{hdr.global_key:08X}")
    print(f"Total files: {len(entries)} (root: {len(root_files)})")
    print("\nRoot files:")
    for e in root_files:
        print(f"  {e.path:<24} sec=0x{e.sector:06X}  size={e.size:>10}")


def cmd_extract(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    wanted: set[str] | None = None
    if args.files:
        wanted = {x.strip().replace("\\", "/") for x in args.files.split(",") if x.strip()}

    with open(args.iso, "rb") as f:
        dvd_id, hdr = read_rom_header(f)
        rom_bin = read_decrypted_rom_table(f, hdr)
        entries = read_all_entries(rom_bin)
        print(f"DVD ID={dvd_id}, ROM v0x{hdr.version:08X}, key=0x{hdr.global_key:08X}")

        extracted = 0
        if wanted is not None:
            missing = sorted(wanted - set(entries))
            if missing:
                raise KeyError(f"File(s) not found in ROM: {missing}")
            targets = [entries[p] for p in sorted(wanted)]
        else:
            targets = sorted(entries.values(), key=lambda e: e.path)

        for e in targets:
            f.seek(hdr.rom_offset + e.sector * SECTOR_SIZE)
            enc = f.read(e.size)
            dec = xor_file_piago(enc, hdr.global_key, e.sector)
            out_path = os.path.join(args.output_dir, *e.path.split("/"))
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "wb") as out:
                out.write(dec)
            if wanted is not None:
                print(f"  Extracted {e.path:<32} ({len(dec)} bytes, sec=0x{e.sector:X})")
            extracted += 1

    print(f"Done: extracted {extracted} file(s) to {args.output_dir}")


def cmd_replace(args: argparse.Namespace) -> None:
    patch_files = collect_patch_files(args.patch_dir)
    if not patch_files:
        raise ValueError(f"No files found in patch directory: {args.patch_dir}")

    target_iso = args.src_iso if args.in_place else args.out_iso
    if not args.in_place:
        if not target_iso:
            raise ValueError("Specify --out-iso PATH or --in-place")
        os.makedirs(os.path.dirname(os.path.abspath(target_iso)), exist_ok=True)
        print(f"Copying ISO -> {target_iso} ...")
        shutil.copyfile(args.src_iso, target_iso)

    with open(target_iso, "r+b") as f:
        dvd_id, hdr = read_rom_header(f)
        rom_bin = bytearray(read_decrypted_rom_table(f, hdr))
        entries = read_all_entries(bytes(rom_bin))
        print(f"Replacing {len(patch_files)} file(s) in {dvd_id} ({target_iso}) ...")

        missing = [rel for rel, _ in patch_files if rel not in entries]
        if missing:
            raise KeyError(f"File(s) not found in ROM: {missing}")

        f.seek(0, 2)
        iso_end = f.tell()
        if iso_end % SECTOR_SIZE != 0:
            pad = SECTOR_SIZE - (iso_end % SECTOR_SIZE)
            f.write(b"\x00" * pad)
            iso_end += pad

        for rel_path, abs_path in patch_files:
            entry = entries[rel_path]
            with open(abs_path, "rb") as rf:
                new_data = rf.read()
            new_size = len(new_data)
            old_alloc = align_up_sectors(entry.size) * SECTOR_SIZE
            new_alloc = align_up_sectors(new_size) * SECTOR_SIZE

            if new_alloc <= old_alloc:
                target_sector = entry.sector
                mode = "in-place"
            else:
                target_sector = (iso_end - hdr.rom_offset) // SECTOR_SIZE
                iso_end += new_alloc
                mode = "appended"

            enc = xor_file_piago(new_data, hdr.global_key, target_sector)
            f.seek(hdr.rom_offset + target_sector * SECTOR_SIZE)
            f.write(enc)
            pad_len = (old_alloc if mode == "in-place" else new_alloc) - new_size
            if pad_len > 0:
                f.write(b"\x00" * pad_len)

            struct.pack_into("<II", rom_bin, entry.entry_offset + 4, target_sector, new_size)
            print(
                f"  Replaced {rel_path:<32} ({mode}): "
                f"sec 0x{entry.sector:X} -> 0x{target_sector:X}, "
                f"size {entry.size} -> {new_size}"
            )

        patch_rom_crc32(rom_bin, hdr.global_key)
        enc_rom = xor_rom_header_piago(bytes(rom_bin), hdr.global_key)
        f.seek(hdr.rom_offset)
        f.write(enc_rom)

        total_sectors = iso_end // SECTOR_SIZE
        f.seek(PVD_VOL_SPACE_OFFSET)
        f.write(struct.pack("<I", total_sectors))
        f.write(struct.pack(">I", total_sectors))

    print(f"Done! Final ISO size: {iso_end} bytes ({total_sectors} sectors)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PS2 Higurashi Matsuri Kakera Asobi ROM/ISO tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Show ISO and ROM table information")
    p_info.add_argument("iso", help="Path to PS2 ISO")

    p_ext = sub.add_parser("extract", help="Extract files from PS2 ROM")
    p_ext.add_argument("iso", help="Path to PS2 ISO")
    p_ext.add_argument("output_dir", help="Output directory")
    p_ext.add_argument("--files", help="Comma-separated list of relative paths to extract (e.g. main.snr,logos/07th.pic)")

    p_rep = sub.add_parser("replace", help="Recursively replace ROM files from a patch directory")
    p_rep.add_argument("src_iso", help="Source PS2 ISO")
    p_rep.add_argument("patch_dir", help="Directory whose relative file paths mirror the ROM tree")
    p_rep.add_argument("--out-iso", help="Output patched ISO path")
    p_rep.add_argument("--in-place", action="store_true", help="Modify src_iso in place")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "info":
        cmd_info(args)
    elif args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "replace":
        cmd_replace(args)


if __name__ == "__main__":
    main()
