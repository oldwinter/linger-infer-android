#!/usr/bin/env python3
"""Fail-closed ELF64 AArch64 16 KiB PT_LOAD, DT_NEEDED, and QDSP6 skel verifier."""
from __future__ import annotations
import argparse
import pathlib
import struct
import sys

PT_LOAD, PT_DYNAMIC = 1, 2
DT_NULL, DT_NEEDED, DT_STRTAB, DT_STRSZ = 0, 1, 5, 10
EM_HEXAGON = 164
EM_AARCH64 = 183
EXPECTED_HTP_SKELS = (
    "libggml-htp-v73.so",
    "libggml-htp-v75.so",
    "libggml-htp-v79.so",
    "libggml-htp-v81.so",
    "libggml-htp-v85.so",
)


def verify(path: pathlib.Path) -> None:
    data = path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise ValueError(f"{path}: invalid ELF magic")
    if data[4] != 2 or data[5] not in (1, 2):
        raise ValueError(f"{path}: expected ELF64 (got class={data[4]}; QDSP6 DSP skels must live in htp/, never lib/)")
    endian = "<" if data[5] == 1 else ">"
    machine = struct.unpack_from(endian + "H", data, 18)[0]
    if machine != EM_AARCH64:
        raise ValueError(f"{path}: expected AArch64 e_machine={EM_AARCH64}, got {machine}")
    phoff = struct.unpack_from(endian + "Q", data, 32)[0]
    phentsize, phnum = struct.unpack_from(endian + "HH", data, 54)
    if phentsize < 56 or phnum == 0:
        raise ValueError(f"{path}: invalid program header table (phnum={phnum}, phentsize={phentsize})")
    if phoff > len(data) or phoff + phentsize * phnum > len(data):
        raise ValueError(f"{path}: program headers outside file")

    loads: list[tuple[int, int, int]] = []
    aligns: list[int] = []
    dynamic: tuple[int, int] | None = None
    for index in range(phnum):
        off = phoff + index * phentsize
        if off + 56 > len(data):
            raise ValueError(f"{path}: truncated program header {index}")
        ptype, _flags, poff, vaddr, _paddr, filesz, memsz, align = struct.unpack_from(endian + "IIQQQQQQ", data, off)
        if poff + filesz > len(data) and ptype in (PT_LOAD, PT_DYNAMIC):
            raise ValueError(f"{path}: program segment {index} outside file")
        if ptype == PT_LOAD:
            if align < 16384 or align % 16384:
                raise ValueError(f"{path}: PT_LOAD[{index}] p_align={align}, expected 16384 multiple")
            loads.append((vaddr, poff, filesz)); aligns.append(align)
        elif ptype == PT_DYNAMIC:
            dynamic = (poff, filesz)
    if not loads:
        raise ValueError(f"{path}: no PT_LOAD segments")

    needed_offsets: list[int] = []
    strtab: int | None = None
    strsz: int | None = None
    if dynamic is not None:
        dynamic_offset, dynamic_size = dynamic
        if dynamic_size == 0 or dynamic_offset + dynamic_size > len(data):
            raise ValueError(f"{path}: truncated PT_DYNAMIC")
        found_null = False
        for off in range(dynamic_offset, dynamic_offset + dynamic_size, 16):
            if off + 16 > dynamic_offset + dynamic_size:
                raise ValueError(f"{path}: truncated PT_DYNAMIC entry")
            tag, value = struct.unpack_from(endian + "qQ", data, off)
            if tag == DT_NULL:
                found_null = True; break
            if tag == DT_NEEDED: needed_offsets.append(value)
            elif tag == DT_STRTAB: strtab = value
            elif tag == DT_STRSZ: strsz = value
        if not found_null:
            raise ValueError(f"{path}: PT_DYNAMIC has no DT_NULL terminator")

    def vaddr_to_offset(address: int) -> int:
        for segment_vaddr, segment_offset, segment_size in loads:
            if segment_vaddr <= address < segment_vaddr + segment_size:
                candidate = address - segment_vaddr + segment_offset
                if candidate < len(data): return candidate
        raise ValueError(f"{path}: dynamic address {address:#x} is outside PT_LOAD file data")

    if needed_offsets and strtab is None:
        raise ValueError(f"{path}: DT_NEEDED entries exist without DT_STRTAB")

    def read_dyn_string(relative: int) -> str:
        assert strtab is not None
        start = vaddr_to_offset(strtab) + relative
        if start < 0 or start >= len(data):
            raise ValueError(f"{path}: DT_NEEDED string offset outside file")
        string_limit = len(data)
        if strsz is not None:
            table_start = vaddr_to_offset(strtab)
            if strsz > len(data) - table_start:
                raise ValueError(f"{path}: DT_STRSZ exceeds file")
            string_limit = table_start + strsz
        end = data.find(b"\0", start, string_limit)
        if end == -1:
            raise ValueError(f"{path}: unterminated DT_NEEDED string")
        return data[start:end].decode("utf-8", "replace")

    needed = [read_dyn_string(offset) for offset in needed_offsets]
    for dependency in needed:
        if "/" in dependency:
            raise ValueError(f"{path}: absolute/path DT_NEEDED {dependency!r}")
        if dependency == "libomp.so" or dependency.startswith("libomp.so."):
            raise ValueError(f"{path}: forbidden OpenMP DT_NEEDED {dependency!r}")
    print(f"OK {path}: AArch64 ELF64, PT_LOAD aligns={aligns}, DT_NEEDED={needed}")


def verify_qdsp6_skel(path: pathlib.Path) -> None:
    data = path.read_bytes()
    if len(data) < 52 or data[:4] != b"\x7fELF":
        raise ValueError(f"{path}: invalid ELF magic for QDSP6 skel")
    if data[4] != 1 or data[5] != 1:
        raise ValueError(f"{path}: expected ELF32 little-endian QDSP6 skel (got class={data[4]}, data={data[5]})")
    etype, machine = struct.unpack_from("<HH", data, 16)
    if machine != EM_HEXAGON:
        raise ValueError(f"{path}: expected Hexagon QDSP6 e_machine={EM_HEXAGON}, got {machine}")
    if etype != 3:
        raise ValueError(f"{path}: expected ET_DYN (3) QDSP6 shared skel, got e_type={etype}")
    print(f"OK {path}: Hexagon QDSP6 ELF32 ET_DYN (e_machine={machine})")


def verify_qdsp6_dir(htp_dir: pathlib.Path) -> None:
    if not htp_dir.is_dir():
        raise ValueError(f"{htp_dir}: QDSP6 htp directory does not exist")
    found = sorted(p for p in htp_dir.glob("*.so") if p.is_file())
    if not found:
        raise ValueError(f"{htp_dir}: no QDSP6 .so skels found")
    found_names = {p.name for p in found}
    missing = [name for name in EXPECTED_HTP_SKELS if name not in found_names]
    if missing:
        raise ValueError(f"{htp_dir}: missing required QDSP6 skels: {missing}")
    for skel in found:
        verify_qdsp6_skel(skel)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", help="ARM64 ELF file or directory to verify")
    parser.add_argument("--verify-qdsp6-dir", type=pathlib.Path, help="Verify separated QDSP6 HTP v73-v85 skel directory")
    parser.add_argument("--exclude-dir", action="append", default=[], help="Subdirectory names to skip during ARM64 scan")
    args = parser.parse_args()
    if not args.path and not args.verify_qdsp6_dir:
        raise SystemExit("ERROR: pass an ARM64 path and/or --verify-qdsp6-dir")

    if args.path:
        root = pathlib.Path(args.path)
        exclude = set(args.exclude_dir)
        if root.is_file():
            files = [root]
        else:
            files = [
                p for p in sorted(root.rglob("*.so"))
                if not any(part in exclude for part in p.relative_to(root).parts[:-1])
            ]
            for exe_name in ("linger-infer-bench", "linger-infer-pack-experts"):
                exe_path = root / exe_name
                if exe_path.is_file():
                    files.append(exe_path)
        if not files:
            raise SystemExit(f"{root}: no ELF files found")
        for file in files:
            verify(file)

    if args.verify_qdsp6_dir:
        verify_qdsp6_dir(args.verify_qdsp6_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, struct.error, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
