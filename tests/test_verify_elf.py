#!/usr/bin/env python3
"""Positive and negative fixtures for the ELF64 verifier's real offsets."""
from __future__ import annotations
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERIFY = ROOT / "scripts" / "verify_elf_16k.py"
PT_LOAD, PT_DYNAMIC, PT_NOTE = 1, 2, 4
DT_NULL, DT_NEEDED, DT_STRTAB = 0, 1, 5

def make_elf(*, needed: str = "libc.so", bad_align: bool = False, dynamic_size: int = 64, include_strtab: bool = True, terminate: bool = True, executable: bool = False) -> bytes:
    endian = "<"; phoff, phentsize, phnum = 64, 56, 4; data = bytearray(512)
    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    data[:64] = struct.pack(endian + "16sHHIQQQIHHHHHH", ident, 2 if executable else 3, 183, 1, 0, phoff, 0, 0, 64, phentsize, phnum, 0, 0, 0)
    def phdr(ptype: int, flags: int, offset: int, vaddr: int, filesz: int, align: int) -> bytes:
        return struct.pack(endian + "IIQQQQQQ", ptype, flags, offset, vaddr, vaddr, filesz, filesz, align)
    data[phoff:phoff + phentsize] = phdr(PT_LOAD, 5, 0, 0, 256, 1 if bad_align else 16384)
    data[phoff + phentsize:phoff + 2 * phentsize] = phdr(PT_LOAD, 6, 256, 0x4000, 256, 16384)
    dynamic_offset = 288
    data[phoff + 2 * phentsize:phoff + 3 * phentsize] = phdr(PT_DYNAMIC, 6, dynamic_offset, 0x4020, dynamic_size, 8)
    data[phoff + 3 * phentsize:phoff + 4 * phentsize] = phdr(PT_NOTE, 4, 480, 0x40e0, 16, 4)
    strings = b"\0" + needed.encode() + (b"\0libm.so\0" if terminate else b"libm.so"); string_offset = 400; data[string_offset:] = b"X" * (len(data) - string_offset); data[string_offset:string_offset + len(strings)] = strings
    strtab_vaddr = 0x4000 + string_offset - 256
    dynamic = ([(DT_STRTAB, strtab_vaddr)] if include_strtab else []) + [(DT_NEEDED, 1), (DT_NULL, 0)]
    for index, item in enumerate(dynamic): data[dynamic_offset + index * 16:dynamic_offset + (index + 1) * 16] = struct.pack(endian + "qQ", *item)
    return bytes(data)

def run(path: pathlib.Path) -> subprocess.CompletedProcess[str]: return subprocess.run([sys.executable, str(VERIFY), str(path)], text=True, capture_output=True, check=False)
def assert_failure(path: pathlib.Path, text: str) -> None:
    result = run(path); assert result.returncode != 0 and text in result.stderr, result.stderr + result.stdout

def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        valid = root / "libvalid.so"; valid.write_bytes(make_elf())
        result = run(valid); assert result.returncode == 0, result.stderr + result.stdout; assert "PT_LOAD aligns=[16384, 16384]" in result.stdout and "libc.so" in result.stdout
        executable = root / "linger-infer-bench"; executable.write_bytes(make_elf(executable=True)); assert run(executable).returncode == 0
        packer_dir = root / "scan_dir"; packer_dir.mkdir()
        (packer_dir / "liblinger_infer.so").write_bytes(make_elf())
        (packer_dir / "linger-infer-bench").write_bytes(make_elf(executable=True))
        (packer_dir / "linger-infer-pack-experts").write_bytes(make_elf(executable=True))
        dir_res = run(packer_dir)
        assert dir_res.returncode == 0 and "linger-infer-pack-experts" in dir_res.stdout, dir_res.stderr + dir_res.stdout
        (packer_dir / "linger-infer-pack-experts").write_bytes(make_elf(executable=True, bad_align=True))
        assert_failure(packer_dir, "p_align=1")
        bad = root / "libabsolute.so"; bad.write_bytes(make_elf(needed="/tmp/libbad.so")); assert_failure(bad, "path DT_NEEDED")
        bad = root / "libomp.so"; bad.write_bytes(make_elf(needed="libomp.so")); assert_failure(bad, "OpenMP DT_NEEDED")
        bad = root / "libunaligned.so"; bad.write_bytes(make_elf(bad_align=True)); assert_failure(bad, "p_align=1")
        bad = root / "libtruncated.so"; bad.write_bytes(make_elf(dynamic_size=47)); assert_failure(bad, "truncated PT_DYNAMIC entry")
        bad = root / "libnostrtab.so"; bad.write_bytes(make_elf(include_strtab=False)); assert_failure(bad, "without DT_STRTAB")
        bad = root / "libunterminated.so"; bad.write_bytes(make_elf(needed="libunterminated.so", terminate=False)); assert_failure(bad, "unterminated DT_NEEDED")
    print("verify_elf_16k fixtures passed"); return 0
if __name__ == "__main__": raise SystemExit(main())
