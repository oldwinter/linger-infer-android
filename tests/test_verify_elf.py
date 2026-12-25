#!/usr/bin/env python3
"""Positive and negative fixtures for the ELF64 verifier's real offsets."""
from __future__ import annotations
import pathlib
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERIFY = ROOT / 'scripts' / 'verify_elf_16k.py'
PT_LOAD, PT_DYNAMIC, PT_NOTE = 1, 2, 4
DT_NULL, DT_NEEDED, DT_STRTAB = 0, 1, 5

def make_elf(*, absolute_needed: bool = False, bad_align: bool = False) -> bytes:
    endian = '<'
    phoff, phentsize, phnum = 64, 56, 4
    data = bytearray(512)
    ident = b'\x7fELF' + bytes([2, 1, 1]) + bytes(9)
    # Elf64_Ehdr: e_phoff is offset 32, e_phentsize 54, e_phnum 56.
    ehdr = struct.pack(endian + '16sHHIQQQIHHHHHH', ident, 3, 183, 1, 0, phoff, 0, 0, 64, phentsize, phnum, 0, 0, 0)
    data[:64] = ehdr
    def phdr(ptype: int, flags: int, offset: int, vaddr: int, filesz: int, align: int) -> bytes:
        return struct.pack(endian + 'IIQQQQQQ', ptype, flags, offset, vaddr, vaddr, filesz, filesz, align)
    # Two PT_LOAD segments, one PT_DYNAMIC non-load segment, and one PT_NOTE.
    data[phoff:phoff + phentsize] = phdr(PT_LOAD, 5, 0, 0, 256, 1 if bad_align else 16384)
    data[phoff + phentsize:phoff + 2 * phentsize] = phdr(PT_LOAD, 6, 256, 0x4000, 256, 16384)
    dynamic_offset = 288
    data[phoff + 2 * phentsize:phoff + 3 * phentsize] = phdr(PT_DYNAMIC, 6, dynamic_offset, 0x4020, 64, 8)
    data[phoff + 3 * phentsize:phoff + 4 * phentsize] = phdr(PT_NOTE, 4, 480, 0x40e0, 16, 4)
    string_offset = 400
    strings = (b'\0' + (b'/tmp/libbad.so' if absolute_needed else b'libc.so') + b'\0libm.so\0')
    data[string_offset:string_offset + len(strings)] = strings
    strtab_vaddr = 0x4000 + (string_offset - 256)
    dyn = [(DT_STRTAB, strtab_vaddr), (DT_NEEDED, 1), (DT_NEEDED, 1 + len(strings.split(b'\0')[1]) + 1), (DT_NULL, 0)]
    for i, item in enumerate(dyn):
        data[dynamic_offset + i * 16:dynamic_offset + (i + 1) * 16] = struct.pack(endian + 'qQ', *item)
    return bytes(data)

def run(path: pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(VERIFY), str(path)], text=True, capture_output=True, check=False)

def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        valid = root / 'libvalid.so'; valid.write_bytes(make_elf())
        result = run(valid)
        assert result.returncode == 0, result.stderr + result.stdout
        assert 'PT_LOAD aligns=[16384, 16384]' in result.stdout, result.stdout
        assert 'libc.so' in result.stdout and 'libm.so' in result.stdout, result.stdout
        bad_path = root / 'libabsolute.so'; bad_path.write_bytes(make_elf(absolute_needed=True))
        result = run(bad_path)
        assert result.returncode != 0 and 'path DT_NEEDED' in result.stderr, result.stderr
        bad_align = root / 'libunaligned.so'; bad_align.write_bytes(make_elf(bad_align=True))
        result = run(bad_align)
        assert result.returncode != 0 and 'p_align=1' in result.stderr, result.stderr
    print('verify_elf_16k fixtures passed')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
