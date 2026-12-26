#!/usr/bin/env python3
"""Positive and negative fixtures for the ELF64 16 KiB + QDSP6 verifier."""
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
EM_HEXAGON = 164
EM_AARCH64 = 183


def make_elf(*, needed: str = "libc.so", bad_align: bool = False, dynamic_size: int = 64, include_strtab: bool = True, terminate: bool = True, executable: bool = False) -> bytes:
    endian = "<"; phoff, phentsize, phnum = 64, 56, 4; data = bytearray(512)
    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    data[:64] = struct.pack(endian + "16sHHIQQQIHHHHHH", ident, 2 if executable else 3, EM_AARCH64, 1, 0, phoff, 0, 0, 64, phentsize, phnum, 0, 0, 0)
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


def make_qdsp6_elf(*, machine: int = EM_HEXAGON, etype: int = 3) -> bytes:
    data = bytearray(128)
    ident = b"\x7fELF" + bytes([1, 1, 1]) + bytes(9)  # ELF32 little-endian
    data[:52] = struct.pack("<16sHHIIIIIHHHHHH", ident, etype, machine, 1, 0, 52, 0, 0, 52, 32, 0, 0, 0, 0)
    return bytes(data)


def run(*args: str | pathlib.Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(VERIFY), *[str(a) for a in args]], text=True, capture_output=True, check=False)


def assert_failure(text: str, *args: str | pathlib.Path) -> None:
    result = run(*args)
    assert result.returncode != 0 and text in result.stderr, result.stderr + result.stdout


def main() -> int:
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        valid = root / "libvalid.so"; valid.write_bytes(make_elf())
        result = run(valid); assert result.returncode == 0, result.stderr + result.stdout; assert "PT_LOAD aligns=[16384, 16384]" in result.stdout and "libc.so" in result.stdout
        executable = root / "linger-infer-bench"; executable.write_bytes(make_elf(executable=True)); assert run(executable).returncode == 0
        packer_dir = root / "scan_dir"; packer_dir.mkdir()
        (packer_dir / "liblinger_infer.so").write_bytes(make_elf())
        (packer_dir / "libggml-hexagon.so").write_bytes(make_elf(needed="liblinger_infer.so"))
        (packer_dir / "linger-infer-bench").write_bytes(make_elf(executable=True))
        (packer_dir / "linger-infer-pack-experts").write_bytes(make_elf(executable=True))
        dir_res = run(packer_dir)
        assert dir_res.returncode == 0 and "linger-infer-pack-experts" in dir_res.stdout and "libggml-hexagon.so" in dir_res.stdout, dir_res.stderr + dir_res.stdout
        (packer_dir / "linger-infer-pack-experts").write_bytes(make_elf(executable=True, bad_align=True))
        assert_failure("p_align=1", packer_dir)

        # Negative ARM64 ELF fixtures
        bad = root / "libabsolute.so"; bad.write_bytes(make_elf(needed="/tmp/libbad.so")); assert_failure("path DT_NEEDED", bad)
        bad = root / "libomp.so"; bad.write_bytes(make_elf(needed="libomp.so")); assert_failure("OpenMP DT_NEEDED", bad)
        bad = root / "libunaligned.so"; bad.write_bytes(make_elf(bad_align=True)); assert_failure("p_align=1", bad)
        bad = root / "libtruncated.so"; bad.write_bytes(make_elf(dynamic_size=47)); assert_failure("truncated PT_DYNAMIC entry", bad)
        bad = root / "libnostrtab.so"; bad.write_bytes(make_elf(include_strtab=False)); assert_failure("without DT_STRTAB", bad)
        bad = root / "libunterminated.so"; bad.write_bytes(make_elf(needed="libunterminated.so", terminate=False)); assert_failure("unterminated DT_NEEDED", bad)

        # QDSP6 separation fixtures: QDSP6 ELF32 inside lib/ MUST fail!
        mixed_lib = root / "mixed_lib"; mixed_lib.mkdir()
        (mixed_lib / "libggml-hexagon.so").write_bytes(make_elf(needed="liblinger_infer.so"))
        (mixed_lib / "libggml-htp-v79.so").write_bytes(make_qdsp6_elf())
        assert_failure("expected ELF64", mixed_lib)

        # Cleanly separated Hexagon package (lib/ ARM64 + htp/ QDSP6 v73-v85) MUST pass!
        hex_pkg = root / "hex_pkg"
        (hex_pkg / "lib").mkdir(parents=True)
        (hex_pkg / "htp").mkdir(parents=True)
        (hex_pkg / "lib" / "libggml-hexagon.so").write_bytes(make_elf(needed="liblinger_infer.so"))
        for arch in ("v73", "v75", "v79", "v81", "v85"):
            (hex_pkg / "htp" / f"libggml-htp-{arch}.so").write_bytes(make_qdsp6_elf())
        sep_res = run(hex_pkg / "lib", "--verify-qdsp6-dir", hex_pkg / "htp")
        assert sep_res.returncode == 0 and "e_machine=164" in sep_res.stdout, sep_res.stderr + sep_res.stdout

        # --exclude-dir htp on full staging root + --verify-qdsp6-dir MUST pass!
        combo_res = run(hex_pkg, "--exclude-dir", "htp", "--verify-qdsp6-dir", hex_pkg / "htp")
        assert combo_res.returncode == 0, combo_res.stderr + combo_res.stdout

        # Missing required arch in htp/ MUST fail!
        (hex_pkg / "htp" / "libggml-htp-v85.so").unlink()
        assert_failure("missing required QDSP6 skels", "--verify-qdsp6-dir", hex_pkg / "htp")

        # ARM64 ELF64 mistakenly placed inside htp/ MUST fail!
        (hex_pkg / "htp" / "libggml-htp-v85.so").write_bytes(make_elf())
        assert_failure("expected ELF32 little-endian QDSP6", "--verify-qdsp6-dir", hex_pkg / "htp")

    print("verify_elf_16k + QDSP6 separation fixtures passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
