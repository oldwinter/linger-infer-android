#!/usr/bin/env python3
"""Verify every Android arm64 shared object has 16 KiB PT_LOAD alignment."""
from __future__ import annotations
import argparse, pathlib, struct, sys

def verify(path: pathlib.Path) -> None:
    data = path.read_bytes()
    if len(data) < 64 or data[:4] != b'\x7fELF': raise ValueError(f'{path}: invalid ELF magic')
    if data[4] != 2 or data[5] not in (1, 2): raise ValueError(f'{path}: expected ELF64')
    endian = '<' if data[5] == 1 else '>'
    machine = struct.unpack_from(endian+'H', data, 18)[0]
    if machine != 183: raise ValueError(f'{path}: expected AArch64 e_machine=183, got {machine}')
    # Elf64_Ehdr places e_phoff at 32, e_phentsize at 54, and e_phnum at 56.
    # These fields are not contiguous, so do not unpack them as QHH at 32.
    phoff = struct.unpack_from(endian + 'Q', data, 32)[0]
    phentsize, phnum = struct.unpack_from(endian + 'HH', data, 54)
    if phentsize < 56 or not phnum: raise ValueError(f'{path}: invalid program header table')
    if phoff + phentsize * phnum > len(data): raise ValueError(f'{path}: program headers outside file')
    loads=[]; aligns=[]; dynamic=None
    for index in range(phnum):
        off=phoff+index*phentsize
        if off+56 > len(data): raise ValueError(f'{path}: truncated program header')
        ptype, flags, poff, vaddr, paddr, filesz, memsz, align = struct.unpack_from(endian+'IIQQQQQQ', data, off)
        if ptype == 1:
            if align < 16384 or align % 16384: raise ValueError(f'{path}: PT_LOAD[{index}] p_align={align}, expected 16384 multiple')
            loads.append((vaddr,poff,filesz)); aligns.append(align)
        elif ptype == 2: dynamic=(poff,filesz)
    if not loads: raise ValueError(f'{path}: no PT_LOAD segments')
    needed=[]
    if dynamic:
        off,size=dynamic
        strtab=None; needed_offsets=[]
        for pos in range(off, min(len(data),off+size), 16):
            tag,val=struct.unpack_from(endian+'qQ',data,pos)
            if tag == 0: break
            if tag == 1: needed_offsets.append(val)
            elif tag == 5: strtab=val
        def to_offset(address):
            for va,poff,fsz in loads:
                if va <= address < va+fsz: return address-va+poff
            raise ValueError(f'{path}: dynamic string table outside PT_LOAD')
        if strtab is not None:
            base=to_offset(strtab)
            for rel in needed_offsets:
                start=base+rel; end=data.find(b'\0',start)
                name=data[start:end].decode('utf-8','replace')
                if '/' in name: raise ValueError(f'{path}: absolute/path DT_NEEDED {name!r}')
                needed.append(name)
    print(f'OK {path}: AArch64 ELF64, PT_LOAD aligns={aligns}, DT_NEEDED={needed}')

def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument('path'); args=parser.parse_args(); root=pathlib.Path(args.path)
    files=[root] if root.is_file() else sorted(root.rglob('*.so'))
    if not files: raise SystemExit(f'{root}: no .so files found')
    for file in files: verify(file)
    return 0
if __name__=='__main__':
    try: raise SystemExit(main())
    except ValueError as exc: print(f'ERROR: {exc}',file=sys.stderr); raise SystemExit(1)
