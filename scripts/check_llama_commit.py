#!/usr/bin/env python3
import pathlib
import subprocess
expected = '0376b39f91ade6d482b3a863771cb18114c6fa9e'
root = pathlib.Path(__file__).resolve().parents[1]
actual = subprocess.check_output(['git', '-C', str(root / 'third_party/llama.cpp'), 'rev-parse', 'HEAD'], text=True).strip()
if actual != expected:
    raise SystemExit(f'llama.cpp submodule is {actual}, expected pinned MIT commit {expected}')
print(f'OK llama.cpp pinned at {actual}')
