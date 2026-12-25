#!/usr/bin/env python3
"""Ensure the Khronos Vulkan-Headers submodule stays on the CI-approved revision."""
from pathlib import Path
import subprocess
EXPECTED = '2cd90f9d20df57eac214c148f3aed885372ddcfe'
root = Path(__file__).resolve().parents[1]
actual = subprocess.check_output(['git', '-C', str(root / 'third_party/Vulkan-Headers'), 'rev-parse', 'HEAD'], text=True).strip()
if actual != EXPECTED:
    raise SystemExit(f'Vulkan-Headers is {actual}, expected locked commit {EXPECTED} (Vulkan 1.4.321)')
header = root / 'third_party/Vulkan-Headers/include/vulkan/vulkan.hpp'
if not header.is_file():
    raise SystemExit(f'missing Vulkan-Hpp header: {header}')
print(f'OK Vulkan-Headers 1.4.321 ({actual})')
