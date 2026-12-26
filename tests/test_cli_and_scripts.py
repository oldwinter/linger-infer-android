#!/usr/bin/env python3
"""End-to-end CLI, packer, bench JSON schema, and ADB script tests for v0.3.0."""
from __future__ import annotations

import json
import pathlib
import shlex
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD_DIR = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "build"
LLAMA_ENABLED = (sys.argv[2].upper() == "ON") if len(sys.argv) > 2 else False
BENCH = BUILD_DIR / "linger-infer-bench"
PACKER = BUILD_DIR / "linger-infer-pack-experts"
ADB_BENCH = ROOT / "scripts" / "adb-bench.sh"
DIMENSITY_BENCH = ROOT / "scripts" / "bench_dimensity_adb.sh"
SNAPDRAGON_BENCH = ROOT / "scripts" / "bench_snapdragon_adb.sh"


def write_synthetic_gguf(path: pathlib.Path, bad_layer_name: bool = False) -> None:
    def gguf_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    layer_prefix = "blk.99999999999999999999999" if bad_layer_name else "blk.0"
    tensors = [
        (f"{layer_prefix}.ffn_gate_exps.weight", (32, 8, 2), bytes([1] * (32 * 8 * 2 * 4))),
        (f"{layer_prefix}.ffn_up_exps.weight", (32, 8, 2), bytes([2] * (32 * 8 * 2 * 4))),
        (f"{layer_prefix}.ffn_down_exps.weight", (8, 32, 2), bytes([3] * (8 * 32 * 2 * 4))),
    ]
    align = 32
    rel = 0
    offsets = []
    for _, _, raw in tensors:
        offsets.append(rel)
        rel += len(raw)
        if rel % align:
            rel += align - (rel % align)

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), 1)
    buf += gguf_str("general.alignment") + struct.pack("<II", 4, align)
    for (name, dims, _), off in zip(tensors, offsets):
        buf += gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", 0, off)  # F32
    while len(buf) % align:
        buf.append(0)
    data_start = len(buf)
    buf += bytes(rel)
    for (_, _, raw), off in zip(tensors, offsets):
        buf[data_start + off : data_start + off + len(raw)] = raw
    path.write_bytes(bytes(buf))


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=False)


def main() -> int:
    # 1. Bash syntax + help + dry-run checks for all ADB scripts
    res = run(["bash", "-n", str(ADB_BENCH), str(DIMENSITY_BENCH), str(SNAPDRAGON_BENCH)])
    assert res.returncode == 0, res.stderr

    res = run(["bash", str(ADB_BENCH), "--help"])
    assert res.returncode == 0 and "minicpm5-15b" in res.stdout, res.stdout + res.stderr

    res = run(["bash", str(SNAPDRAGON_BENCH), "--help"])
    assert res.returncode == 0 and "snapdragon-8-elite" in res.stdout and "--compare-backends" in res.stdout, res.stdout + res.stderr

    res = run([
        "bash", str(SNAPDRAGON_BENCH), "--dry-run",
        "--preset", "snapdragon-8-elite",
        "--model", "qwen4_split1.gguf",
        "--engram-ple", "qwen4_split2.gguf",
        "--compare-backends",
        "--test-safe-mode",
        "--json-out", "sd_report.json",
    ])
    assert res.returncode == 0, res.stderr
    sd_lines = [shlex.split(line) for line in res.stdout.strip().splitlines()]
    sd_remote_tokens = [
        shlex.split(tokens[-1])
        for tokens in sd_lines
        if len(tokens) >= 3 and tokens[1] == "shell"
    ]
    sd_remote_flat = [tok for cmd in sd_remote_tokens for tok in cmd]
    assert "libggml-hexagon.so" in res.stdout, res.stdout
    assert any(t.startswith("ADSP_LIBRARY_PATH=/data/local/tmp/linger-infer-htp/htp;/vendor/lib/rfsa/adsp") for t in sd_remote_flat), res.stdout
    assert "GGML_HEXAGON_LIBHTP_DIR=/data/local/tmp/linger-infer-htp/htp" in sd_remote_flat, res.stdout
    assert "GGML_HEXAGON_DEVICES=HTP0:0,HTP0:1" in sd_remote_flat, res.stdout
    assert "--probe-hardware" in sd_remote_flat, res.stdout
    assert "--reset-htp-safe-mode" in sd_remote_flat, res.stdout
    assert "--backend" in sd_remote_flat and "htp" in sd_remote_flat and "vulkan" in sd_remote_flat and "cpu" in sd_remote_flat, res.stdout
    # Vulkan and CPU runs in --compare-backends must not be polluted with HTP device overrides
    for cmd_tokens in sd_remote_tokens:
        if "--backend" in cmd_tokens:
            b_idx = cmd_tokens.index("--backend")
            mode = cmd_tokens[b_idx + 1]
            if mode in ("vulkan", "cpu"):
                assert not any(t.startswith("GGML_HEXAGON_DEVICES=") for t in cmd_tokens), cmd_tokens
            elif mode == "htp":
                assert "GGML_HEXAGON_DEVICES=HTP0:0,HTP0:1" in cmd_tokens, cmd_tokens
    assert "pull /data/local/tmp/linger-infer-htp/bench_htp.json sd_report_htp.json" in res.stdout, res.stdout
    assert "pull /data/local/tmp/linger-infer-htp/bench_vulkan.json sd_report_vulkan.json" in res.stdout, res.stdout
    assert "pull /data/local/tmp/linger-infer-htp/bench_cpu.json sd_report_cpu.json" in res.stdout, res.stdout

    res = run([
        "bash", str(ADB_BENCH), "--dry-run",
        "--preset", "minicpm5-15b",
        "--model", "minicpm5.gguf",
        "--experts-dir", "experts_pack",
        "--park-test-mb", "1024",
        "--json-out", "out.json",
    ])
    assert res.returncode == 0, res.stderr
    lines = [shlex.split(line) for line in res.stdout.strip().splitlines()]
    remote_cmds = [tokens[-1] for tokens in lines if len(tokens) >= 3 and tokens[1] == "shell"]
    remote_joined = "\n".join(remote_cmds)
    assert "KMP_AFFINITY=disabled" in remote_joined, res.stdout
    assert "--preset minicpm5-15b" in remote_joined, res.stdout
    assert "--ram-budget-mb 2560" in remote_joined, res.stdout
    assert "--park-test-mb 1024" in remote_joined, res.stdout
    assert "libggml-hexagon.so" not in res.stdout, res.stdout
    assert "pull /data/local/tmp/linger-infer/bench_report.json out.json" in res.stdout

    # [P3-3] adb-bench.sh --backend htp / --htp-runtime-dir pushes libggml-hexagon.so + sets ADSP env
    res = run([
        "bash", str(ADB_BENCH), "--dry-run",
        "--backend", "htp",
        "--htp-runtime-dir", "local_htp_skels",
        "--model", "qwen4.gguf",
    ])
    assert res.returncode == 0, res.stderr
    assert "push build-android/libggml-hexagon.so /data/local/tmp/linger-infer/libggml-hexagon.so" in res.stdout, res.stdout
    assert "push local_htp_skels/. /data/local/tmp/linger-infer/htp/" in res.stdout, res.stdout
    htp_adb_lines = [shlex.split(line) for line in res.stdout.strip().splitlines()]
    htp_adb_remote = [
        tok
        for tokens in htp_adb_lines
        if len(tokens) >= 3 and tokens[1] == "shell"
        for tok in shlex.split(tokens[-1])
    ]
    assert "GGML_HEXAGON_LIBHTP_DIR=/data/local/tmp/linger-infer/htp" in htp_adb_remote, res.stdout
    assert any(t.startswith("ADSP_LIBRARY_PATH=/data/local/tmp/linger-infer/htp;") for t in htp_adb_remote), res.stdout
    assert "--backend" in htp_adb_remote and "htp" in htp_adb_remote, res.stdout

    res = run([
        "bash", str(ADB_BENCH), "--dry-run",
        "--preset", "qwen4-35b-a3b",
        "--model", "qwen4.gguf",
        "--engram-ple", "qwen4_ple.gguf",
        "--draft", "dflash2.gguf",
        "--speculative", "dflash2",
    ])
    assert res.returncode == 0, res.stderr
    lines = [shlex.split(line) for line in res.stdout.strip().splitlines()]
    remote_joined = "\n".join(tokens[-1] for tokens in lines if len(tokens) >= 3 and tokens[1] == "shell")
    assert "--engram-ple /data/local/tmp/linger-infer/engram.ple" in remote_joined, res.stdout
    assert "--draft /data/local/tmp/linger-infer/draft.gguf" in remote_joined, res.stdout
    assert "--speculative dflash2" in remote_joined, res.stdout

    # Backwards-compatible v0.1 positional invocation of bench_dimensity_adb.sh
    res = run(["bash", str(DIMENSITY_BENCH), "--dry-run", "spark.gguf", "SER123", "--max-tokens", "64"])
    assert res.returncode == 0, res.stderr
    lines = [shlex.split(line) for line in res.stdout.strip().splitlines()]
    remote_joined = "\n".join(tokens[-1] for tokens in lines if len(tokens) >= 5 and tokens[3] == "shell")
    assert "adb -s SER123" in res.stdout and "--max-tokens 64" in remote_joined, res.stdout

    # 2. linger-infer-bench --dry-run, --probe-hardware, and --reset-htp-safe-mode CLI checks
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        json_out = root / "dry_report.json"
        res = run([
            str(BENCH), "--dry-run",
            "--preset", "qwen4-35b-a3b",
            "--model", "qwen4.gguf",
            "--park-test-mb", "512",
            "--json-out", str(json_out),
        ])
        assert res.returncode == 0, res.stderr + res.stdout
        report = json.loads(res.stdout.strip())
        assert json.loads(json_out.read_text()) == report
        required_keys = [
            "engine_version", "abi_version", "ttft_ms",
            "prefill_tok_per_sec", "decode_tok_per_sec",
            "flash_moe_cache_hit_rate", "io_stall_ms", "resident_experts_mb",
            "spec_accept_rate", "park_elapsed_ms", "park_freed_mb",
            "peak_rss_mb", "peak_pss_mb", "lossless_check",
            "htp_arch_detected", "htp_safe_mode_tripped", "htp_sessions_active",
        ]
        for key in required_keys:
            assert key in report, f"missing key {key} in bench JSON report"
        assert report["engine_version"] == "0.3.0"
        assert report["abi_version"] == 3
        assert report["ram_budget_mb"] == 3072
        assert report["lossless_check"] == "dry_run"

        # Verify persistent HTP safe-mode trip & CLI reset end-to-end
        htp_dir = root / "htp_state"
        htp_dir.mkdir()
        (htp_dir / ".linger_htp_probe.sentinel").write_text("PROBING:777:simulated_crash\n")
        res = run([str(BENCH), "--probe-hardware", "--htp-runtime-dir", str(htp_dir)])
        assert res.returncode == 0, res.stderr + res.stdout
        tripped = json.loads(res.stdout.strip())
        assert tripped["htp_safe_mode_tripped"] is True
        assert tripped["htp_available"] is False
        assert tripped["htp_arch_detected"] == "none"

        res = run([str(BENCH), "--reset-htp-safe-mode", "--htp-runtime-dir", str(htp_dir)])
        assert res.returncode == 0, res.stderr + res.stdout
        reset_js = json.loads(res.stdout.strip())
        assert reset_js["ok"] is True and reset_js["action"] == "reset_htp_safe_mode"
        assert not (htp_dir / ".linger_htp_probe.sentinel").exists()

        res = run([str(BENCH), "--probe-hardware", "--htp-runtime-dir", str(htp_dir)])
        assert res.returncode == 0, res.stderr + res.stdout
        cleared = json.loads(res.stdout.strip())
        assert cleared["htp_safe_mode_tripped"] is False

        # 3. linger-infer-pack-experts pack -> verify -> tamper reject + overflow reject
        gguf = root / "moe.gguf"
        write_synthetic_gguf(gguf)
        pack_dir = root / "lfme_out"
        res = run([str(PACKER), "--input", str(gguf), "--output", str(pack_dir), "--alignment", "16384"])
        assert res.returncode == 0, res.stderr + res.stdout
        packed = json.loads(res.stdout.strip())
        assert packed["ok"] is True and packed["alignment"] == 16384 and packed["total_slots"] == 2

        res = run([str(PACKER), "--verify", str(pack_dir)])
        assert res.returncode == 0, res.stderr + res.stdout
        verified = json.loads(res.stdout.strip())
        assert verified["ok"] is True and verified["mode"] == "verify"

        bad_gguf = root / "bad_layer_name.gguf"
        write_synthetic_gguf(bad_gguf, bad_layer_name=True)
        res = run([str(PACKER), "--input", str(bad_gguf), "--output", str(root / "bad_out")])
        assert res.returncode == 2 and "PACK FAILED" in res.stderr, res.stderr + res.stdout

        # 4. Live host-mock run of linger-infer-bench
        if not LLAMA_ENABLED:
            live_out = root / "live_report.json"
            res = run([
                str(BENCH),
                "--model", str(gguf),
                "--experts-dir", str(pack_dir),
                "--prompt", "alpha beta gamma alpha beta gamma alpha beta",
                "--ram-budget-mb", "128",
                "--speculative", "auto",
                "--park-test-mb", "64",
                "--json-out", str(live_out),
            ])
            assert res.returncode == 0, res.stderr + res.stdout
            live_report = json.loads(res.stdout.strip())
            assert live_report["engine_version"] == "0.3.0"
            assert live_report["abi_version"] == 3
            assert live_report["lossless_check"] == "not_checked"
            assert live_report["resident_experts_mb"] > 0
            assert live_report["flash_moe_cache_hit_rate"] > 0.0
            assert live_report["spec_accept_rate"] > 0.0
            assert live_report["park_freed_mb"] > 0

            res_ver = run([
                str(BENCH),
                "--model", str(gguf),
                "--experts-dir", str(pack_dir),
                "--prompt", "alpha beta gamma alpha beta gamma alpha beta",
                "--ram-budget-mb", "128",
                "--speculative", "auto",
                "--verify-lossless",
            ])
            assert res_ver.returncode == 0, res_ver.stderr + res_ver.stdout
            ver_report = json.loads(res_ver.stdout.strip())
            assert ver_report["lossless_check"] == "pass"

        # 5. Tamper shard -> --verify MUST fail!
        shard = pack_dir / "experts_shard_000.lfme"
        raw = bytearray(shard.read_bytes())
        raw[16384] ^= 0xFF
        shard.write_bytes(bytes(raw))
        res = run([str(PACKER), "--verify", str(pack_dir)])
        assert res.returncode != 0, "packer --verify must reject tampered shard"

    print("CLI, packer, bench JSON schema, and Snapdragon/Dimensity ADB script tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
