#!/usr/bin/env bash
set -euo pipefail

# Qualcomm Snapdragon Hexagon HTP (v73-v85) vs Adreno Vulkan vs KleidiAI CPU
# ADB benchmark & FastRPC crash-loop circuit-breaker verification script.
#
# Physical Snapdragon HTP tok/s sign-off requires running this script against
# an attached Snapdragon device (8 Gen 3 / 8s Gen 3 / 8 Elite / 8 Elite Gen 5/6)
# over ADB with the v0.3.0 arm64-v8a core and hexagon packages built/extracted.

usage() {
  cat <<'EOF'
Usage:
  bench_snapdragon_adb.sh [options] [-- extra linger-infer-bench args...]

Snapdragon Hexagon HTP (v73-v85) ADB benchmark and safe-mode verification runner
for linger-infer-android v0.3.0 (8 Gen 3, 8s Gen 3, 8 Elite, 8 Elite Gen 5/6).

Options:
  --preset NAME         snapdragon-8g3 | snapdragon-8-elite | snapdragon-8-elite-gen5 |
                        minicpm5-15b | qwen4-35b-a3b
  --model PATH          Path to local GGUF model on host (Q4_0 / IQ4_NL / Q4_K)
  --htp-dir DIR         Local directory containing QDSP6 libggml-htp-v*.so skels
                        (default: <build-dir>/htp)
  --hexagon-lib PATH    Path to ARM64 libggml-hexagon.so
                        (default: <build-dir>/libggml-hexagon.so)
  --experts-dir DIR     Optional local LFME experts pack directory to push
  --engram-ple PATH     Optional local Qwen4 --ple Engram (incl. IQ4_NL) file to push
  --draft PATH          Optional local draft / DFlash2 Q4_0 model to push
  --mmproj PATH         Optional local mmproj vision adapter to push
  --backend MODE        htp | vulkan | cpu | auto (default: htp)
  --compare-backends    Run HTP vs Adreno Vulkan vs KleidiAI CPU back-to-back
  --test-safe-mode      Verify persistent FastRPC sentinel trip, fallback, and reset
  --ram-budget-mb N     Flash-MoE RAM budget in MiB (default: 2560)
  --speculative MODE    auto | none | ngram | draft | mtp | dflash2
  --kv-quant TYPE       f16 | q8_0 | q4_0 (default: q8_0)
  --ctx N               Context length (default: 4096)
  --max-tokens N        Decode tokens (default: 128)
  --threads N           CPU threads (0 = auto Prime+Big)
  --htp-devices SPEC    Optional explicit GGML_HEXAGON_DEVICES override (e.g. HTP0:0,HTP0:1)
  --serial ID           ADB device serial
  --build-dir DIR       Android build dir (default: build-android-hexagon)
  --remote-dir DIR      Device staging dir (default: /data/local/tmp/linger-infer-htp)
  --json-out PATH       Pull JSON benchmark report (or prefix in --compare-backends)
  --dry-run             Print ADB commands without touching a device
  -h, --help            Show this help message
EOF
}

DRY_RUN=false
PRESET=""
MODEL_PATH=""
HTP_DIR=""
HEXAGON_LIB=""
EXPERTS_DIR=""
ENGRAM_PLE=""
DRAFT_PATH=""
MMPROJ_PATH=""
BACKEND="htp"
COMPARE_BACKENDS=false
TEST_SAFE_MODE=false
RAM_BUDGET_MB=""
SPECULATIVE=""
KV_QUANT="q8_0"
CTX="4096"
MAX_TOKENS="128"
THREADS=""
HTP_DEVICES=""
SERIAL=""
JSON_OUT=""
BUILD_DIR="${BUILD_DIR:-build-android-hexagon}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/linger-infer-htp}"
EXTRA_ARGS=()

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 64
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --preset) PRESET="${2:?--preset requires a value}"; shift 2 ;;
    --model) MODEL_PATH="${2:?--model requires a value}"; shift 2 ;;
    --htp-dir) HTP_DIR="${2:?--htp-dir requires a value}"; shift 2 ;;
    --hexagon-lib) HEXAGON_LIB="${2:?--hexagon-lib requires a value}"; shift 2 ;;
    --experts-dir) EXPERTS_DIR="${2:?--experts-dir requires a value}"; shift 2 ;;
    --engram-ple) ENGRAM_PLE="${2:?--engram-ple requires a value}"; shift 2 ;;
    --draft) DRAFT_PATH="${2:?--draft requires a value}"; shift 2 ;;
    --mmproj) MMPROJ_PATH="${2:?--mmproj requires a value}"; shift 2 ;;
    --backend) BACKEND="${2:?--backend requires a value}"; shift 2 ;;
    --compare-backends) COMPARE_BACKENDS=true; shift ;;
    --test-safe-mode) TEST_SAFE_MODE=true; shift ;;
    --ram-budget-mb) RAM_BUDGET_MB="${2:?--ram-budget-mb requires a value}"; shift 2 ;;
    --speculative) SPECULATIVE="${2:?--speculative requires a value}"; shift 2 ;;
    --kv-quant) KV_QUANT="${2:?--kv-quant requires a value}"; shift 2 ;;
    --ctx) CTX="${2:?--ctx requires a value}"; shift 2 ;;
    --max-tokens) MAX_TOKENS="${2:?--max-tokens requires a value}"; shift 2 ;;
    --threads) THREADS="${2:?--threads requires a value}"; shift 2 ;;
    --htp-devices) HTP_DEVICES="${2:?--htp-devices requires a value}"; shift 2 ;;
    --serial) SERIAL="${2:?--serial requires a value}"; shift 2 ;;
    --build-dir) BUILD_DIR="${2:?--build-dir requires a value}"; shift 2 ;;
    --remote-dir) REMOTE_DIR="${2:?--remote-dir requires a value}"; shift 2 ;;
    --json-out) JSON_OUT="${2:?--json-out requires a value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -n "$PRESET" ]]; then
  case "$PRESET" in
    snapdragon-8g3)
      : "${RAM_BUDGET_MB:=2048}"
      : "${SPECULATIVE:=auto}"
      : "${HTP_DEVICES:=HTP0:0}"
      ;;
    snapdragon-8-elite|snapdragon-8-elite-gen5)
      : "${RAM_BUDGET_MB:=2560}"
      : "${SPECULATIVE:=auto}"
      : "${HTP_DEVICES:=HTP0:0,HTP0:1}"
      ;;
    minicpm5-15b)
      : "${RAM_BUDGET_MB:=2560}"
      : "${SPECULATIVE:=auto}"
      ;;
    qwen4-35b-a3b)
      : "${RAM_BUDGET_MB:=3072}"
      : "${SPECULATIVE:=auto}"
      ;;
    *)
      echo "ERROR: unknown --preset '$PRESET'" >&2
      exit 64
      ;;
  esac
fi

if [[ -z "$MODEL_PATH" ]]; then
  echo "ERROR: --model is required" >&2
  exit 64
fi

: "${HTP_DIR:=$BUILD_DIR/htp}"
: "${HEXAGON_LIB:=$BUILD_DIR/libggml-hexagon.so}"
: "${RAM_BUDGET_MB:=2560}"

ADB=(adb)
[[ -n "$SERIAL" ]] && ADB+=(-s "$SERIAL")

join_command() {
  local result="" arg
  for arg in "$@"; do
    printf -v arg '%q' "$arg"
    result+="${result:+ }$arg"
  done
  printf '%s' "$result"
}

run_or_print() {
  if $DRY_RUN; then
    printf '%s\n' "$(join_command "$@")"
  else
    "$@"
  fi
}

if [[ "$REMOTE_DIR" == *";"* ]]; then
  echo "ERROR: --remote-dir must not contain ';'" >&2
  exit 64
fi

ADSP_SEARCH="$REMOTE_DIR/htp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp"

BASE_REMOTE_ENV=(
  env
  "LD_LIBRARY_PATH=$REMOTE_DIR"
  "KMP_AFFINITY=disabled"
)

REMOTE_ENV=(
  "${BASE_REMOTE_ENV[@]}"
  "GGML_HEXAGON_LIBHTP_DIR=$REMOTE_DIR/htp"
  "ADSP_LIBRARY_PATH=$ADSP_SEARCH"
  "CDSP_LIBRARY_PATH=$ADSP_SEARCH"
  "CDSP1_LIBRARY_PATH=$ADSP_SEARCH"
)
if [[ -n "$HTP_DEVICES" ]]; then
  REMOTE_ENV+=("GGML_HEXAGON_DEVICES=$HTP_DEVICES")
fi

# 1. Stage binaries, ARM64 libggml-hexagon.so, and separated QDSP6 htp/ skels.
run_or_print "${ADB[@]}" shell mkdir -p "$REMOTE_DIR" "$REMOTE_DIR/htp"
run_or_print "${ADB[@]}" push "$BUILD_DIR/liblinger_infer.so" "$REMOTE_DIR/liblinger_infer.so"
run_or_print "${ADB[@]}" push "$HEXAGON_LIB" "$REMOTE_DIR/libggml-hexagon.so"
run_or_print "${ADB[@]}" push "$HTP_DIR/." "$REMOTE_DIR/htp/"
run_or_print "${ADB[@]}" push "$BUILD_DIR/linger-infer-bench" "$REMOTE_DIR/linger-infer-bench"
run_or_print "${ADB[@]}" shell chmod 755 "$REMOTE_DIR/linger-infer-bench"
run_or_print "${ADB[@]}" push "$MODEL_PATH" "$REMOTE_DIR/model.gguf"

if [[ -n "$EXPERTS_DIR" ]]; then
  run_or_print "${ADB[@]}" shell mkdir -p "$REMOTE_DIR/experts"
  run_or_print "${ADB[@]}" push "$EXPERTS_DIR/." "$REMOTE_DIR/experts/"
fi
if [[ -n "$ENGRAM_PLE" ]]; then
  run_or_print "${ADB[@]}" push "$ENGRAM_PLE" "$REMOTE_DIR/engram.ple"
fi
if [[ -n "$DRAFT_PATH" ]]; then
  run_or_print "${ADB[@]}" push "$DRAFT_PATH" "$REMOTE_DIR/draft.gguf"
fi
if [[ -n "$MMPROJ_PATH" ]]; then
  run_or_print "${ADB[@]}" push "$MMPROJ_PATH" "$REMOTE_DIR/mmproj.gguf"
fi

# 2. Probe Snapdragon SoC / Hexagon HTP generation (v73-v85).
PROBE_CMD="$(join_command "${REMOTE_ENV[@]}" "$REMOTE_DIR/linger-infer-bench" \
  --probe-hardware --htp-runtime-dir "$REMOTE_DIR/htp")"
run_or_print "${ADB[@]}" shell "$PROBE_CMD"

# 3. Optional persistent FastRPC crash-loop circuit-breaker verification:
#    plant an uncleared PROBING sentinel -> confirm safe-mode trip & fallback ->
#    reset via --reset-htp-safe-mode -> re-probe cleanly.
if $TEST_SAFE_MODE; then
  SENTINEL="$REMOTE_DIR/htp/.linger_htp_probe.sentinel"
  run_or_print "${ADB[@]}" shell "printf 'PROBING:99999:simulated_crash\n' > '$SENTINEL'"
  TRIP_CMD="$(join_command "${REMOTE_ENV[@]}" "$REMOTE_DIR/linger-infer-bench" \
    --probe-hardware --htp-runtime-dir "$REMOTE_DIR/htp")"
  run_or_print "${ADB[@]}" shell "$TRIP_CMD"
  RESET_CMD="$(join_command "${REMOTE_ENV[@]}" "$REMOTE_DIR/linger-infer-bench" \
    --reset-htp-safe-mode --htp-runtime-dir "$REMOTE_DIR/htp")"
  run_or_print "${ADB[@]}" shell "$RESET_CMD"
  RECOVER_CMD="$(join_command "${REMOTE_ENV[@]}" "$REMOTE_DIR/linger-infer-bench" \
    --probe-hardware --htp-runtime-dir "$REMOTE_DIR/htp")"
  run_or_print "${ADB[@]}" shell "$RECOVER_CMD"
fi

run_single_backend() {
  local mode="$1"
  local remote_json="$REMOTE_DIR/bench_${mode}.json"
  local flags=(
    --model "$REMOTE_DIR/model.gguf"
    --backend "$mode"
    --htp-runtime-dir "$REMOTE_DIR/htp"
    --kv-quant "$KV_QUANT"
    --ctx "$CTX"
    --max-tokens "$MAX_TOKENS"
    --ram-budget-mb "$RAM_BUDGET_MB"
  )
  [[ -n "$PRESET" ]] && flags+=(--preset "$PRESET")
  [[ -n "$EXPERTS_DIR" ]] && flags+=(--experts-dir "$REMOTE_DIR/experts")
  [[ -n "$ENGRAM_PLE" ]] && flags+=(--engram-ple "$REMOTE_DIR/engram.ple")
  [[ -n "$DRAFT_PATH" ]] && flags+=(--draft "$REMOTE_DIR/draft.gguf")
  [[ -n "$MMPROJ_PATH" ]] && flags+=(--mmproj "$REMOTE_DIR/mmproj.gguf")
  [[ -n "$SPECULATIVE" ]] && flags+=(--speculative "$SPECULATIVE")
  [[ -n "$THREADS" ]] && flags+=(--threads "$THREADS")
  [[ -n "$JSON_OUT" ]] && flags+=(--json-out "$remote_json")
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    flags+=("${EXTRA_ARGS[@]}")
  fi

  local cmd
  if [[ "$mode" == "htp" || "$mode" == "auto" ]]; then
    cmd="$(join_command "${REMOTE_ENV[@]}" "$REMOTE_DIR/linger-infer-bench" "${flags[@]}")"
  else
    cmd="$(join_command "${BASE_REMOTE_ENV[@]}" "$REMOTE_DIR/linger-infer-bench" "${flags[@]}")"
  fi
  run_or_print "${ADB[@]}" shell "$cmd"

  if [[ -n "$JSON_OUT" ]]; then
    local local_dest="$JSON_OUT"
    if $COMPARE_BACKENDS; then
      local_dest="${JSON_OUT%.json}_${mode}.json"
    fi
    run_or_print "${ADB[@]}" pull "$remote_json" "$local_dest"
  fi
}

if $COMPARE_BACKENDS; then
  for mode in htp vulkan cpu; do
    run_single_backend "$mode"
  done
else
  run_single_backend "$BACKEND"
fi
