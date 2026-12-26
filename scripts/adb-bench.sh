#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  adb-bench.sh [options] [-- extra linger-infer-bench args...]
  adb-bench.sh [--dry-run] MODEL_PATH [serial] [extra bench args...]

One-click 12 GB Dimensity / Android arm64-v8a benchmark runner for v0.2.0
(MiniCPM5-15B-A2.5B Q4, Qwen4-35B-A3B Q4, Spark-X2.6-4B Q4, MiniCPM-V 4.7 1B).

Options:
  --preset NAME         minicpm5-15b | qwen4-35b-a3b
  --model PATH          Path to local GGUF model on host
  --experts-dir DIR     Optional local LFME experts pack directory to push
  --engram-ple PATH     Optional local Qwen4 --ple Engram file to push
  --draft PATH          Optional local draft / DFlash2 Q4_0 model to push
  --mmproj PATH         Optional local mmproj vision adapter to push
  --ram-budget-mb N     Flash-MoE RAM budget in MiB (default: preset or 2560)
  --speculative MODE    auto | none | ngram | draft | mtp | dflash2
  --park-test-mb N      Run millisecond LMK park test for N MiB
  --ctx N               Context length (default: 4096)
  --max-tokens N        Decode tokens (default: 128)
  --threads N           CPU threads (0 = auto Prime+Big)
  --backend MODE        auto | cpu | vulkan | htp
  --htp-runtime-dir DIR Optional local HTP QDSP6 skel dir to push
  --hexagon-lib PATH    Optional ARM64 libggml-hexagon.so path (default: <build-dir>/libggml-hexagon.so)
  --kv-quant TYPE       f16 | q8_0 | q4_0
  --serial ID           ADB device serial
  --build-dir DIR       Android build dir (default: build-android)
  --remote-dir DIR      Device staging dir (default: /data/local/tmp/linger-infer)
  --json-out PATH       Pull JSON benchmark report to host PATH
  --dry-run             Print ADB commands without touching a device
  -h, --help            Show this help message
EOF
}

DRY_RUN=false
PRESET=""
MODEL_PATH=""
EXPERTS_DIR=""
ENGRAM_PLE=""
DRAFT_PATH=""
MMPROJ_PATH=""
RAM_BUDGET_MB=""
SPECULATIVE=""
PARK_TEST_MB=""
CTX=""
MAX_TOKENS=""
THREADS=""
BACKEND=""
HTP_RUNTIME_DIR=""
HEXAGON_LIB=""
KV_QUANT=""
SERIAL=""
JSON_OUT=""
BUILD_DIR="${BUILD_DIR:-build-android}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/linger-infer}"
EXTRA_ARGS=()

# Support both v0.2 flag-driven invocation and v0.1 positional invocation:
#   bench_dimensity_adb.sh [--dry-run] MODEL_PATH [serial] [bench args...]
if [[ $# -eq 0 ]]; then
  usage >&2
  exit 64
fi

if [[ "${1:-}" != -* ]] || { [[ "${1:-}" == "--dry-run" ]] && [[ $# -ge 2 ]] && [[ "${2:-}" != -* ]]; }; then
  if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    shift
  fi
  MODEL_PATH="${1:?MODEL_PATH is required}"
  shift
  if [[ $# -gt 0 ]] && [[ "${1:-}" != -* ]]; then
    SERIAL="$1"
    shift
  fi
  EXTRA_ARGS=("$@")
else
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dry-run) DRY_RUN=true; shift ;;
      --preset) PRESET="${2:?--preset requires a value}"; shift 2 ;;
      --model) MODEL_PATH="${2:?--model requires a value}"; shift 2 ;;
      --experts-dir) EXPERTS_DIR="${2:?--experts-dir requires a value}"; shift 2 ;;
      --engram-ple) ENGRAM_PLE="${2:?--engram-ple requires a value}"; shift 2 ;;
      --draft) DRAFT_PATH="${2:?--draft requires a value}"; shift 2 ;;
      --mmproj) MMPROJ_PATH="${2:?--mmproj requires a value}"; shift 2 ;;
      --ram-budget-mb) RAM_BUDGET_MB="${2:?--ram-budget-mb requires a value}"; shift 2 ;;
      --speculative) SPECULATIVE="${2:?--speculative requires a value}"; shift 2 ;;
      --park-test-mb) PARK_TEST_MB="${2:?--park-test-mb requires a value}"; shift 2 ;;
      --ctx) CTX="${2:?--ctx requires a value}"; shift 2 ;;
      --max-tokens) MAX_TOKENS="${2:?--max-tokens requires a value}"; shift 2 ;;
      --threads) THREADS="${2:?--threads requires a value}"; shift 2 ;;
      --backend) BACKEND="${2:?--backend requires a value}"; shift 2 ;;
      --htp-runtime-dir) HTP_RUNTIME_DIR="${2:?--htp-runtime-dir requires a value}"; shift 2 ;;
      --hexagon-lib) HEXAGON_LIB="${2:?--hexagon-lib requires a value}"; shift 2 ;;
      --kv-quant) KV_QUANT="${2:?--kv-quant requires a value}"; shift 2 ;;
      --serial) SERIAL="${2:?--serial requires a value}"; shift 2 ;;
      --build-dir) BUILD_DIR="${2:?--build-dir requires a value}"; shift 2 ;;
      --remote-dir) REMOTE_DIR="${2:?--remote-dir requires a value}"; shift 2 ;;
      --json-out) JSON_OUT="${2:?--json-out requires a value}"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      --) shift; EXTRA_ARGS+=("$@"); break ;;
      *) EXTRA_ARGS+=("$1"); shift ;;
    esac
  done
fi

if [[ -n "$PRESET" ]]; then
  case "$PRESET" in
    minicpm5-15b)
      : "${RAM_BUDGET_MB:=2560}"
      : "${SPECULATIVE:=auto}"
      : "${KV_QUANT:=q8_0}"
      : "${CTX:=4096}"
      ;;
    qwen4-35b-a3b)
      : "${RAM_BUDGET_MB:=3072}"
      : "${SPECULATIVE:=auto}"
      : "${KV_QUANT:=q8_0}"
      : "${CTX:=4096}"
      ;;
    *)
      echo "ERROR: unknown --preset '$PRESET' (expected minicpm5-15b or qwen4-35b-a3b)" >&2
      exit 64
      ;;
  esac
fi

if [[ -z "$MODEL_PATH" ]]; then
  echo "ERROR: --model (or positional MODEL_PATH) is required" >&2
  exit 64
fi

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

REMOTE_JSON="$REMOTE_DIR/bench_report.json"

BENCH_FLAGS=(--model "$REMOTE_DIR/model.gguf")
[[ -n "$PRESET" ]] && BENCH_FLAGS+=(--preset "$PRESET")
[[ -n "$EXPERTS_DIR" ]] && BENCH_FLAGS+=(--experts-dir "$REMOTE_DIR/experts")
[[ -n "$ENGRAM_PLE" ]] && BENCH_FLAGS+=(--engram-ple "$REMOTE_DIR/engram.ple")
[[ -n "$DRAFT_PATH" ]] && BENCH_FLAGS+=(--draft "$REMOTE_DIR/draft.gguf")
[[ -n "$MMPROJ_PATH" ]] && BENCH_FLAGS+=(--mmproj "$REMOTE_DIR/mmproj.gguf")
[[ -n "$RAM_BUDGET_MB" ]] && BENCH_FLAGS+=(--ram-budget-mb "$RAM_BUDGET_MB")
[[ -n "$SPECULATIVE" ]] && BENCH_FLAGS+=(--speculative "$SPECULATIVE")
[[ -n "$PARK_TEST_MB" ]] && BENCH_FLAGS+=(--park-test-mb "$PARK_TEST_MB")
[[ -n "$CTX" ]] && BENCH_FLAGS+=(--ctx "$CTX")
[[ -n "$MAX_TOKENS" ]] && BENCH_FLAGS+=(--max-tokens "$MAX_TOKENS")
[[ -n "$THREADS" ]] && BENCH_FLAGS+=(--threads "$THREADS")
[[ -n "$BACKEND" ]] && BENCH_FLAGS+=(--backend "$BACKEND")
[[ -n "$HTP_RUNTIME_DIR" ]] && BENCH_FLAGS+=(--htp-runtime-dir "$REMOTE_DIR/htp")
[[ -n "$KV_QUANT" ]] && BENCH_FLAGS+=(--kv-quant "$KV_QUANT")
[[ -n "$JSON_OUT" ]] && BENCH_FLAGS+=(--json-out "$REMOTE_JSON")
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  BENCH_FLAGS+=("${EXTRA_ARGS[@]}")
fi

run_or_print() {
  if $DRY_RUN; then
    printf '%s\n' "$(join_command "$@")"
  else
    "$@"
  fi
}

run_or_print "${ADB[@]}" shell mkdir -p "$REMOTE_DIR"
run_or_print "${ADB[@]}" push "$BUILD_DIR/liblinger_infer.so" "$REMOTE_DIR/liblinger_infer.so"
run_or_print "${ADB[@]}" push "$BUILD_DIR/linger-infer-bench" "$REMOTE_DIR/linger-infer-bench"
if [[ -f "$BUILD_DIR/linger-infer-pack-experts" ]]; then
  run_or_print "${ADB[@]}" push "$BUILD_DIR/linger-infer-pack-experts" "$REMOTE_DIR/linger-infer-pack-experts"
  run_or_print "${ADB[@]}" shell chmod 755 "$REMOTE_DIR/linger-infer-pack-experts"
fi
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
if [[ "$BACKEND" == "htp" || -n "$HTP_RUNTIME_DIR" ]]; then
  if [[ -z "$HEXAGON_LIB" ]]; then
    if [[ -f "$BUILD_DIR/libggml-hexagon.so" ]]; then
      HEXAGON_LIB="$BUILD_DIR/libggml-hexagon.so"
    elif [[ -f "$BUILD_DIR/hexagon-plugin/libggml-hexagon.so" ]]; then
      HEXAGON_LIB="$BUILD_DIR/hexagon-plugin/libggml-hexagon.so"
    else
      HEXAGON_LIB="$BUILD_DIR/libggml-hexagon.so"
    fi
  fi
  run_or_print "${ADB[@]}" push "$HEXAGON_LIB" "$REMOTE_DIR/libggml-hexagon.so"
fi
if [[ -n "$HTP_RUNTIME_DIR" ]]; then
  run_or_print "${ADB[@]}" shell mkdir -p "$REMOTE_DIR/htp"
  run_or_print "${ADB[@]}" push "$HTP_RUNTIME_DIR/." "$REMOTE_DIR/htp/"
fi

REMOTE_ENV=(env "LD_LIBRARY_PATH=$REMOTE_DIR" KMP_AFFINITY=disabled)
if [[ -n "$HTP_RUNTIME_DIR" ]]; then
  ADSP_SEARCH="$REMOTE_DIR/htp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp"
  REMOTE_ENV+=(
    "GGML_HEXAGON_LIBHTP_DIR=$REMOTE_DIR/htp"
    "ADSP_LIBRARY_PATH=$ADSP_SEARCH"
    "CDSP_LIBRARY_PATH=$ADSP_SEARCH"
    "CDSP1_LIBRARY_PATH=$ADSP_SEARCH"
  )
fi
REMOTE_CMD="$(join_command "${REMOTE_ENV[@]}" \
  "$REMOTE_DIR/linger-infer-bench" "${BENCH_FLAGS[@]}")"
run_or_print "${ADB[@]}" shell "$REMOTE_CMD"

if [[ -n "$JSON_OUT" ]]; then
  run_or_print "${ADB[@]}" pull "$REMOTE_JSON" "$JSON_OUT"
fi
