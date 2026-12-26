#!/usr/bin/env bash
set -euo pipefail
DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then DRY_RUN=true; shift; fi
MODEL_PATH="${1:?usage: $0 [--dry-run] MODEL_PATH [serial] [bench args ...]}"
shift
SERIAL="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
BENCH_ARGS=("$@")
ADB=(adb)
[[ -n "$SERIAL" ]] && ADB+=( -s "$SERIAL" )
REMOTE_DIR=/data/local/tmp/linger-infer
BUILD_DIR="${BUILD_DIR:-build-android}"

shell_quote() {
  printf '%q' "$1"
}
join_command() {
  local result="" arg
  for arg in "$@"; do
    printf -v arg '%q' "$arg"
    result+="${result:+ }$arg"
  done
  printf '%s' "$result"
}

commands=(
  "$(join_command "${ADB[@]}" shell mkdir -p "$REMOTE_DIR")"
  "$(join_command "${ADB[@]}" push "$BUILD_DIR/liblinger_infer.so" "$REMOTE_DIR/liblinger_infer.so")"
  "$(join_command "${ADB[@]}" push "$BUILD_DIR/linger-infer-bench" "$REMOTE_DIR/linger-infer-bench")"
  "$(join_command "${ADB[@]}" shell chmod 755 "$REMOTE_DIR/linger-infer-bench")"
  "$(join_command "${ADB[@]}" push "$MODEL_PATH" "$REMOTE_DIR/model.gguf")"
)
bench_command=("${ADB[@]}" shell env "LD_LIBRARY_PATH=$REMOTE_DIR" KMP_AFFINITY=disabled
  "$REMOTE_DIR/linger-infer-bench" --model "$REMOTE_DIR/model.gguf" "${BENCH_ARGS[@]}")
commands+=("$(join_command "${bench_command[@]}")")
if $DRY_RUN; then
  printf '%s\n' "${commands[@]}"
  exit 0
fi
"${ADB[@]}" shell mkdir -p "$REMOTE_DIR"
"${ADB[@]}" push "$BUILD_DIR/liblinger_infer.so" "$REMOTE_DIR/liblinger_infer.so" >/dev/null
"${ADB[@]}" push "$BUILD_DIR/linger-infer-bench" "$REMOTE_DIR/linger-infer-bench" >/dev/null
"${ADB[@]}" shell chmod 755 "$REMOTE_DIR/linger-infer-bench"
"${ADB[@]}" push "$MODEL_PATH" "$REMOTE_DIR/model.gguf" >/dev/null
"${ADB[@]}" shell "$(join_command env "LD_LIBRARY_PATH=$REMOTE_DIR" KMP_AFFINITY=disabled \
  "$REMOTE_DIR/linger-infer-bench" --model "$REMOTE_DIR/model.gguf" "${BENCH_ARGS[@]}")"
