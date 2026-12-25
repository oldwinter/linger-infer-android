#!/usr/bin/env bash
set -euo pipefail
DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then DRY_RUN=true; shift; fi
MODEL_PATH="${1:?usage: $0 [--dry-run] MODEL_PATH [serial] [bench args ...]}"
shift
SERIAL="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
BENCH_ARGS=("$@")
ADB=(adb); [[ -n "$SERIAL" ]] && ADB+=( -s "$SERIAL" )
REMOTE_DIR=/data/local/tmp/linger-infer
BUILD_DIR="${BUILD_DIR:-build-android}"
commands=("${ADB[*]} shell mkdir -p $REMOTE_DIR" "${ADB[*]} push $BUILD_DIR/liblinger_infer.so $REMOTE_DIR/liblinger_infer.so" "${ADB[*]} push $BUILD_DIR/linger-infer-bench $REMOTE_DIR/linger-infer-bench" "${ADB[*]} push $MODEL_PATH $REMOTE_DIR/model.gguf" "${ADB[*]} shell LD_LIBRARY_PATH=$REMOTE_DIR KMP_AFFINITY=disabled $REMOTE_DIR/linger-infer-bench --model $REMOTE_DIR/model.gguf ${BENCH_ARGS[*]}")
if $DRY_RUN; then printf '%s\n' "${commands[@]}"; exit 0; fi
"${ADB[@]}" shell mkdir -p "$REMOTE_DIR"
"${ADB[@]}" push "$BUILD_DIR/liblinger_infer.so" "$REMOTE_DIR/liblinger_infer.so" >/dev/null
"${ADB[@]}" push "$BUILD_DIR/linger-infer-bench" "$REMOTE_DIR/linger-infer-bench" >/dev/null
"${ADB[@]}" shell chmod 755 "$REMOTE_DIR/linger-infer-bench"
"${ADB[@]}" push "$MODEL_PATH" "$REMOTE_DIR/model.gguf" >/dev/null
"${ADB[@]}" shell "LD_LIBRARY_PATH=$REMOTE_DIR KMP_AFFINITY=disabled $REMOTE_DIR/linger-infer-bench --model $REMOTE_DIR/model.gguf ${BENCH_ARGS[*]}"
