#!/usr/bin/env bash
set -euo pipefail
MODEL_PATH="${1:?usage: $0 MODEL_PATH [serial]}"
SERIAL="${2:-}"
ADB=(adb); [[ -n "$SERIAL" ]] && ADB+=( -s "$SERIAL" )
REMOTE_DIR=/data/local/tmp/linger-infer
"${ADB[@]}" shell mkdir -p "$REMOTE_DIR"
"${ADB[@]}" push linger-infer-bench "$REMOTE_DIR/linger-infer-bench" >/dev/null
"${ADB[@]}" shell chmod 755 "$REMOTE_DIR/linger-infer-bench"
"${ADB[@]}" push "$MODEL_PATH" "$REMOTE_DIR/model.gguf" >/dev/null
"${ADB[@]}" shell "$REMOTE_DIR/linger-infer-bench" "$REMOTE_DIR/model.gguf"
