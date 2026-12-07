#!/bin/bash
set -uo pipefail
BROOT=<board-map>/qwen4-builder
ROOT=<board-data>/qwen4-edgellm
CU13=<board-data>/deploy/cu13
V="$BROOT/builder-env/venv"
PLUGIN="$ROOT/v0120bin/lib/libNvInfer_edgellm_plugin.so"
LOG="$BROOT/logs/build-bs.log"
STATUS="$BROOT/logs/build-bs.status"

export LD_LIBRARY_PATH="$CU13/trt1150lib:$CU13/compat135:$CU13/cu135lib"
export LD_PRELOAD="$CU13/cu135lib/libcudart.so.13:$CU13/cu135lib/libcublas.so.13:$CU13/cu135lib/libcublasLt.so.13"
export EDGELLM_PLUGIN_PATH="$PLUGIN"
export PYTHONUNBUFFERED=1
export TMPDIR="$BROOT/tmp"

# Stop 8080 cleanly before build so HugePages are free for TRT builder
for p in $(ps -eo pid,args | awk "/[q]wen4_http_server/{print \$1}"); do
  kill -9 "$p" 2>/dev/null || true
done
sleep 4

echo "STATE=BUILDING $(date -Is)" > "$STATUS"
free -h >> "$LOG"
grep HugePages_Free /proc/meminfo >> "$LOG"

build_one() {
  local bs="$1"
  local in_len="$2"
  local kv_cap="$3"
  local out_dir="$BROOT/engines-256k-mm-bs${bs}"
  rm -rf "$out_dir" && mkdir -p "$out_dir"
  echo ">>> START bs=$bs in=$in_len kv=$kv_cap $(date -Is)" >> "$LOG"
  "$V/bin/python3" -m tensorrt_edgellm.cli build \
    --model-dir "$BROOT/ckpt-build" \
    --engine-dir "$out_dir" \
    --components llm \
    --spec-type mtp \
    --plugin-path "$PLUGIN" \
    --max-input-len "$in_len" \
    --max-kv-cache-capacity "$kv_cap" \
    --max-batch-size "$bs" >> "$LOG" 2>&1
  local rc=$?
  echo "<<< END bs=$bs rc=$rc $(date -Is)" >> "$LOG"
  if [ "$rc" -eq 0 ] && [ -f "$out_dir/spec_base.engine" ] && [ -f "$out_dir/spec_draft.engine" ]; then
    cp -a "$ROOT/engines-256k-mm-bs1/visual" "$out_dir/visual"
    echo "STATE=SUCCESS bs=$bs out=$out_dir $(date -Is)" > "$STATUS"
    return 0
  fi
  rm -rf "$out_dir"
  return 1
}

TARGET_DIR=""
if build_one 2 8192 262144; then
  TARGET_DIR="$BROOT/engines-256k-mm-bs2"
else
  echo "STATE=FALLBACK_BS1 $(date -Is)" > "$STATUS"
  TARGET_DIR="$ROOT/engines-256k-mm-bs1"
fi

# Always bring 8080 back online
sed -i "s|--engine-dir [^ ]*|--engine-dir $TARGET_DIR|g" "$ROOT/start-cpp-server.sh"
sed -i "s|--multimodal-engine-dir [^ ]*|--multimodal-engine-dir $TARGET_DIR/visual|g" "$ROOT/start-cpp-server.sh"
cd "$ROOT" && setsid nohup bash ./start-cpp-server.sh > "$ROOT/server-mm-v5-ifb-postbuild.log" 2>&1 < /dev/null &
