#!/bin/bash
set -uo pipefail
BROOT=<board-map>/qwen4-builder
ROOT=<board-data>/qwen4-edgellm
CU13=<board-data>/deploy/cu13
V="$BROOT/builder-env/venv"
PLUGIN="$ROOT/v0120bin/lib/libNvInfer_edgellm_plugin.so"
OUT="$BROOT/engines-256k-mm-bs4-i2048"
LOG="$BROOT/logs/build-bs4-i2048.log"
STATUS="$BROOT/logs/build-bs4-i2048.status"

export LD_LIBRARY_PATH="$CU13/trt1150lib:$CU13/compat135:$CU13/cu135lib"
export LD_PRELOAD="$CU13/cu135lib/libcudart.so.13:$CU13/cu135lib/libcublas.so.13:$CU13/cu135lib/libcublasLt.so.13"
export EDGELLM_PLUGIN_PATH="$PLUGIN"
export PYTHONUNBUFFERED=1
export TMPDIR="$BROOT/tmp"

for p in $(ps -eo pid,args | awk "/[q]wen4_http_server/{print \$1}"); do
  kill -9 "$p" 2>/dev/null || true
done
sleep 4

echo "STATE=BUILDING $(date -Is)" > "$STATUS"
free -h > "$LOG"
grep HugePages_Free /proc/meminfo >> "$LOG"

rm -rf "$OUT" && mkdir -p "$OUT"
"$V/bin/python3" -m tensorrt_edgellm.cli build   --model-dir "$BROOT/ckpt-build"   --engine-dir "$OUT"   --components llm   --spec-type mtp   --plugin-path "$PLUGIN"   --max-input-len 2048   --max-kv-cache-capacity 262144   --max-batch-size 4 >> "$LOG" 2>&1
rc=$?
echo "<<< END bs4 rc=$rc $(date -Is)" >> "$LOG"
if [ "$rc" -eq 0 ] && [ -f "$OUT/spec_base.engine" ] && [ -f "$OUT/spec_draft.engine" ]; then
  cp -a "$ROOT/engines-256k-mm-bs1/visual" "$OUT/visual"
  cp -a "$ROOT/engines-256k-mm-bs1/tokenizer.json" "$ROOT/engines-256k-mm-bs1/tokenizer_config.json" "$OUT/"
  echo "STATE=SUCCESS bs=4 out=$OUT $(date -Is)" > "$STATUS"
else
  echo "STATE=FAILED rc=$rc $(date -Is)" > "$STATUS"
fi
