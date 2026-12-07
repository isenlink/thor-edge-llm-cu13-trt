#!/bin/bash
set -uo pipefail
BROOT=<board-map>/qwen4-builder
ROOT=<board-data>/qwen4-edgellm
CU13=<board-data>/deploy/cu13
V="$BROOT/builder-env/venv"
PLUGIN="$ROOT/v0120bin/lib/libNvInfer_edgellm_plugin.so"
OUT="$BROOT/engines-256k-mm-bs4-kv4096"
LOG="$BROOT/logs/build-bs4-kv4096.log"
STATUS="$BROOT/logs/build-bs4-kv4096.status"
SRVLOG="$ROOT/server-mm-v5-ifb-bs4-kv4096.log"

export LD_LIBRARY_PATH="$CU13/trt1150lib:$CU13/compat135:$CU13/cu135lib"
export LD_PRELOAD="$CU13/cu135lib/libcudart.so.13:$CU13/cu135lib/libcublas.so.13:$CU13/cu135lib/libcublasLt.so.13"
export EDGELLM_PLUGIN_PATH="$PLUGIN"
export EDGELLM_KV_POOL_PAGES=4096
export PYTHONUNBUFFERED=1
export TMPDIR="$BROOT/tmp"

restore_hp() {
  local cur
  cur=$(cat /proc/sys/vm/nr_hugepages 2>/dev/null || echo 0)
  if [ "$cur" != "26624" ]; then
    echo nvidia | sudo -S sysctl -w vm.nr_hugepages=26624 >/dev/null 2>&1 || true
  fi
}
trap restore_hp EXIT

pkill -9 -f '[q]wen4_http_server' >/dev/null 2>&1 || true
sleep 2

echo "STATE=BUILDING_KV4096 $(date -Is)" > "$STATUS"
echo nvidia | sudo -S sysctl -w vm.nr_hugepages=2048 > "$LOG" 2>&1
free -h >> "$LOG"
grep -E "HugePages_Free|MemAvailable" /proc/meminfo >> "$LOG"

rm -rf "$OUT" && mkdir -p "$OUT"
"$V/bin/python3" -m tensorrt_edgellm.cli build \
  --model-dir "$BROOT/ckpt-build" \
  --engine-dir "$OUT" \
  --components llm \
  --spec-type mtp \
  --plugin-path "$PLUGIN" \
  --max-input-len 2048 \
  --max-kv-cache-capacity 262144 \
  --max-batch-size 4 >> "$LOG" 2>&1
rc=$?
echo "<<< END bs4-kv4096 rc=$rc $(date -Is)" >> "$LOG"

restore_hp
echo "=== AFTER RESTORE HP ===" >> "$LOG"
grep -E "HugePages_Total|HugePages_Free|MemAvailable" /proc/meminfo >> "$LOG"

if [ "$rc" -ne 0 ] || [ ! -s "$OUT/spec_base.engine" ] || [ ! -s "$OUT/spec_draft.engine" ]; then
  echo "STATE=FAILED rc=$rc $(date -Is)" > "$STATUS"
  exit 1
fi

cp -a "$ROOT/engines-256k-mm-bs1/visual" "$OUT/visual"
cp -a "$ROOT/engines-256k-mm-bs1/tokenizer.json" "$ROOT/engines-256k-mm-bs1/tokenizer_config.json" "$OUT/"

echo "STATE=STARTING_SERVER $(date -Is)" > "$STATUS"
cd "$ROOT"
export LD_PRELOAD="$CU13/cu135lib/libcudart.so.13:$CU13/cu135lib/libcublas.so.13:$CU13/cu135lib/libcublasLt.so.13:$PLUGIN"
: > "$SRVLOG"
setsid nohup "$ROOT/qwen4_http_server_mm_v5_ifb_step1" \
  --engine-dir "$OUT" \
  --multimodal-engine-dir "$OUT/visual" \
  --checkpoint-dir "$ROOT/ckpt" \
  --port 8080 \
  --served-model-name qwen4-35b \
  --drafting-step 1 \
  --ple-cache-slots 1000000 >> "$SRVLOG" 2>&1 < /dev/null &
spid=$!

for i in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8080/health >/tmp/bs4_kv4096_health.json 2>/dev/null; then
    echo "STATE=SERVER_READY spid=$spid $(date -Is)" > "$STATUS"
    cat /tmp/bs4_kv4096_health.json >> "$STATUS"
    echo "" >> "$STATUS"
    grep -E "HugePages_Total|HugePages_Free|MemAvailable" /proc/meminfo >> "$STATUS"
    exit 0
  fi
  if ! kill -0 "$spid" 2>/dev/null; then
    echo "STATE=SERVER_FAILED spid=$spid $(date -Is)" > "$STATUS"
    tail -n 30 "$SRVLOG" >> "$STATUS"
    exit 1
  fi
  sleep 2
done
echo "STATE=SERVER_TIMEOUT spid=$spid $(date -Is)" > "$STATUS"
exit 1
