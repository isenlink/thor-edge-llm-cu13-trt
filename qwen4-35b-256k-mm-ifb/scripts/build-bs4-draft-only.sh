#!/bin/bash
set -uo pipefail
BROOT=<board-map>/qwen4-builder
ROOT=<board-data>/qwen4-edgellm
CU13=<board-data>/deploy/cu13
V="$BROOT/builder-env/venv"
PLUGIN="$ROOT/v0120bin/lib/libNvInfer_edgellm_plugin.so"
OUT="$BROOT/engines-256k-mm-bs4-i2048"
LOG="$BROOT/logs/build-bs4-draft-only.log"
STATUS="$BROOT/logs/build-bs4-draft-only.status"
SRVLOG="$ROOT/server-mm-v5-ifb-bs4-step1.log"

export LD_LIBRARY_PATH="$CU13/trt1150lib:$CU13/compat135:$CU13/cu135lib"
export LD_PRELOAD="$CU13/cu135lib/libcudart.so.13:$CU13/cu135lib/libcublas.so.13:$CU13/cu135lib/libcublasLt.so.13"
export EDGELLM_PLUGIN_PATH="$PLUGIN"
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

echo "STATE=BUILDING_DRAFT $(date -Is)" > "$STATUS"
echo nvidia | sudo -S sysctl -w vm.nr_hugepages=2048 > "$LOG" 2>&1
free -h >> "$LOG"
grep -E "HugePages_Free|MemAvailable" /proc/meminfo >> "$LOG"

rm -f "$OUT/spec_draft.engine" "$OUT/draft_config.json" "$OUT/multistage_config.json"

"$V/bin/python3" - <<'PY' >> "$LOG" 2>&1
import logging, os
from tensorrt_edgellm._native.dependencies import require_tensorrt
from tensorrt_edgellm.builder import cli
from tensorrt_edgellm.builder.core.builder import load_plugin_library

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
require_tensorrt()
parser = cli._parser()
args = parser.parse_args([
    "--model-dir", "<board-map>/qwen4-builder/ckpt-build",
    "--engine-dir", "<board-map>/qwen4-builder/engines-256k-mm-bs4-i2048",
    "--components", "llm",
    "--spec-type", "mtp",
    "--plugin-path", "<board-data>/qwen4-edgellm/v0120bin/lib/libNvInfer_edgellm_plugin.so",
    "--max-input-len", "2048",
    "--max-kv-cache-capacity", "262144",
    "--max-batch-size", "4",
])
bundle, components = cli._resolve_build_selection(args)
plan = cli._build_plan(args, bundle, components)
draft_plan = [item for item in plan if item[0] == "spec-draft"]
cli._preflight_plan(args, draft_plan)
plugin_handle = load_plugin_library(args.plugin_path)
for label, build_args, build_bundle, component in draft_plan:
    print(f"Building {label}...")
    engine_path = cli._build_one(build_args, build_bundle, component, plugin_handle)
    print(f"Built {label}: {engine_path} ({os.path.getsize(engine_path)} bytes)")
cfg_path = cli._write_multistage_config(args, bundle, components)
print(f"Multistage config: {cfg_path}")
PY
rc=$?
echo "<<< END draft build rc=$rc $(date -Is)" >> "$LOG"

restore_hp
echo "=== AFTER RESTORE HP ===" >> "$LOG"
grep -E "HugePages_Total|HugePages_Free|MemAvailable" /proc/meminfo >> "$LOG"

if [ "$rc" -ne 0 ] || [ ! -s "$OUT/spec_draft.engine" ] || [ ! -s "$OUT/spec_base.engine" ]; then
  echo "STATE=FAILED rc=$rc $(date -Is)" > "$STATUS"
  exit 1
fi

rm -rf "$OUT/visual"
cp -a "$ROOT/engines-256k-mm-bs1/visual" "$OUT/visual"
cp -a "$ROOT/engines-256k-mm-bs1/tokenizer.json" "$ROOT/engines-256k-mm-bs1/tokenizer_config.json" "$OUT/"

cp -n "$OUT/base_config.json" "$OUT/base_config.json.orig-kv8192"
cp -n "$OUT/draft_config.json" "$OUT/draft_config.json.orig-kv8192"
python3 - <<'PY' >> "$LOG" 2>&1
import json
for fn in ["<board-map>/qwen4-builder/engines-256k-mm-bs4-i2048/base_config.json",
           "<board-map>/qwen4-builder/engines-256k-mm-bs4-i2048/draft_config.json"]:
    with open(fn) as f:
        d = json.load(f)
    old = d.get("builder_config", {}).get("max_kv_pool_pages")
    d.setdefault("builder_config", {})["max_kv_pool_pages"] = 4096
    with open(fn, "w") as f:
        json.dump(d, f, indent=2)
    print(f"Patched {fn}: max_kv_pool_pages {old} -> 4096")
PY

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
  if curl -fsS http://127.0.0.1:8080/health >/tmp/bs4_health.json 2>/dev/null; then
    echo "STATE=SERVER_READY spid=$spid $(date -Is)" > "$STATUS"
    cat /tmp/bs4_health.json >> "$STATUS"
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
