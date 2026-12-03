#!/usr/bin/env bash
set -euo pipefail
ROOT=<board>/trt1141-eval/trt1141-cu134-eval-20261202
LOGS=$ROOT/logs-v7
export LD_LIBRARY_PATH="$ROOT/lib:$ROOT/cudart:$ROOT/compat:$ROOT/edgellm-patch-v7:${LD_LIBRARY_PATH:-}"
export EDGELLM_PLUGIN_PATH="$ROOT/edgellm-patch-v7/libNvInfer_edgellm_plugin.so.1.0"
cd "$LOGS"
timeout 1800 "$ROOT/bin-1141-v7/llm_inference_v11" \
  --engineDir "$ROOT/engines-v7/vanilla" \
  --multimodalEngineDir "$ROOT/engines-v7-multimodal" \
  --inputFile "$LOGS/mm-bench-v1.json" \
  --outputFile "$LOGS/mm-bench-vanilla-r1-output.json" \
  --warmup 1 \
  2>&1 | tee "$LOGS/mm-bench-vanilla-r1.log"
python3 - <<'PY'
import json
p="<board>/trt1141-eval/trt1141-cu134-eval-20261202/logs-v7/mm-bench-vanilla-r1-output.json"
rs=json.load(open(p))["responses"]
print("MM_BENCH_VANILLA_R1=PASS" if len(rs)==8 and all(x["generated_token_count"]==256 for x in rs) else "MM_BENCH_VANILLA_R1=BAD")
print("TOKENS=",sum(x["generated_token_count"] for x in rs))
PY
