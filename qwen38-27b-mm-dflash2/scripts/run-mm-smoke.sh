#!/usr/bin/env bash
set -euo pipefail
ROOT=<board>/trt1141-eval/trt1141-cu134-eval-20261202
LOGS=$ROOT/logs-v7
export LD_LIBRARY_PATH="$ROOT/lib:$ROOT/cudart:$ROOT/compat:$ROOT/edgellm-patch-v7:${LD_LIBRARY_PATH:-}"
export EDGELLM_PLUGIN_PATH="$ROOT/edgellm-patch-v7/libNvInfer_edgellm_plugin.so.1.0"
cd "$LOGS"
timeout 1800 "$ROOT/bin-1141-v7/llm_inference_v11" \
  --engineDir "$ROOT/engines-v7/base" \
  --multimodalEngineDir "$ROOT/engines-v7-multimodal" \
  --inputFile "$LOGS/mm-smoke-input.json" \
  --outputFile "$LOGS/mm-smoke-spec-on-r1-output.json" \
  --specDecode \
  2>&1 | tee "$LOGS/mm-smoke-spec-on-r2.log"
test -s "$LOGS/mm-smoke-spec-on-r1-output.json"
jq -e ".responses | length == 1 and .[0].output_text | length > 0" "$LOGS/mm-smoke-spec-on-r1-output.json"
echo MM_SMOKE_SPEC_ON_R2=PASS
