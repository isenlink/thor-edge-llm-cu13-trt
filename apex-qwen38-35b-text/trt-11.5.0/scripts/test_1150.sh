#!/bin/bash
# test_1150.sh — TRT 11.5.0 bs2 step=1 测速（PDL 默认开）
# 必需环境变量：
#   DEPLOY   - 部署根目录（含 engines_trt1150/、hf/）
#   COMPAT   - CUDA 13.5 compat_orin 库目录
#   CU135LIB - CUDA 13.5 runtime 库目录
#   TRT1150LIB - TRT 11.5.0 库目录
#   TRT1150BIN - 本版本 binaries 目录
#   INPUT    - 测速输入 JSON（默认 <脚本目录>/../../test/decode_bench10_greedy.json）
# 可选：EDGELLM_ENABLE_PDL=0 关闭 PDL（对照口径）
# 测速口径：时间戳法（beginGeneration→Progress 逐批计时，512 token/批，≥5 批取均值）
# 预期：95.0 t/s（PDL 开）/ 93.2 t/s（PDL=0）
set -uo pipefail
: "${DEPLOY:?需要 DEPLOY 环境变量（部署根目录）}"
: "${COMPAT:?需要 COMPAT 环境变量（compat_orin 库目录）}"
: "${CU135LIB:?需要 CU135LIB 环境变量（cu135 runtime 库目录）}"
: "${TRT1150LIB:?需要 TRT1150LIB 环境变量（TRT 11.5.0 库目录）}"
: "${TRT1150BIN:?需要 TRT1150BIN 环境变量（binaries 目录）}"
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
INPUT=${INPUT:-$SCRIPT_DIR/../../test/decode_bench10_greedy.json}

export LD_LIBRARY_PATH=$TRT1150LIB:$COMPAT:$CU135LIB
export LD_PRELOAD=$CU135LIB/libcudart.so.13:$CU135LIB/libcublas.so.13:$CU135LIB/libcublasLt.so.13
export EDGELLM_PLUGIN_PATH=$TRT1150BIN/libNvInfer_edgellm_plugin.so
echo "=== TRT 11.5.0 bs2 step=1 PDL=${EDGELLM_ENABLE_PDL:-on} $(date) ==="
$TRT1150BIN/llm_inference \
  --engineDir=$DEPLOY/engines_trt1150 \
  --checkpointDir=$DEPLOY/hf \
  --inputFile=$INPUT \
  --outputFile=$DEPLOY/decode10_bs2_s1_1150.json \
  --specDecode --specDraftTopK=1 --specDraftStep=1 --specVerifySize=2 \
  --warmup=1 --batchSize=2 2>&1 | tee $DEPLOY/bench1150_run.log | tail -5
echo "INFER_RC=$?"
