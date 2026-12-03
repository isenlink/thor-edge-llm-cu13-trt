#!/bin/bash
# APEX 35B TRT 11.4.1 cu13 栈推理/测速脚本（板上运行）
# 用法: bash run_inference.sh <input.json> <output.json> [batchSize]
# 必需环境变量：
#   DEPLOY   - 部署根目录（含 trt1141/、engines_trt1141/、hf/）
#   COMPAT   - CUDA 13.2 compat_orin 库目录
#   CU132LIB - CUDA 13.2 runtime 库目录（含 libcudart.so.13/libcublas.so.13/libcublasLt.so.13）
set -e
: "${DEPLOY:?需要 DEPLOY 环境变量（部署根目录）}"
: "${COMPAT:?需要 COMPAT 环境变量（compat_orin 库目录）}"
: "${CU132LIB:?需要 CU132LIB 环境变量（cu132 runtime 库目录）}"

export LD_LIBRARY_PATH=$DEPLOY/trt1141/lib:$COMPAT:$CU132LIB
export LD_PRELOAD=$CU132LIB/libcudart.so.13:$CU132LIB/libcublas.so.13:$CU132LIB/libcublasLt.so.13
export EDGELLM_PLUGIN_PATH=$DEPLOY/trt1141/bin/libNvInfer_edgellm_plugin.so

INPUT=${1:?用法: run_inference.sh <input.json> <output.json> [batchSize]}
OUTPUT=${2:?缺少 outputFile}
BS=${3:-1}

$DEPLOY/trt1141/bin/llm_inference \
  --engineDir=$DEPLOY/engines_trt1141 \
  --checkpointDir=$DEPLOY/hf \
  --inputFile=$INPUT \
  --outputFile=$OUTPUT \
  --specDecode \
  --specDraftTopK=1 \
  --specDraftStep=3 \
  --specVerifySize=4 \
  --warmup=1 \
  --batchSize=$BS
