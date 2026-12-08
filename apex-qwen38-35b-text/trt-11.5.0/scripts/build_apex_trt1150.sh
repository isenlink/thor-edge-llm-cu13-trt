#!/bin/bash
# build_apex_trt1150.sh — APEX 35B NVFP4+MTP 用 TRT 11.5.0 构建引擎（板上运行）
# 必需环境变量：
#   DEPLOY   - 部署根目录（含 onnx/，产物写入 engines_trt1150/）
#   COMPAT   - CUDA 13.5 compat_orin 库目录
#   CU135LIB - CUDA 13.5 runtime 库目录（含 libcudart.so.13/libcublas.so.13/libcublasLt.so.13）
#   TRT1150LIB - TRT 11.5.0 库目录（6 个 .so）
#   TRT1150BIN - 本版本 binaries 目录（llm_build + 插件）
# 注意：llm_build 后台重定向到文件会静默失败，必须前台运行
set -uo pipefail
: "${DEPLOY:?需要 DEPLOY 环境变量（部署根目录）}"
: "${COMPAT:?需要 COMPAT 环境变量（compat_orin 库目录）}"
: "${CU135LIB:?需要 CU135LIB 环境变量（cu135 runtime 库目录）}"
: "${TRT1150LIB:?需要 TRT1150LIB 环境变量（TRT 11.5.0 库目录）}"
: "${TRT1150BIN:?需要 TRT1150BIN 环境变量（binaries 目录）}"
ONNX=$DEPLOY/onnx
OUT=$DEPLOY/engines_trt1150
mkdir -p $OUT

# TRT 11.5.0 库路径 (CUDA 13.5)
export LD_LIBRARY_PATH=$TRT1150LIB:$COMPAT:$CU135LIB
export LD_PRELOAD=$CU135LIB/libcudart.so.13:$CU135LIB/libcublas.so.13:$CU135LIB/libcublasLt.so.13
export EDGELLM_PLUGIN_PATH=$TRT1150BIN/libNvInfer_edgellm_plugin.so

echo "=== BASE $(date) ==="
$TRT1150BIN/llm_build \
  --onnxDir $ONNX/llm \
  --engineDir $OUT \
  --maxBatchSize 2 \
  --maxInputLen 8192 \
  --maxKVCacheCapacity 262144 \
  --maxVerifyTreeSize 4 \
  --specBase \
  2>&1 | tee $OUT/build_base.log
echo "BASE_RC=$?"

echo "=== DRAFT $(date) ==="
$TRT1150BIN/llm_build \
  --onnxDir $ONNX/mtp_draft \
  --engineDir $OUT \
  --maxBatchSize 2 \
  --maxInputLen 8192 \
  --maxKVCacheCapacity 262144 \
  --maxDraftTreeSize 4 \
  --specDraft \
  --plugin $TRT1150BIN/libNvInfer_edgellm_plugin.so \
  2>&1 | tee $OUT/build_draft.log
echo "DRAFT_RC=$?"

echo "=== 产物 ==="
ls -lh $OUT/
