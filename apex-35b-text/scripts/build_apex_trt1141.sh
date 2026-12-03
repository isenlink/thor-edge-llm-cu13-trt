#!/bin/bash
# build_apex_trt1141.sh — APEX 35B NVFP4+MTP 用 TRT 11.4.1 构建引擎（板上运行）
# 必需环境变量：
#   DEPLOY   - 部署根目录（含 trt1141/、onnx/，产物写入 engines_trt1141/）
#   COMPAT   - CUDA 13.2 compat_orin 库目录
#   CU132LIB - CUDA 13.2 runtime 库目录（含 libcudart.so.13/libcublas.so.13/libcublasLt.so.13）
# 注意：llm_build 后台重定向到文件会静默失败，必须前台运行
set -uo pipefail
: "${DEPLOY:?需要 DEPLOY 环境变量（部署根目录）}"
: "${COMPAT:?需要 COMPAT 环境变量（compat_orin 库目录）}"
: "${CU132LIB:?需要 CU132LIB 环境变量（cu132 runtime 库目录）}"
TRT=$DEPLOY/trt1141
ONNX=$DEPLOY/onnx
OUT=$DEPLOY/engines_trt1141
mkdir -p $OUT

# TRT 11.4.1 库路径
export LD_LIBRARY_PATH=$TRT/lib:$COMPAT:$CU132LIB
export LD_PRELOAD=$CU132LIB/libcudart.so.13:$CU132LIB/libcublas.so.13:$CU132LIB/libcublasLt.so.13
export EDGELLM_PLUGIN_PATH=$TRT/bin/libNvInfer_edgellm_plugin.so

echo "=== BASE $(date) ==="
$TRT/bin/llm_build \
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
$TRT/bin/llm_build \
  --onnxDir $ONNX/mtp_draft \
  --engineDir $OUT \
  --maxBatchSize 2 \
  --maxInputLen 8192 \
  --maxKVCacheCapacity 262144 \
  --maxDraftTreeSize 4 \
  --specDraft \
  2>&1 | tee $OUT/build_draft.log
echo "DRAFT_RC=$?"

echo "=== 产物 ==="
ls -lh $OUT/
