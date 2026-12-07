#!/bin/bash
# 交叉编译 Thor Qwen4 Edge-LLM v0.12.0 多模态 HTTP Server v2 (aarch64)
# 2026-12-07 Hermes: draftingConfig 条件化版本，支持 spec-none 单段式引擎（真256K输入）
# 关键链接方式：cmake_device_link.o (CUDA device link, fatbinwrap) + libcutedsl_aarch64.a + -lcudadevrt
set -x
BASE=<build-host>/Thor-256k-chunked-20261207
B=<build-host>/trt1150-eval/edge-plugin-build-trt1150-v0120
REPO=<build-host>/thor-driveos/trt-edge-llm-v0120/repo.git
TK=<build-host>/trt11-eval/cuda131-aarch64/toolkit
TRT=<build-host>/trt1150-eval/extracted/TensorRT-11.5.0.63

NJ=$(find "$REPO" -name json.hpp -path "*nlohmann*" 2>/dev/null | head -1)
NJDIR=$(dirname "$(dirname "$NJ")")
DEVLINK=$(find "$B/examples/cpp/CMakeFiles" -name "cmake_device_link.o" 2>/dev/null | head -1)
echo "devlink: $DEVLINK"

INC="-I$B/include -I$B/cpp -I$REPO/cpp -I$NJDIR -I$TK/targets/sbsa-linux/include -I$TK/include -I$TRT/include"

mkdir -p "$BASE/bin"
aarch64-linux-gnu-g++ -std=c++20 -O2 -fPIC \
  -isystem <build-host>/thor-driveos/xbuild/sbsa-linux/include \
  $INC \
  -Wl,--unresolved-symbols=ignore-in-shared-libs \
  -L"$TK/targets/sbsa-linux/lib" \
  "$BASE/src/http_server_thor03_v4.cpp" \
  "$DEVLINK" \
  -o "$BASE/bin/qwen4_http_server_mm_thor03_v4" \
  -Wl,-rpath,"$TRT/lib:$TK/targets/sbsa-linux/lib" \
  "$B/lib/libedgellmCore.a" \
  "$B/lib/libedgellmApplicationSupport.a" \
  "$B/lib/libedgellmCore.a" \
  "$B/lib/libedgellmChatTemplate.a" \
  "$TRT/lib/libnvinfer.so" \
  "$TK/targets/sbsa-linux/lib/libcudart.so" \
  "$B/lib/libxgrammarCore.a" \
  "$REPO/cpp/kernels/cuteDSLArtifact/aarch64/sm_110/libcutedsl_aarch64.a" \
  -lcuda -ldl -lcudadevrt -lcudart -lpthread 2>&1 | grep -vE "^\+" | cat
echo BUILD_RC=${PIPESTATUS[0]}
ls -la "$BASE/bin/qwen4_http_server_mm_thor03_v4" 2>/dev/null
file "$BASE/bin/qwen4_http_server_mm_thor03_v4" 2>/dev/null
