#!/bin/bash
# test_1150_nopdl.sh — PDL=0 对照口径（薄封装）
# 用法与 test_1150.sh 相同（DEPLOY/COMPAT/CU135LIB/TRT1150LIB/TRT1150BIN）
export EDGELLM_ENABLE_PDL=0
exec bash "$(cd "$(dirname "$0")" && pwd)/test_1150.sh" "$@"
