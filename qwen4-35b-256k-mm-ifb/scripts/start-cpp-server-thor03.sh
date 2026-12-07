#!/bin/bash
set -e
cd <board-data>/qwen4-edgellm
export LD_LIBRARY_PATH=<board-data>/deploy/cu13/trt1150lib:<board-data>/deploy/cu13/compat135:<board-data>/deploy/cu13/cu135lib
export LD_PRELOAD=<board-data>/deploy/cu13/cu135lib/libcudart.so.13:<board-data>/deploy/cu13/cu135lib/libcublas.so.13:<board-data>/deploy/cu13/cu135lib/libcublasLt.so.13:<board-data>/qwen4-edgellm/v0120bin/lib/libNvInfer_edgellm_plugin.so
export EDGELLM_PLUGIN_PATH=<board-data>/qwen4-edgellm/v0120bin/lib/libNvInfer_edgellm_plugin.so
exec <board-data>/qwen4-edgellm/qwen4_http_server_mm_v4   --engine-dir <board-data>/qwen4-edgellm/engines-256k-mm-bs1   --multimodal-engine-dir <board-data>/qwen4-edgellm/engines-256k-mm-bs1/visual   --checkpoint-dir <board-data>/qwen4-edgellm/ckpt   --port 8080   --served-model-name qwen4-35b   --drafting-step ${DRAFTING_STEP:-1}
