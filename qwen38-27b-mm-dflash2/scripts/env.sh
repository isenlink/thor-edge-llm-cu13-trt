#!/usr/bin/env bash
set -euo pipefail
RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_ROOT="${TRT_RUNTIME_ROOT:-$RELEASE_ROOT/runtime}"
export LD_LIBRARY_PATH="$RUNTIME_ROOT/lib:$RUNTIME_ROOT/cudart:$RUNTIME_ROOT/compat:$RELEASE_ROOT/artifacts/edgellm-plugin:${LD_LIBRARY_PATH:-}"
export EDGELLM_PLUGIN_PATH="$RELEASE_ROOT/artifacts/edgellm-plugin/libNvInfer_edgellm_plugin.so.1.0"
printf 'TRT1141 multimodal release env ready\n  RELEASE_ROOT=%s\n  RUNTIME_ROOT=%s\n  EDGELLM_PLUGIN_PATH=%s\n' \
  "$RELEASE_ROOT" "$RUNTIME_ROOT" "$EDGELLM_PLUGIN_PATH"
