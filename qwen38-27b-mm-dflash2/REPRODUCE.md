# Reproduce the multimodal DFlash2 benchmark

## 1. Build Edge-LLM plugin

Start from TensorRT-Edge-LLM commit
`95515c2f87fba8982db5a519f9022277667b3cc9`, then apply:

```bash
git apply source/patches/edge-llm-0.11.0-trt1141.patch
```

Use the existing model-library runtime package
`trt1141-cu134-eval-20261202` for TensorRT 11.4.1.31, CUDA 13.4 userland,
compat, and cuBLAS. The effective plugin included here was built with the
CUDA 13 backend for SM110(a), AArch64.

The included plugin is the effective board artifact with SHA256
`9fc5730c149ce75657d60458327966d5ae00fd93b2620e6e33e94deecee46b7d`. Do not
replace it with the raw host build output, whose SONAME dependencies point to
CUDA 12.

## 2. Stage the visual artifact

Place the LLM engines, tokenizer, chat template, embedding, and draft weights
in the target engine directory. Model weights are intentionally not included.

Either build `visual.engine` with `visual_build`, or use
`artifacts/engines/visual.engine`. Keep its sibling `config.json` and
`preprocessor_config.json` in the same visual bundle directory. Put large
files on `<board-data>`, not `<board>`.

## 3. Runtime environment

```bash
ROOT=<release root on board>
export LD_LIBRARY_PATH="$ROOT/lib:$ROOT/cudart:$ROOT/compat:$ROOT/artifacts/edgellm-patch-v7"
export EDGELLM_PLUGIN_PATH="$ROOT/artifacts/edgellm-patch-v7/libNvInfer_edgellm_plugin.so.1.0"
```

Adapt the paths to your staged layout. Ensure `ldd` resolves `libcudart.so.13`,
`libnvinfer.so.11`, and `libnvrtc.so.13` for the plugin.

## 4. Multimodal smoke

```bash
bash scripts/run-mm-smoke.sh
```

Expected:

- process exits 0 (the bundled script's optional `jq` assertion may report
  missing `jq`; the real functional gate is non-empty `output_text` and exit 0);
- semantic output contains the young woman / bed / long dark-brown curly hair /
  white lace-trimmed nightdress description;
- `spec_acceptance_length` is approximately `1.7297297716140747`.

## 5. Paired decode benchmark

```bash
bash scripts/run-mm-bench.sh
bash scripts/run-mm-bench-vanilla.sh
```

The same `configs/mm-bench-v1.json` is used for both arms. `--warmup 1` warms
the image encoder embedding cache and CUDA graphs. Timing is the wall interval
from `Starting actual benchmark runs...` to `Processing complete`.

Expected measured interval and throughput:

| Arm | Interval | Tokens | Throughput |
|---|---:|---:|---:|
| Spec ON | 79.544 s | 2048 | `25.74675651211908 tok/s` |
| vanilla | 146.814 s | 2048 | `13.949623332924654 tok/s` |

The Spec ON script must pass `--specDecode`. Without it, a spec engine bundle
will select the vanilla path and request a nonexistent `llm.engine`.

## 6. Gates before large-memory work

Check free RAM, free hugepages, and disk headroom before loading engines:

```bash
free -h
grep HugePages_Free /proc/meminfo
df -h <board-data> <board>
```

For the referenced run: host available memory 6.5 GiB, hugepages
`25600/25600`, `<board-data>` 16 GiB free, `<board>` 344 MB free.

## 7. Visual ONNX export command

The ONNX bundle was exported on the host from the base model directory with:

```bash
<host>/.local/bin/edgellm011-host-venv/bin/tensorrt-edgellm-export \
  --model-dir <RadixArk-Qwen3.8-27B-NVFP4> \
  --output-dir <host export root> \
  --skip-llm \
  --skip-audio \
  --skip-code2wav \
  --components visual
```

Only the visual component is redistributed here. The ONNX has external data in
`model.onnx.data`; preserve both files together. Build parameters used for the
included engine were:

```text
--minImageTokens 128
--maxImageTokens 4096
--maxImageTokensPerImage 512
```

## 8. Artifact integrity

Run from the release root:

```bash
sha256sum -c MANIFEST.sha256
```

`MANIFEST.sha256` includes `model.onnx.data`, so a single-file partial transfer
is detectable. Board-side transferred checks can omit that line only if the
board intentionally receives the built engine instead of ONNX.
