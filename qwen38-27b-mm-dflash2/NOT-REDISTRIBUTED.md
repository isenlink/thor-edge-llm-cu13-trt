# Not redistributed artifacts and external access

This release intentionally excludes artifacts whose license, access terms,
provenance, or privacy posture make direct GitHub redistribution unsuitable.
The benchmark is reproducible after obtaining each item below and staging it
as described in `REPRODUCE.md`.

## License and access summary

| Category | Status | Reason |
|---|---|---|
| TensorRT-Edge-LLM source | Public upstream | Apache-2.0; do not fork/submodule this eval patch as the upstream license source of truth. |
| TensorRT runtime | Not redistributed | NVIDIA SDK terms; obtain the matching AArch64 SBSA build from NVIDIA. |
| CUDA userland and Orin compat | Not redistributed | NVIDIA SDK terms; obtain from NVIDIA CUDA repository/archive. |
| Model checkpoint, tokenizer, chat template, embedding | Not redistributed | Large model artifacts and per-copy integrity requirements; use the public checkpoint listed below and preserve official hashes. |
| DFlash2 draft checkpoint | Not redistributed | Internal derived draft asset; no public release URL in this record. |
| LLM/TRT engines | Not redistributed | Huge board-specific rebuild products; reuse risks stale geometry and plugin mismatch. |
| Smoke image | Not redistributed | Test fixture copied from an internal serving package; no external provenance/license is available here. |
| Board root paths / host names in logs | Private operational evidence | Raw logs contain board-local paths and trial timing; retain as evaluation evidence, not as portable install scripts. |

## TensorRT-Edge-LLM source

- Public upstream: <https://github.com/NVIDIA/TensorRT-Edge-LLM>
- Exact source commit used:
  <https://github.com/NVIDIA/TensorRT-Edge-LLM/tree/95515c2f87fba8982db5a519f9022277667b3cc9>
- License: Apache-2.0. Copy the upstream `LICENSE` when building or
  redistributing source-derived artifacts.
- Apply the local source patch:
  `source/patches/edge-llm-0.11.0-trt1141.patch`.

## TensorRT 11.4.1.31

- NVIDIA download portal (available HTTP 200):
  <https://developer.nvidia.com/tensorrt/download/11x>
- Select TensorRT 11.4.1.31, AArch64 SBSA, CUDA 13.4.
- Required released files used by the evaluation:
  - `libnvinfer.so.11.4.1`
  - `libnvinfer_lean.so.11.4.1`
  - `libnvinfer_dispatch.so.11.4.1`
  - `libnvinfer_plugin.so.11.4.1`
  - `libnvonnxparser.so.11.4.1`
  - `libnvinfer_builder_resource_ptx.so.11.4.1`
  - `libnvinfer_builder_resource_sm110.so.11.4.1`
  - `trtexec`
- These are available in the local package
  `<model-lib>/trt1141-cu134-eval-20261202/lib`, but not included here.
- Verify the NVIDIA-provided SHA256 before staging.

## CUDA 13.4.92 runtime

- CUDA archive:
  <https://developer.nvidia.com/cuda-13-4-0-download-archive>
- CUDA SBSA repository:
  <https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/>
- Exact package present in the repository:
  `cuda-cudart-13-4_13.4.92-1_arm64.deb`
- Local package directory: `<model-lib>/trt1141-cu134-eval-20261202/cudart`
- Includes `libcudart.so.13.4.92` and CUDA 13.4 NVRTC/runtime support.

## CUDA Orin compat 13.4

- CUDA SBSA repository:
  <https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/>
- Exact package present in the repository:
  `cuda-compat-orin-13-4_13.4.47145772-1_arm64.deb`
- Local package directory: `<model-lib>/trt1141-cu134-eval-20261202/compat`
- Provides `libcuda.so.1.1`, GPU compiler/JIT support, and NVVM libraries used
  on DriveOS 7.0.3.

## cuBLAS 13.8.0.4

- CUDA SBSA repository:
  <https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/>
- Exact package present in the repository:
  `libcublas-13-4_13.8.0.4-1_arm64.deb`
- Local package directory: `<model-lib>/trt1141-cu134-eval-20261202/cublas`
- Provides `libcublas.so.13.8.0.4` and `libcublasLt.so.13.8.0.4`.

## Model checkpoint

- Public model card:
  <https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4>
- The local card records Apache-2.0 and the quantized derivative relationship
  to `Qwen/Qwen3.8-27B`. Consult both cards and their licenses before
  redistribution.
- Upstream base model:
  <https://huggingface.co/Qwen/Qwen3.8-27B>
- Download the complete checkpoint and tokenizer set; do not reuse files from
  the local evaluation tree in a public package. Preserve official SHA256
  values from the model card/source.
- The LLM/TRT engines built from this checkpoint are **not** model-card files
  and must not be treated as redistributable by model-card license alone.

## DFlash2 draft checkpoint

- Name used in this evaluation:
  `weights-dflash2-qwen38-27b-v1`
- Local path in the internal model-library serving package:
  `<model-lib>/qwen38-27b-nvfp4-serve-20261107/weights-dflash2-qwen38-27b-v1`
- No public external release URL is recorded here. Do not publish this asset
  without provenance and authorization review. The release still contains the
  visual ONNX/engine; the LLM/DFlash2 engines and draft checkpoint must be
  rebuilt or staged internally.

## LLM and DFlash2 TRT engines

- Excluded: `spec_base.engine`, `spec_draft.engine`, vanilla `llm.engine`,
  tokenizer, chat template, embedding, and selector weights.
- Why: very large rebuild products tied to exact plugin/geometry/config; a
  mismatch with the included plugin can fail or regress silently.
- Include only the visual engine/ONNX, which is packaged here as an evaluation
  artifact for the multimodal path.
- Rebuild from the staged model/draft checkpoints using the same Edge-LLM
  exporter/builder and plugin described in `REPRODUCE.md`.

## Smoke image

- Name: `smoke-test-portrait.jpg`
- SHA256: `1301b5925ab6f5fc7b0e97d5d11548b05820fe6d0838f09c2e4fea558d5b72b1`
- Local fixture path:
  `<model-lib>/qwen38-27b-nvfp4-serve-20261107/testdata/smoke-test-portrait.jpg`
- No public provenance or license is recorded. Generate your own equivalent
  portrait image for reproduction; record its SHA256 in your benchmark report.
  The prompts in `configs/` do not require this exact image.

## Privacy and operational paths

Raw logs contain board-local staging paths and operational timing. They are
kept as evidence but are not executable deployment instructions. For a public
distribution, either:
1. keep logs in a private evidence bucket, or
2. replace `<board>/...` and `<board-data>/...` strings in copied logs with
   neutral placeholders and preserve checksummed originals internally.

## Local runtime package boundary

The existing local package `<model-lib>/trt1141-cu134-eval-20261202` is a
convenience snapshot for this machine, not a GitHub publication. It bundles
NVIDIA binaries under local usage assumptions and does not carry the NVIDIA
download package EULA files. Use the NVIDIA links above for any public
distribution.
