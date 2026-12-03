# Thor TRT 11.4.1 Multimodal DFlash2 Evaluation Release

This release packages the non-weight artifacts needed to reproduce the Thor
`TRT 11.4.1 + CUDA 13.4 runtime + Edge-LLM 0.11` multimodal DFlash2 benchmark.
Model weights and tokenizer artifacts are intentionally excluded.

## Result summary

| Run | Framework / version | Main parameters | Decode |
|---|---|---|---:|
| Multimodal DFlash2 | TRT 11.4.1.31 + Edge-LLM 0.11 rebuilt plugin | Qwen3.8-27B NVFP4, image-text, blockSize=8/proposalLen=7, greedy, 8x256 tokens, batch 1, warmup 1 | **25.746757 tok/s** |
| Multimodal vanilla | Same stack, same inputs, no DFlash2 | Qwen3.8-27B NVFP4, image-text, greedy, 8x256 tokens, batch 1, warmup 1 | 13.949623 tok/s |
| Paired speedup | Same stack | DFlash2 / vanilla | **1.845695x** |

Mean speculative acceptance was `2.673121154308319`; all 8 requests completed at
the 256-token limit with non-empty output. The visual smoke test produced a
semantically correct Chinese description of the test portrait.

The image encoder cache was warm for all measured requests because `--warmup 1`
ran the same image. This isolates decode speed from repeated ViT execution.
This is an offline CLI benchmark, not a service SLA result.

## Required external artifacts

The following are not redistributed here and must be supplied separately:

- Model checkpoint: `RadixArk-Qwen3.8-27B-NVFP4`.
- Its LLM engine directories, including `spec_base.engine`, `spec_draft.engine`
  and the vanilla `llm.engine`; tokenizer files; chat template; and embedding.
- DFlash2 draft checkpoint: `weights-dflash2-qwen38-27b-v1`.
- TensorRT 11.4.1.31, CUDA 13.4 userland, CUDA compat 615.38, and cuBLAS 13.8.
  The existing `<model-lib>/trt1141-cu134-eval-20261202` runtime package is a
  usable local copy.

## Large artifacts (hosted on ModelScope)

Two artifacts exceed GitHub's 100 MB single-file limit and are therefore hosted
on ModelScope (`navyyang` account) rather than in this repo. Download and place
them at the same relative paths before running `REPRODUCE.md`:

| File | Size | SHA256 | Download |
|---|---:|---|---|
| `artifacts/engines/visual.engine` | 926 MB | `844a7b8ca30a16a6fe304f052049457848a8cd378ff76c3e6da03e865870a86b` | [link](https://www.modelscope.cn/models/navyyang/thor-edge-llm-trt1141-cu13-mm-artifacts/resolve/master/artifacts/engines/visual.engine) |
| `artifacts/visual-onnx/model.onnx.data` | 921 MB | `7f72ad8da94d05aed2e1ae841532d960d86a7fa18d23492930473f829f694486` | [link](https://www.modelscope.cn/models/navyyang/thor-edge-llm-trt1141-cu13-mm-artifacts/resolve/master/artifacts/visual-onnx/model.onnx.data) |

Verify each with `sha256sum` after download. The `visual.engine` is the built
visual engine; `model.onnx.data` is the external data for `model.onnx` (keep
both ONNX files together).

## Layout

- `artifacts/binaries/` — board AArch64 CLI binaries.
- `artifacts/edgellm-plugin/` — effective CUDA 13 plugin and Python binding.
- `artifacts/engines/` — visual engine bundle and built `visual.engine`.
- `artifacts/visual-onnx/` — exported visual ONNX and external data.
- `configs/` — deterministic smoke and benchmark inputs.
- `scripts/` — board scripts used for smoke, Spec ON, and vanilla benchmark.
- `logs/` — raw benchmark/build evidence.
- `docs/` — result report and text A/B closeout.
- `source/patches/` — exact Edge-LLM source patch.
- `MANIFEST.sha256` — checksums for every non-external-data payload.
- `REPRODUCE.md` — build and benchmark procedure.

## Hashes and provenance

Key artifact SHA256 values:

| Artifact | SHA256 |
|---|---|
| `libNvInfer_edgellm_plugin.so.1.0` | `9fc5730c149ce75657d60458327966d5ae00fd93b2620e6e33e94deecee46b7d` |
| `llm_inference_v11` | `23d9925b4a956e12ed70a02ee4b44089693261b5df5c54edef642180bc20dd6d` |
| `visual.engine` | `844a7b8ca30a16a6fe304f052049457848a8cd378ff76c3e6da03e865870a86b` |
| benchmark input | `ebdf43783ffbc1f933539bde6918b37568739c7ee6fc46fcdbd9e5a11cd3f28f` |
| test image SHA256 | `1301b5925ab6f5fc7b0e97d5d11548b05820fe6d0838f09c2e4fea558d5b72b1` |

Source provenance:

- TensorRT-Edge-LLM Git commit: `95515c2f87fba8982db5a519f9022277667b3cc9`
- Upstream: `https://github.com/NVIDIA/TensorRT-Edge-LLM`
- Plugin build tree: CUDA 13 backend, SM110(a), AArch64, TensorRT 11.4.1.31.
- The effective plugin has `DT_NEEDED`: `libcudart.so.13`, `libnvinfer.so.11`,
  and `libnvrtc.so.13`.
- Engine max image token range: `minImageTokens=128`,
  `maxImageTokens=4096`, `maxImageTokensPerImage=512`.

## Environment

- DriveOS 7.0.3, Thor sm_110.
- CUDA runtime libraries: 13.4.92; CUDA compat driver: 615.38.
- TensorRT: 11.4.1.31.
- Hugepage gate used for the run: 25,600 / 25,600 free.
- Board production services remained disabled during benchmarking.
- Disk guidance: `<board>` had only ~344 MB free; all large artifacts were
  placed under `<board-data>`.
