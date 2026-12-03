# Thor TRT1141 + Edge-LLM 0.11 Multimodal DFlash2 Result — 2026-12-03

## Verdict
- **Deploy/Smoke: PASS.** `Spec ON (DFlash2) + visual` completed 1/1 image-text request with semantically correct Chinese output.
- **Benchmark: PASS.** Paired same-trial multimodal image-text run completed 8/8, 256 tokens/request.
- **Speed: Spec ON 25.746757 tok/s vs multimodal vanilla 13.949623 tok/s; paired speedup 1.845695x.**

## Target Model / Stack
- Model: `RadixArk-Qwen3.8-27B-NVFP4` (Qwen3_5 multimodal-capable text/vision architecture).
- Draft: `qwen38-27b-nvfp4-serve-20261107/weights-dflash2-qwen38-27b-v1`.
- Stack: CUDA `13.4.92` + TensorRT `11.4.1.31` + Edge-LLM `0.11` + rebuilt plugin `edgellm-patch-v7`.
- Board root: `<board>/trt1141-eval/trt1141-cu134-eval-20261202`.
- Data root: `<board-data>/trt1141-eval/trt1141-cu134-eval-20261202`.

## Artifact Identity
| Artifact | SHA256 |
|---|---|
| `spec_base.engine` | `879c79419f6bfad1df70193ef6091b94774453753414cccd733486e379a7150c` |
| `spec_draft.engine` | `3a5c0e29f5e47d01149678fdb4516da3f51aa8e0c3b0ff59772170c5a6567a11` |
| `vanilla/llm.engine` | `85d326641acd752c6bcc25cb9a7cd2ebc8a79b1016c1769c2670d0b831a59e8b` |
| `visual.engine` | `844a7b8ca30a16a6fe304f052049457848a8cd378ff76c3e6da03e865870a86b` |
| `base_config.json` | `994d1f97253326294ac71620f60016a788bf32ea5236553f0b82d9665926e754` |
| multimodal visual config | `df477d339229d75b67e5cb8c184146c0711bd2c83f511d623490e151cf47e3b0` |
| benchmark input | `ebdf43783ffbc1f933539bde6918b37568739c7ee6fc46fcdbd9e5a11cd3f28f` |
| test image | `1301b5925ab6f5fc7b0e97d5d11548b05820fe6d0838f09c2e4fea558d5b72b1` |

## Deployment Fix
- Spec-mode CLI required explicit `--specDecode`; otherwise `ModelArtifacts::loadFromEngineDir` selected the vanilla path and requested missing `llm.engine`.
- Rank runtime can reach the legacy `config.json` name; added a hard link `engines-v7/base/config.json -> base_config.json` (same inode, no config content change).
- Visual bundle was moved to `<board-data>` because `<board>` had only 344 MB free; bundle engine is a symlink to the data-root real file.
- Action runner absence is non-fatal for this vision-only request path; runtime logs it and continues.

## Multimodal Smoke
- Command: `run-mm-smoke.sh`, explicit `--specDecode`, 64-token greedy request.
- Output: semantically correct description: young woman, bed scene, long dark-brown curly hair, white lace-trimmed nightdress, warm lighting.
- Acceptance length: `1.7297297716140747`; verify count: `37`.
- Evidence: `logs-v7/mm-smoke-spec-on-r1-output.json`, `logs-v7/mm-smoke-spec-on-r2.log`.

## Paired Multimodal Benchmark
- Input: 8 image-text prompts, one request per batch, `temperature=0`, `max_generate_length=256`, seed `4321`, greedy spec proposal.
- Warmup: `--warmup 1`; generation timing starts after warmup. Same image used for every request.
- Image encoder result is cached after the warmup request, matching logs: `Encoder embedding cache HIT` for each measured request.
- Spec ON timing: `[11:02:29.395, 11:03:48.939]` = `79.544 s`, tokens `2048`, throughput `25.74675651211908 tok/s`.
- Vanilla timing: `[11:05:40.294, 11:08:07.108]` = `146.814 s`, tokens `2048`, throughput `13.949623332924654 tok/s`.
- Spec acceptance mean: `2.673121154308319`.
- Verify counts: `124,126,76,116,73,106,69,123`.
- Finish reasons: 8/8 `max-length`; all outputs non-empty.
- Evidence: `logs-v7/mm-bench-v1.json`, `logs-v7/mm-bench-spec-on-r1-output.json`, `logs-v7/mm-bench-spec-on-r1.log`, `logs-v7/mm-bench-vanilla-r1-output.json`, `logs-v7/mm-bench-vanilla-r1.log`.

## Baseline Comparison
### Gitea authority comparison

Source repository: `<internal-owner>/thor-dflash2-qwen38-27b` at local remote `<internal-gitea>/thor-dflash2-qwen38-27b.git`.
The working tree branch is `main`, synchronized with `origin/main`; the authoritative committed files are `docs/BENCH-3ARM-20261107.md` and `logs/all-runs-20261107.csv`. Current Thor HTTP live check reports model root `<board>/thor-qwen38-27b-dflash2-serve-20261110`; Thor port 8080 is currently unreachable, so its committed values remain historical evidence.

| Source | Engine / condition | Decode | This multimodal DFlash2 |
|---|---|---:|---:|
| Gitea `docs/DEPLOY-thor-20261110.md`, Thor current production short bench | vLLM 0.32 cu13, DFlash2 n=7, 1K | `46.27 tok/s` | `25.746757 tok/s`, `0.556x` (`-44.36%`) |
| Gitea `docs/DEPLOY-thor-20261111.md`, Thor deployment short bench | vLLM 0.32 cu13, DFlash2 n=7, 1K | `46.31 tok/s` | `25.746757 tok/s`, `0.556x` (`-44.40%`) |
| Gitea `docs/DEPLOY-thor-20261111.md`, Thor deployment short bench | vLLM 0.32 cu13, DFlash2 n=7, 8K | `50.03 tok/s` | `25.746757 tok/s`, `0.515x` (`-48.54%`) |
| Gitea `docs/DEPLOY-thor-20261111.md`, Thor reference | vLLM 0.32 cu13, DFlash2 n=7, 8K | `36.41 tok/s` | `25.746757 tok/s`, `0.707x` (`-29.29%`) |
| Gitea `docs/BENCH-3ARM-20261107.md`, DFlash2 1K | vLLM 0.32 cu13, temp=0, 128-token decode, 50G pool | `35.66 tok/s` | `25.746757 tok/s`, `0.722x` (`-27.80%`) |
| Gitea `docs/BENCH-3ARM-20261107.md`, DFlash2 8K | vLLM 0.32 cu13, temp=0, 128-token decode, 50G pool | `38.73 tok/s` | `25.746757 tok/s`, `0.665x` (`-33.52%`) |
| Gitea `docs/BENCH-3ARM-20261107.md`, AR 1K | vLLM 0.32 cu13, vanilla decode | `13.85 tok/s` | `25.746757 tok/s`, `1.859x` (`+85.90%`) |

### Framework-version grouped view

The board labels below are provenance only; the classification is framework/version.

| Framework/version | Main parameters | Decode |
|---|---|---:|
| TRT 11.4.1 + Edge-LLM 0.11 + rebuilt plugin | Qwen3.8-27B NVFP4, multimodal image-text, DFlash2 blockSize=8/proposalLen=7, temp=0, 8×256 tokens, warmup 1, batch 1 | `25.746757 tok/s` |
| TRT 11.4.1 + Edge-LLM 0.11 + rebuilt plugin | Same paired inputs, vanilla, temp=0, 8×256 tokens, warmup 1, batch 1 | `13.949623 tok/s` |
| TRT 11.4.1 + Edge-LLM 0.11 + rebuilt plugin | DFlash2/vanilla paired speedup | `1.845695x` |
| vLLM 0.32 + CUDA 13 | Qwen3.8-27B NVFP4, DFlash2 n=7, 1K ctx, bench_ctx, temp=0.3, no-prefix-cache, TRITON_ATTN, 262144 ctx | `46.27 tok/s` |
| vLLM 0.32 + CUDA 13 | Qwen3.8-27B NVFP4, DFlash2 n=7, 8K ctx, bench_ctx, 5-round mean, same-config cross-board | `39.35 / 40.45 tok/s` |
| vLLM 0.32 + CUDA 13 | Qwen3.8-27B NVFP4, DFlash2 n=7, 32K ctx, bench_ctx | `37.30 tok/s` |
| vLLM 0.32 + CUDA 13 | Qwen3.8-27B NVFP4, DFlash2 n=7, 255754 ctx, same-board A/B | `28.19 tok/s` |
| vLLM 0.32 + CUDA 13 | Qwen3.8-27B NVFP4, vanilla AR, 1K ctx, temp=0, 128-token decode | `13.85 tok/s` |
| Edge-LLM 0.11 + CUDA 13.2 + TRT 10.16 | Qwen3.8-27B NVFP4, MTP4, 2K ctx | `46.048 tok/s` |
| Edge-LLM 0.11 + CUDA 13.2 + TRT 10.16 | Qwen3.8-27B NVFP4, MTP4, 8K ctx | `43.656 tok/s` |
| llama.cpp + CUDA Thor fork | Qwen3.8-27B, DFlash2 n=5, historical memory record | `27.0 / 27.1 / 37.1 tok/s` |

The Gitea production numbers are service benchmarks and not paired with this CLI run. Their `n=7` condition differs from the rebuilt-plugin runtime's resolved DFlash2 `blockSize=8/proposalLen=7`, but both use the same DFlash2 draft concept. The comparison says Thor TRT1141 multimodal Spec ON is materially slower than committed Thor/Thor vLLM production DFlash2 service points and slower than the committed Thor 1K/8K DFlash2 protocol, while remaining above committed AR.

### Model-library comparison
| Baseline | Conditions | Decode | Relationship |
|---|---|---|---|
| This Thor TRT1141 text DFlash2 | 8×256 text, same Edge-LLM 0.11/plugin | `31.707204 tok/s` | multimodal Spec is `18.80%` below text Spec |
| This Thor TRT1141 text vanilla | 8×256 text, paired | `14.053676 tok/s` | multimodal Spec is `83.20%` above text vanilla |
| Model library Thor 2026-11-07 DFlash2 1K | AR/temp=0/128-token decode, 50G pool | `35.66 tok/s` | multimodal Spec is `27.80%` below |
| Model library Thor 2026-11-07 DFlash2 8K | AR/temp=0/128-token decode, 50G pool | `38.73 tok/s` | multimodal Spec is `33.52%` below |
| Model library Thor 2026-11-07 AR 1K | vanilla decode | `13.86 tok/s` | multimodal Spec is `85.77%` above |
| Memory record Thor MTP4 2K/8K | Edge-LLM 0.11 CUDA13.2 | `46.048 / 43.656 tok/s` | multimodal DFlash2 below both |
| Memory record vLLM DFlash2 n7 | Thor historical speed ratio | about `2.18x` | this multimodal DFlash2 speedup lower at `1.846x` |

Text-to-multimodal delta is not a like-for-like discrepancy: the multimodal prompt has a large image context and the benchmark used one portrait image repeated across eight semantic variants, while the text benchmark had no image. The model-library Thor numbers are also a different decode protocol (128-token generation, service pool, 50G hugepage pool) and board, so they are context references, not paired controls.

## Limits
- This is an offline CLI benchmark, not a service SLA result.
- Only one image and one request-per-batch were tested; it proves the visual path and paired decode speed, not broad multimodal quality or long-context performance.
- No audio/action component was deployed.
- `<board>` remains at 344 MB free; any further artifacts must go to `<board-data>`.
- Hugepage gate after run: `25600/25600` free; available host RAM `6.5 GiB`; production services remained `inactive`.
