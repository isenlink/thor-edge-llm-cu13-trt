# Thor TRT1141 plugin v7 result — 2026-12-02

## Overall objective

Prove that Thor can execute **`RadixArk-Qwen3.8-27B-NVFP4`** under the CUDA 13 stack (`libcudart.so.13.4.92`), **TensorRT 11.4.1**, and **Edge-LLM 0.11 with the rebuilt plugin**, then measure reproducible DFlash2 decode speed against the matched vanilla baseline. Runtime CLI execution and paired `tok/s` measurement are sufficient for this task; production service restoration is out of scope.

## Authoritative status

- LOCAL ARTIFACTS: PASS. Incremental cross-build completed at 100% with RC=0; package manifest and 30-file v7 artifact manifest both verify cleanly.
- ONNX EXPORT: PASS. Edge-LLM 0.11 draft and base re-export completed without `FlashHeadPlugin`; this removes the earlier 0.10.1 export blocker.
- BOARD INTEGRATION EVIDENCE: Previously PASS for loading the v7 base plus draft engines, tokenizer, and template. It is not a current live-state claim.
- BOARD SMOKE: PASS on 2026-12-03 as controlled trial `dflash2-smoke-postrecovery-r3`.
- BOARD CURRENT STATE: test-isolated. `llama-server.service` and `sd-server.service` are inactive and disabled; no trial runtime is running. The earlier restoration note is historical and no longer describes the final test state.
- MODEL: the base checkpoint is `<model-lib>/RadixArk-Qwen3.8-27B-NVFP4`; the DFlash2 draft checkpoint is `<model-lib>/qwen38-27b-nvfp4-serve-20261107/weights-dflash2-qwen38-27b-v1`. Export logs identify Edge-LLM's model type as `qwen3_5`, but the authoritative checkpoint path and weights are Qwen3.8-27B NVFP4.

## Local PASS evidence

- Build tree: `<build-host>/trt11-eval/edge-plugin-build-trt1141-v7`
- Incremental build result: `[100%] Built target action_inference`; all requested targets built with RC=0.
- All local examples and plugin are AArch64 ELF binaries.
- Package self-check: `sha256sum -c package/SHA256SUMS` reports all files OK.
- Full local manifest: `sha256sum -c ARTIFACT-MANIFEST-v7.sha256` reports 30/30 OK.
- One-command local recheck: `bash <build-host>/trt11-eval/VERIFY-LOCAL-v7.sh`

The package plugin is the post-processed, board-deployable ABI/dependency-fixed artifact. Therefore its SHA differs from the raw build-tree plugin; both are intentionally recorded below.

## Key hashes

| Artifact | SHA256 |
| --- | --- |
| Deployable plugin | `9fc5730c149ce75657d60458327966d5ae00fd93b2620e6e33e94deecee46b7d` |
| Raw build plugin | `763eec549d8392938cdd77fb755ac92c67679e09ce4004cce13698337329204c` |
| `llm_build` | `69ee677e46411bb1a4d34c33ec584d7a205a6d3df145ee02c1429ba308103a74` |
| `llm_bench` | `3b7f4aa50d3e645087e9e1871e1f709e39c1a7441b7175a4f2a1c3371743373e` |
| `llm_inference` / board `llm_inference_v11` | `23d9925b4a956e12ed70a02ee4b44089693261b5df5c54edef642180bc20dd6d` |

The full hashes for ONNX files, weights, tokenizer/template, logs, docs, and runtime package files are pinned in `ARTIFACT-MANIFEST-v7.sha256`.

## Export and integration facts

- Draft ONNX: `<build-host>/trt11-eval/export-v11-dflash2-r1/dflash_draft/model.onnx` plus `model.onnx.data`, about 4.1 GiB external data.
- Base ONNX: `<build-host>/trt11-eval/export-v11-dflash2-base-r1/llm/model.onnx` plus `model.onnx.data`, about 17 GiB external data.
- Draft export log ends with `Export complete`.
- Base export log ends with `[LLM] Done` and `Export complete`.
- Prior board integration loaded the v7 base engine with 339 I/O tensors and about 16.8 GiB context, and the draft engine with 30 I/O tensors and about 4.36 GiB context.
- Full v7 smoke requires `25600` huge pages. A pool of `14429` pages cannot satisfy it and must be treated as immediate NO-GO.

## Current board blocker

The incident blocker is closed. Historical pre-recovery details remain in `INCIDENT-20261202-thor-trt1141-oom-handoff.md`.

## 2026-12-03 board recovery result

1. Pre-smoke isolation: production services were stopped and runtime-masked only; permanent unit state remained `enabled`. Huge pages returned to `25600/25600` free.
2. Trial r1 was BAD because `EDGELLM_PLUGIN_PATH` was omitted, so the runtime defaulted to nonexistent `build/libNvInfer_edgellm_plugin.so`. It did not consume huge pages.
3. Trial r2 was BAD because board configs had been changed to `max_kv_cache_capacity=16384`, `max_kv_pool_pages=128`, and `kv_pool_pages=128`, while the engines were built with `205824/1608`. The runtime therefore reported a Paged KV profile mismatch.
4. The JSON configs were surgically restored to `max_kv_cache_capacity=205824`, `max_kv_pool_pages=1608`, and `kv_pool_pages=1608`. Incompatible copies remain as `base_config.incompatible-16384-128.json` and `draft_config.incompatible-16384-128.json`.
5. Trial r3 PASS in 20 seconds with RC=0. Response was `"4"`, speculative acceptance was `2.0`, and both base/draft runtime plus CUDA graph capture completed.
6. Base engine loaded as 339 I/O tensors at about 16.79 GiB; draft engine loaded as 30 I/O tensors. KV pools allocated 12,864 MiB and 4,020 MiB.
7. Production LLM restore: `/health` returned 200, and a real chat request returned `Four`. The sd service was started only after this PASS.
8. Production sd restore: the broken `models -> <board>/aispace/sdcpp-models` target was missing. The three exact model files were restored and hash-checked, then `/` and `/v1/models` returned 200. A real 512x512, 8-step image completed in 26.9 seconds as a valid PNG.
9. Final state: both services active and enabled; `<board-data>`, `<board>`, and `<board-hdmap>` are mounted `rw`; remote host checks of 8080 and 8081 return 200.
10. LiteLLM remains intentionally frozen for Thor per the 2026-12-02 test-exclusive instruction. Direct board endpoints are restored; do not uncomment the Thor LiteLLM blocks without a separate explicit unfreeze.

Board evidence:

- Trial verdict/output: `<board>/trt1141-eval/trt1141-cu134-eval-20261202/logs-v7/dflash2-smoke-postrecovery-r3.verdict`
- Restore evidence directory: `<board>/trt1141-eval/trt1141-cu134-eval-20261202/logs-v7/restore-20261203`
- Final board state: `<board>/trt1141-eval/trt1141-cu134-eval-20261202/logs-v7/restore-20261203/final-state.log`
- Restored configs: `<build-host>/trt11-eval/board-config-20261203/*.restored.json`

## 2026-12-03 candidate quality and acceptance

- PASS: deterministic `candidate-quality-v1` DFlash2 trial completed 3/3 requests with RC=0.
- Outputs: `Paris`; `水的化学式是H₂O。`; exact JSON `{"status":"ok","value":42}`.
- Generation interval from runtime logs: `0.802 s` for 22 generated tokens, or `27.431 tok/s`.
- Per-request acceptance lengths: `2.0`, `4.5`, `5.5`; mean acceptance: `4.0`.
- Verify counts: `1`, `2`, `2`; all requests finished with `end-of-sequence`.
- Evidence: `<build-host>/trt11-eval/candidate-quality-v1-spec-on-r1-output.json`, SHA256 `6e81865349fa64af3137347d8cd9262b4ba22f275d9271fab0c8d9a0208fbe97`.
- Scope note: this is a DFlash2-only candidate check, not a vanilla-vs-spec speed benchmark. Source code confirms spec mode loads `spec_base.engine`, while non-spec mode expects a separate unbuilt `llm.engine`; therefore a spec-off trial cannot run against this bundle.
- Services were left stopped and runtime-masked after candidate work, as explicitly directed; production restoration is out of scope.

Minimum board gate before candidate smoke:

1. Complete serial-console or SSH boot evidence is captured.
2. All three partitions (`<board-data>`, `<board>`, `<board-hdmap>`) are mounted `rw` and audited.
3. Huge-page configuration is persistent and the live pool is exactly `25600/25600` free.
4. `llama-server.service` and `sd-server.service` cannot autostart during the candidate trial.
5. Exactly one candidate process runs, with timeout, success marker, and abort-on-first-failure logging.
6. Production is restored only after candidate smoke and target-scenario quality PASS.

## 2026-12-03 vanilla build correction

- Space release: `<board>/trt1016-stack` was streamed to `<model-lib>/archive/thor-trt1016-stack-20261203/trt1016-stack-20261203.tar.gz`; all 23 file hashes and the extracted manifest compare PASS. Archive SHA256 is `ce7dcca20a106750d1148b3583a5e21f5b82364889ba1a896fd3d4aa4384ff5e`.
- v1 build failure: using the DFlash base config without `--specBase` fails because `engine_role=base`; the builder explicitly rejects the mode mismatch.
- v2 build failure: changing only config roles to `llm/none` is insufficient because the DFlash-tree ONNX contains `tree_depths` and `valid_tree_counts`; TensorRT then reports dynamic-input profile errors.
- Vanilla export PASS: rebuilt with the same checkpoint and venv but without DFlash flags (`export-v11-vanilla-base-r1`), RC=0. Its ONNX has no tree inputs; config is `engine_role=llm`, `spec_decode_type=none`, and no `dflash_config`. The 17.61GB external data is hash-identical to the DFlash base.
- v3 build OOM: with `25600` huge pages reserved, only about 6GB system RAM remained; dmesg killed `llm_build` at serialization with global OOM and RC=137. No engine was saved.
- v4 build PASS: temporarily set huge pages to `0` during build (`MemAvailable` about 47GB), restored by wrapper trap, then completed in 406.84 seconds with serialization peak CPU 41,037 MiB. `llm.engine` is `17,644,932,756` bytes and embedding is `2,542,796,896` bytes.
- Post-build huge-page restoration fragmented at `25275/25600` after cleanup/compaction. To restore the exact pre-trial pool, two production services were disabled before a clean `systemctl reboot`. They were already inactive and runtime-masked; no trial has run yet.
- Board was still ICMP/ARP reachable but SSH-refused after 16 minutes, so this is treated as an external boot wait; no forced power operation was issued.

## 2026-12-03 vanilla vs DFlash2 A/B result

- PASS: after reboot, all three partitions were `rw`, huge pages were `25600/25600` free, and both services were `inactive + disabled`. Each arm ran once with the same deterministic input (`candidate-quality-v1.json`, SHA256 `47e30d4e38f4697cbebfb759893a0f13b6d574e1318d4f7acce9ea639fafa934`).
- Spec ON used `engines-v7/base` with `--specDecode --specDraftTopK 1 --specDraftStep 1 --specVerifySize 16 --dflashBlockSize 0`; trial `candidate-ab-v2-spec-on-r1` completed 3/3 requests with RC=0.
- Vanilla OFF used `engines-v7/vanilla` with no speculative-decoding arguments; trial `candidate-ab-v2-vanilla-r1` completed 3/3 requests with RC=0.
- Both arms returned identical outputs: `Paris`; `水的化学式是H₂O。`; exact JSON `{"status":"ok","value":42}`. All responses ended with `end-of-sequence`.
- Metrics: Spec ON generated 22 tokens in `0.797s` for `27.603507 tok/s`; mean acceptance length was `4.0` (`2.0/4.5/5.5`). Vanilla generated 22 tokens in `1.657s` for `13.277006 tok/s`.
- Paired speed ratio: `2.079046x` in favor of DFlash2 Spec ON on this three-prompt quality sample. This is an A/B quality/check result, not a production benchmark.
- The spec arm's inference artifact was initially written to the board root because of a relative `--outputFile` argument; the existing RC=0 artifact was moved to `logs-v7` and parsed without rerunning inference.
- Services were left `inactive + disabled`; restoration remains out of scope.

## 2026-12-03 8x256 paired benchmark

- PASS on speed: the same deterministic `candidate-bench-v1.json` input (SHA256 `d7b763f2c5493ce49a18d18d9f7a6c14df6a9a5484b170e3170d2d4f35c3474f`) was run for 8 requests at 256 generated tokens each with temperature `0`, top-p `1`, top-k `1`, and greedy DFlash proposals.
- Spec ON trial `candidate-bench-v1-spec-on-r1` completed 8/8 with RC=0 in a generation interval of `64.591 s`, producing `31.707204 tok/s`; mean acceptance length was `3.207227`.
- Vanilla OFF trial `candidate-bench-v1-vanilla-r1` completed 8/8 with RC=0 in a generation interval of `145.727 s`, producing `14.053676 tok/s`.
- Paired speed ratio: `2.25615x` in favor of DFlash2 Spec ON.
- **NO-GO on output equivalence: `outputs_identical=false`; all 8 requests diverged early.** Therefore this benchmark is evidence of speed only and does not establish model-quality equivalence.
- Common-prefix lengths by request are `97/82/74/22/19/59/94/42` characters. Divergence context and per-output hashes are recorded in `BENCHMARK-DIFF-v1-20261203.json` (SHA256 `ba6994983d7afb46d6bfad312c498c1b058b47b5e83049a3684d337e364c2c71`) and `BENCHMARK-DIFF-v1-20261203.md` (SHA256 `69eee5bf4d2081a38360447cb6ccc6cd994442820d16b2fdb82e89813f03d7e6`).
- Benchmark summary is `BENCHMARK-AB-v1-20261203.json`, SHA256 `d197871841233992a2a0847aa004270a46ffb71dd14f4b4cfd5ffa2da0d2385d`. Runtime output SHA256 values are `5d68261a27934e92a99e88af0404e624bebb18141b2a6e6ef8eff81a12561c88` for Spec ON and `6e88b2f08357d5647dba9a11a73ca823ca2b06ddd3768a3f9979e27e7bdb215a` for vanilla.
- Current root-cause status: source inspection shows DFlash2 uses sparse acceptance. In greedy mode the target support is top-1 and is normalized to probability 1, so a proposal equal to the target top-1 should be accepted. Spec verify uses a different multi-row base-execution geometry from vanilla single-token decode, however, so near-tie top-1 numeric changes are a candidate explanation; this does not yet prove an acceptance-index bug.
- Offline retokenization shows every divergence occurs after only 4-34 generated tokens: common-prefix token counts are `23/34/13/6/4/23/28/24` by request. Boundary evidence is `BENCHMARK-TOKEN-DIFF-v1-20261203.json`, SHA256 `96b8285241b6fc27f1fbbf005cff5efc7da7b5230717548d96a49a1b97539f33`.
- Root-cause classification and final verdict are in `ROOT-CAUSE-20261203-dflash2-divergence.md`: **GO for TRT1141 plugin function and speed; NO-GO as a bit-exact greedy replacement**. The divergence is best classified as path-dependent numerical divergence between the independently built 237-I/O-tensor vanilla engine and 339-I/O-tensor 8-row DFlash verify engine. A plugin acceptance bug is unsupported by the greedy sparse-acceptance source and tests, but exact near-tie margins were not dumped, so this is not an absolute defect audit.
- Services are deliberately left `inactive + disabled`; service restoration is out of task scope.

## Former blocker resolution

The older result correctly identified that the 0.10.1 draft export required a nonexistent public 0.11 `FlashHeadPlugin`. That blocker is resolved by re-exporting both draft and base from Edge-LLM 0.11. The stale statement is retained only in this resolution note; do not interpret this document as still blocked on plugin export.
