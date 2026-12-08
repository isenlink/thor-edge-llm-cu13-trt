# Qwen4-35B-A3B 256K Multimodal + In-Flight Batching (Edge-LLM v0.12.0, TRT 11.5.0)

This release packages the non-weight artifacts needed to reproduce the
`Qwen4-35B-A3B-NVFP4` 256K-context multimodal serving line on Thor
(`sm_110a`), built on TensorRT-Edge-LLM v0.12.0 + TensorRT 11.5.0.63 +
CUDA 13 runtime. It is the third variant in this repository, alongside
`apex-qwen38-35b-text/` (APEX text line) and `qwen38-27b-mm-dflash2/`
(Qwen3.8-27B multimodal line). Same cu13 stack family, different model
and feature set: 256K context, chunked prefill, context cache, native
multimodal (ViT visual engine), MTP drafting, and In-Flight Batching.

Tested: 2026-12-06 ~ 2026-12-07 on a Thor host (sm_110a, 64 GiB unified
memory). All dates in the records below are test dates.

## Result summary

| Milestone | Key result |
|---|---|
| 256K chunked prefill (bs=1, `context-cache-chunked-v0120.patch`) | 131K needle `KEY-131072-OK` (125,636 prompt tok, 107.6 s); 250K needle `KEY-250000-OK` (239,609 tok, 304.7 s) |
| Context cache replay (128K multi-turn) | Turn 1 cold prefill 107.6 s -> Turn 2 **1.42 s** (`reused_tokens=125652/125690`, **75.7x**) |
| v4 + SSE streaming | TTFT 0.139 s, 41.03 tok/s decode (512 tok) |
| v4 reasoning separation (`http_server_thor03_v4.cpp`) | `reasoning_content`/`content` split (non-stream & SSE), `reasoning_effort` normalization (no 500 on `medium`), `GET /health`; decode 46.1–50.3 tok/s (512 tok) |
| v5 IFB `bs=2` (2 x 512 tok concurrent) | aggregate **76.8 tok/s** (~38.4–38.5 tok/s per slot), no deadlock |
| v5 IFB SSE (2 x 128 tok) | TTFT 0.16 / 0.31 s, 36.7 / 38.4 tok/s |
| Multimodal | 128x128 color PNG recognized in ~0.21–0.24 s; 32K cross-chunk image `GREEN-CHUNK-77` hit |
| Long-input chunked prefill under IFB | 32K (31,446 tok) 14.45 s; 128K (125,654 tok) 101.6 s |

Deploy records (in `docs/`, in Chinese, chronological):
`DEPLOY-RECORD-256K-MM-20261206.md` (initial 256K+MM bring-up) ->
`DEPLOY-RECORD-20261207.md` (route selection ledger, incl. rejected
alternatives: SGLang+CuteDSL 12.8–13.1 tok/s with swap, llama.cpp no
Qwen4 vision tower, vLLM 0.34 not staged) -> `DEPLOY-RECORD-V4-20261207.md`
(prefix/context cache + SSE) -> `DEPLOY-RECORD-V5-IFB-BS2-20261207.md`
(IFB `bs=2`) -> `DEPLOY-RECORD-THOR03-V4-20261208.md` (v4 reasoning_content
separation + `reasoning_effort` normalization + `/health`, second-node
protocol fix on the same v0.12.0 line).

## What is patched (source deltas vs upstream Edge-LLM v0.12.0)

Upstream: <https://github.com/NVIDIA/TensorRT-Edge-LLM> (Apache-2.0).
Three patches in `patches/` plus the matching modified sources in
`runtime-modified/`:

1. `context-cache-chunked-v0120.patch` — chunked prefill for hybrid
   Mamba+Attention models (`runHybridSpecPrefill` / `runSegmentChunked`)
   so single requests beyond `maxInputLen` (8192/16384) are executed in
   chunks up to `maxKVCacheCapacity` (262144).
2. `contextCacheCoordinator.patch` — relax `mMaxPrefillLength` to
   `deployment.base.maxKVCacheCapacity` (was `bs=1`-only), plus
   `runtimeSession.cpp` `admit()` gate pass-through for long requests.
3. `llmRankRuntime-v4.patch` — `bs=1` chunked prefill path with
   volatile-tail boundary folding (`chunkMax - 1`) and clean long-suffix
   handling.

`src/http_server.cpp` / `http_server_v5_ifb.cpp` / `http_server_thor03_v4.cpp`
are the three HTTP front ends: `v4` = single-thread engine loop + context
cache + SSE; `v5_ifb` = `rt::scheduler::RequestEngine` in-flight batching
(`maxPendingRequests=64`, `ifb_mode=prefillFirst`), 8 HTTP worker
threads, per-connection SSE cancel, `/health` exposing
`in_flight_batching/max_batch_size/ifb_mode/resident/queued`;
`http_server_thor03_v4.cpp` = the v0.12.0 `v4` protocol-fix front end with
Token-ID-level `reasoning_content`/`content` separation (non-stream + SSE),
`reasoning_effort` normalization (`medium`->`high`, `none`/`disabled`/`off`
-> `off`, no Qwen4 Jinja 500), `max_completion_tokens`/`stop`/`top_p`/`top_k`/
`seed` support, and `GET /health` returning `reasoning_separation`/`streaming`
flags. See `docs/DEPLOY-RECORD-THOR03-V4-20261208.md`.

## Required external artifacts (not redistributed)

| Item | Where to get |
|---|---|
| Model checkpoint `Qwen4-35B-A3B-NVFP4` (safetensors, 11 shards ~46.9 GB) + tokenizer | open-source on Hugging Face: [https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (Apache-2.0) |
| TensorRT 11.5.0.63 (AArch64 SBSA) + CUDA 13 userland + compat | NVIDIA download portal |
| Edge-LLM v0.12.0 plugin `libNvInfer_edgellm_plugin.so` | build from upstream source with `patches/` applied (see `scripts/build-256k-mm-bs.sh`) |
| DFlash2 draft model | open-source on Hugging Face: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (loaded as FP8 at build time; build config in the V5 record) |
| Built LLM engines (`spec_base.engine` ~19 MB + `spec_draft.engine` ~1.6 GB) + `visual/` visual engine | build with `scripts/build-256k-mm-bs.sh` (bs=2 build config is documented in the V5 record) |

Engine build needs a hugepages pool sized for the KV geometry (the V5
record documents the 52 GiB / `vm.nr_hugepages=26624` configuration and
the `cudaMalloc` OOM failure mode at 42 GiB).

## Layout

- `bin/` — AArch64 HTTP server binaries (`v4`, `thor03_v4`, `v5_ifb`,
  `v5_ifb_step1`) + `SHA256SUMS.txt`.
- `docs/` — sanitized deploy/acceptance records (Chinese) + run
  directory README (`README-BS1-CHUNKED.md`: the `bs=1` 16K chunked-prefill
  256K run-directory baseline, v3-era snapshot kept for reference) +
  [`OPERATIONS-CHEATSHEET.md`](docs/OPERATIONS-CHEATSHEET.md) (one-page
  ops/pitfalls cheat-sheet: safe restart, long-input timeouts, hugepages,
  reboot taboos, batching limits, rollback, cross-compile discipline).
- `patches/` — the source patches above.
- `runtime-modified/` — modified Edge-LLM sources corresponding to the
  patches.
- `scripts/` — engine build variants (bs4/i2048/kv4096/draft-only),
  start scripts (`start-cpp-server.sh` = IFB bs=4,
  `start-cpp-server-thor03.sh` = v4 bs=1), benchmark + acceptance +
  chunked-prefill probe scripts (`bench.py`, `probe_chunked.py`).
- `src/` — HTTP front-end sources + build scripts.
- `backups/` — pristine upstream sources (`.orig`) kept as diff bases.

## SHA-chain note (published binaries vs build records)

The four `bin/` binaries are byte-for-byte the production builds except
that embedded build-tree absolute path
strings (nvcc command line and debug info referencing the original
build directory) were replaced with
same-length neutral strings before publication.
each binary's published SHA256 is in `bin/SHA256SUMS.txt`; the original
build-record SHAs quoted in `docs/` differ only by this replacement
(original `v4` = `929eedc27a933b7cc64b694759f9b08aa892c597fa9cbbf2328fee2a751d361d`,
original `thor03_v4` = `3b4fbbffb322163ae982f0208b20690fafb482f337e49f01e8a525cd8078f0a7`,
original `v5_ifb` = `7814313c5f09fbfd20fea981540db3fa680e5f12a30747288628bc447e57d40e`).
The 56 MB `libedgellmCore.a.pre-v4` backup is included in `backups/` as a
diff base for the pre-`v4` `llmRankRuntime` / `libedgellmCore` state.

## Environment

- Thor (sm_110a), DriveOS with CUDA 13 stack, TensorRT 11.5.0.63.
- Hugepages: `vm.nr_hugepages = 26624` (52 GiB) for the bs=2 config;
  21504 (42 GiB) sufficed for bs=1.
- Served as OpenAI-compatible HTTP on port 8080
  (`--served-model-name qwen4-35b`, `--drafting-step 1`).
