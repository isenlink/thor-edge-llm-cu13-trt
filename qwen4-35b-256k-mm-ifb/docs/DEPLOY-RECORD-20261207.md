# Thor / Thor Qwen4-35B-A3B 256K 多模态部署与验收总账（2026-12-07）

> **目标硬件**：NVIDIA DRIVE Thor (`sm_110` / `sm_110a`, 64 GiB 统一内存, Linux 可用 `58 GiB`, DriveOS CU13 + TRT 11.5.0.63)  
> **宿主机**：`<build-host>` (`<build-host-lan>`)  
> **目标节点**：`Thor` (`<board-2>:8080`, Uncensored) 与 `Thor` (`<board>:8080`, 标准 RadixArk)

---

## 1. 选型结论与淘汰路线对比

| 路线 | 多模态 | 256K 上下文 | 量化门槛 (≥4-bit) | Thor 58Gi 实测状态 | 结论 |
|---|---|---|---|---|---|
| **TensorRT-Edge-LLM v0.12.0 + `v3` Chunked Prefill** | **完整 (`visual.engine`)** | **实测 240K–251K PASS** | **NVFP4 W4A4 + FP8 PLE** | **Decode `44.8–50.9 t/s`，稳定无泄漏** | **现役生产方案** |
| `pico-thor-qwen4` (Thor) | 无（纯文本） | 256K PASS | NVFP4 / FP8 | Decode `89–169 t/s` | 仅适合纯文本节点，不满足 Thor/04 多模态要求 |
| `SGLang + CuteDSL` (12-04~05) | 支持 | — | NVFP4 | Thor 实测 `12.8–13.1 t/s` + Swap | 已证伪弃用 |
| `llama.cpp (GGUF)` | 无 `mmproj` | 可跑 | IQ4_XS / Q4_K_M | `34–50 t/s` | 无 Qwen4 视觉塔，不满足多模态要求 |
| `vLLM 0.34` | 支持 | — | NVFP4 | 未上板（<build-host> 仅备离线轮子包） | 58Gi 统一内存下 PyTorch/大页池争抢风险高 |

---

## 2. 核心技术难点与 `v3` 补丁原理解析

此前 Edge-LLM v0.12.0 在 58Gi Thor 上卡在 16K 输入的三大根因及本轮解法（补丁位于 `<build-host>/Thor-256k-chunked-20261207/chunked-prefill-v0120.patch`）：

1. **为什么不能直接把 TRT 引擎 `--max-input-len` 编成 `262144`？**
   - 开 MTP 编译 `i262144`：`spec_draft.engine` 被按 262144 尺度编译出 **`37 GiB`** 激活缓冲，serve 阶段直接 `cudaMalloc OOM`。
   - 关 MTP 编译 `i262144`（`spec-type none`）：单块预填充 `myelin` 工作区随输入超线性暴涨，`112K` 可过、`122K` 必然 `myelin OOM` 且分配失败不回收导致后续请求全挂。
   - **解法**：保持引擎编译参数 **`--max-input-len 16384 --max-kv-cache-capacity 262144 --max-batch-size 1 --spec-type mtp --components all`**，在运行时层实现 **`bs=1` 16K Chunked Prefill**（`llmRankRuntime.cpp`），将长输入按 `chunkMax = 16384` 分块喂入 TRT 引擎并串联 `prefillSeatedChunk` 维护 MTP 草稿状态。
2. **1 MiB 输入字节硬限制拦截 256K 英文散文**
   - 原版 `cpp/common/inputLimits.h` (`kMaxInputTextSizeBytes`, `kMaxTokenPieceSizeBytes`) 与 `cpp/tokenizer/preTokenizer.h` (`MAX_TEXT_SIZE_BYTES`) 均写死 `1024 * 1024`（1 MiB）；256K 散文约 `1.4–1.5 MiB` 在 tokenize 前即报错。
   - **解法**：三处上限统一放宽至 **`16 * 1024 * 1024`（16 MiB）**。
3. **跨块视觉 Embedding 偏移修正（多模态 + >16K 长文共存）**
   - 当图片落在第 1 个 16K 分块之后（`offset > 0`），`llmRankRuntime.cpp` 与 `mtpDecoder.cpp` 需按 `pastLengths` / `prefillStartLengths` 累计前缀已消费的 `imageTokenId` 数量（`draftImageBaseOffsets`），保证 `EmbeddingPreprocessor` 从 `context.visualEmbeddings` 取出正确的图像切片。
4. **MTP 投机步数调优 (`--drafting-step 1`)**
   - 实测 `--drafting-step 3`（默认）在 Thor/04 为 `39.8–46.3 t/s`；切换为 **`--drafting-step 1`** 后，MTP 接受率更高且验证开销最低，实测提升至 **`44.8–50.9 t/s`**。

---

## 3. 编译、部署与资产对照

### 3.1 宿主机源码与交叉编译（禁止在板上编译应用源码）
- **工程目录**：`<build-host>:<build-host>/Thor-256k-chunked-20261207/`
  - 补丁：`chunked-prefill-v0120.patch`（针对 `<build-host>/thor-driveos/trt-edge-llm-v0120/repo.git`）
  - 服务端源码：`src/http_server.cpp`（默认 `temperature=0.3`、`enable_thinking=true`、`reasoning_effort="high"`、条件化 `draft_config.json`、`--drafting-step` 参数、`kMaxBatch=1` 规避 v0120 合批死锁）
  - 编译脚本：`bash <build-host>/Thor-256k-chunked-20261207/src/build.sh`（使用 `aarch64-linux-gnu-g++` + `libedgellmCore.a` + `libcutedsl_aarch64.a`）
  - 产物：`bin/qwen4_http_server_mm_v3`
  - **产物 SHA256**：`7c39a4356e6cca5fef8b8324683ad8443e8921a9544309a1bb475fe240b72837`（<build-host>、Thor、Thor 三端一致）
  - 探针脚本：`probe_chunked.py`（依赖 `/opt/vllm-env/bin/python3` 的 `tokenizers`）

### 3.2 双板运行配置（`<board-data>/qwen4-edgellm/`）
- **Thor (`<board-2>:8080`)**：
  - 权重：`ckpt/` → `Qwen4-35B-A3B-Uncensored-NVFP4`（含 `kitani-edits.json`）
  - 引擎：`engines-256k-mm-bs1/`（`spec_base.engine` + `spec_draft.engine` + `visual/visual.engine`）
  - 启动脚本：`start-256k-chunked.sh` 与 `start-cpp-server.sh`（已同步；原版备份 `start-cpp-server.sh.bak-pre-v3`）
  - 旧版清理：原 12-04 llama.cpp `qwen4-35b-test.service` 已 `systemctl disable`
- **Thor (`<board>:8080`)**：
  - 权重：`ckpt/` → 标准 RadixArk `qwen4-35b-radixark-nvfp4-20261204`（`NO_KITANI`）
  - 引擎：`engines-256k-mm-bs1/`（与 Thor 同构）
  - 启动脚本：`start-cpp-server.sh`（2026-12-07 升级至 `qwen4_http_server_mm_v3 --drafting-step 1`；原版备份 `start-cpp-server.sh.bak-pre-v3`，旧二进制 `qwen4_http_server_mm` 保留）

---

## 4. 实测验收全表（2026-12-07）

| 测试项目 | Thor (`<board-2>:8080`) | Thor (`<board>:8080`) |
|---|---|---|
| `/v1/models` | `200 OK`, `id: qwen4-35b` | `200 OK`, `id: qwen4-35b` |
| 默认参数裸请求 | `thinking=1 effort=high`, `43.53 t/s` | `thinking=1 effort=high`, `44.26 t/s` |
| 短图多模态 | `MM red` `0.14s` (`红色`) / `MM blue` `0.14s` (`蓝色`) | `MM red` `0.16s` (`红色`) / `MM blue` `0.14s` (`蓝色`) |
| 跨块长文多模态 (`mmlong:32000`) | `ptok=30720`, `14.6s`, `GREEN-CHUNK-77` + 绿色 | `ptok=30720`, `14.51s`, `GREEN-CHUNK-77` |
| 128K+ 捞针 (`131072`) | `ptok=125636`, `107.84s`, `KEY-131072-OK` | `ptok=125636`, `107.56s`, `KEY-131072-OK` |
| ~240K 捞针 (`250000`, `1.47 MB`) | `ptok=239609`, `305.45s`, `KEY-250000-OK` | `ptok=239609`, `304.69s`, `KEY-250000-OK` |
| 251K 分块日志 (`13:36`) | `totalLen=251109 chunkMax=16384 spec=1 ok=1 dt=330.38s` | 同构二进制同引擎 |
| Decode 速度 (`zh_prose` 512 tok) | think=False **`46.12 t/s`** / think=True **`45.55 t/s`** | think=False **`44.80 t/s`** / think=True **`46.11 t/s`** |
| Decode 速度 (`code_py` 512 tok) | think=False **`50.94 t/s`** / think=True **`47.42 t/s`** | think=False **`50.04 t/s`** / think=True **`48.18 t/s`** |
| `tegrastats` GPU 锁频 | `1530 MHz` (`GR3D_FREQ 99%`) | `1530 MHz` (`GR3D_FREQ 99%`) |
| 240K 测后内存 / 大页余量 | `49Gi/58Gi` (`avail 8.7Gi`), `HugePages_Free 453/20600` | `54Gi/58Gi` (`avail 4.5Gi`, `Swap 0B`), `HugePages_Free 6477/26624` |

---

## 5. 运维常用命令、坑位与回滚指南

1. **安全重启板上服务（切勿双开，切勿用 `pkill -f` 误杀 SSH）**：
   ```bash
   # 先用精准 PID 停服并确认 HugePages_Free 释放后再启动
   ps aux | grep '[q]wen4_http_server'
   kill -9 <PID> && sleep 4
   grep HugePages_Free /proc/meminfo
   cd <board-data>/qwen4-edgellm && setsid nohup bash ./start-cpp-server.sh > logs/serve-chunked.log 2>&1 < /dev/null &
   ```
2. **快速回归测试（从 <build-host> 发起）**：
   ```bash
   /opt/vllm-env/bin/python3 <build-host>/Thor-256k-chunked-20261207/probe_chunked.py http://<board-2>:8080 health mm speed mmlong:32000
   /opt/vllm-env/bin/python3 <build-host>/Thor-256k-chunked-20261207/probe_chunked.py http://<board>:8080 health mm speed mmlong:32000
   ```
3. **注意事项与限制**：
   - `240K–251K` 冷预填充耗时 **`305s–330s`**，上层客户端/网关超时须 ≥400s；飞书桥接等短超时调用应注意该耗时。
   - **禁止直接 `sudo reboot`**（DriveOS 固件已知 reboot 可能掉入软件下电态）；8080 服务按约定不设为开机自启，避免抢占大页初始化内存。
   - 如需回滚至 `v1`（仅支持 16K 单轮输入）：停当前进程后恢复 `start-cpp-server.sh.bak-pre-v3` 启动 `qwen4_http_server_mm` 即可。
