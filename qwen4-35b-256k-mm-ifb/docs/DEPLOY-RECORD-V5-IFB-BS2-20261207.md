# Thor Qwen4-35B-A3B v5-IFB + `bs=2` 并发部署与验收记录（2026-12-07）

- **目标主机**：`Thor`（`<board>:8080`） / 编译与网关宿主机 `<build-host>`（`<build-host-lan>`）
- **工程目录**：`<build-host>:<build-host>/Thor-256k-opt-20261207/`
- **板上部署目录**：`Thor:<board-data>/qwen4-edgellm/`、`Thor:<board-map>/qwen4-builder/`
- **服务端二进制**：`<board-data>/qwen4-edgellm/qwen4_http_server_mm_v5_ifb`
- **SHA256（本仓发布件）**：`8815229918b20e0fa0868ec56e065636519e400b7bdc1090d8254d549abef216`（原构建件 `7814313c5f09fbfd20fea981540db3fa680e5f12a30747288628bc447e57d40e`，发布前对二进制内嵌构建路径做等长字符串替换，见 README「SHA 链说明」）
- **引擎目录**：`<board-map>/qwen4-builder/engines-256k-mm-bs2`（保留 256K 上下文 + 多模态视觉 + MTP 投机采样）

---

## 一、背景与改造目标

在 `v4`（`bs=1`、Context Cache、>16K Chunked Prefill、SSE 流式）基础上，按**路线 A（保留 256K + 多模态 + EdgeLLM v0.12.0 In-Flight Batching）**完成 `bs=2` 并发化改造与全量验收。

---

## 二、核心变更明细

### 1. EdgeLLM v0.12.0 Runtime 并发与长上下文放行补丁（`<build-host>`）
在 `<build-host>:<build-host>/thor-driveos/trt-edge-llm-v0120/repo.git` 上修改并重编 `libedgellmCore.a`：
- **`cpp/runtime/state/contextCache/contextCacheCoordinator.cpp`**（原备份位于 `backups/contextCacheCoordinator.cpp.orig`）：
  - 将构造初始化 `mMaxPrefillLength` 从仅 `bs=1` 放宽，改为无条件取 `deployment.base.maxKVCacheCapacity`（`262144`），解除 `bs>=2` 时的单次准入截断限制。
- **`cpp/runtime/runtimeSession.cpp`**（第 503–504 行）：
  - `admit()` 中 `maxAllowedPrefill` 在 `mRuntime.mContextCache != nullptr` 时按 `base.maxKVCacheCapacity` 校验，使 `RequestEngine` 准入层放行 `> maxSupportedInputLength`（`8192`）且 `<= 262144` 的长请求（后续由 `llmRankRuntime` Chunked Prefill 分块执行）。
- **`cpp/runtime/llmRankRuntime.cpp`**：
  - 沿用 `context-cache-chunked-v0120.patch` 的 `runHybridSpecPrefill` 分块预填充逻辑，兼容 `maxInputLen=8192` 的分块与边界折叠。

### 2. HTTP 服务端改造为 In-Flight Batching（`v5_ifb`）
- **源码**：`<build-host>:<build-host>/Thor-256k-opt-20261207/src/http_server_v5_ifb.cpp`
- **产物**：`<build-host>:<build-host>/Thor-256k-opt-20261207/bin/qwen4_http_server_mm_v5_ifb` -> 同步至 `Thor:<board-data>/qwen4-edgellm/qwen4_http_server_mm_v5_ifb`
- **主要改动**：
  - 从 `v4` 的单线程串行 `engineLoop` 升级为 **`rt::scheduler::RequestEngine`**（IFB 调度，`maxPendingRequests=64`，自动解析策略 `ifb_mode=prefillFirst`、`single-cohort`）+ **8 并发 HTTP 工作线程**（`--workers 8`）。
  - 支持并发 SSE 流式（`rt::StreamChannel`）与独立断连取消，保留多模态（`--multimodal-engine-dir`）、MTP（`--drafting-step 1`）、Cached PLE（`cacheSlots=8000000`）与 Context Cache（`maxRecords=1024, maxSnapshots=8, encoderCacheMb=256`）。
  - `/health` 新增暴露 `in_flight_batching`、`max_batch_size`、`ifb_mode`、`resident`、`queued` 字段。

### 3. Thor `bs=2` 引擎构建与部署排障
- **临时构建配置**（`Thor:<board-map>/qwen4-builder/ckpt-build/`）：
  - 基于 `<board-data>/qwen4-edgellm/ckpt` 软链构建，在 `config.json` 与 `hf_quant_config.json` 中移除 `model.language_model.layers.1.ple.ple_embedding.ngram_embedding` 的 FP8 量化配置项（`group_1` / `quantized_layers` 冲突项），避免 builder 报错退出。
- **构建命令**（`Thor:<board-map>/qwen4-builder/build-256k-mm-bs.sh`，TRT `11.5.0.63`）：
  ```bash
  <board-map>/qwen4-builder/builder-env/venv/bin/python3 -m tensorrt_edgellm.cli build \
    --model-dir <board-map>/qwen4-builder/ckpt-build \
    --engine-dir <board-map>/qwen4-builder/engines-256k-mm-bs2 \
    --components llm \
    --spec-type mtp \
    --plugin-path <board-data>/qwen4-edgellm/v0120bin/lib/libNvInfer_edgellm_plugin.so \
    --max-input-len 8192 \
    --max-kv-cache-capacity 262144 \
    --max-batch-size 2
  ```
  - 编译产物：`spec_base.engine`（`19M`，耗时 `547.001 s`）+ `spec_draft.engine`（`1.6G`，耗时 `450.099 s`），于 `2026-12-07 17:41:18` 完成（`STATE=SUCCESS bs=2`）。
- **上线排障修复**：
  1. **补齐分词器文件**：`build-256k-mm-bs.sh` 仅拷入了 `visual/`，未带分词器导致初次启动报 `tokenizer.json not found`。已从 `engines-256k-mm-bs1/` 补拷 `tokenizer.json` 与 `tokenizer_config.json` 至 `engines-256k-mm-bs2/`。
  2. **恢复大页内存配额解决 `cudaMalloc` OOM**：`bs=2`（`kvPoolPages=4096`，base KV `15360.00 MiB` + draft KV `1536.00 MiB` + 权重 `26.79 GB` + Mamba/Graph/激活）共占用 **~48.8 GiB**（`24977` 个 2MiB 大页），超出此前为 `bs=1` 下调后的 `vm.nr_hugepages = 21504`（`42 GiB`）。已恢复并持久化 `vm.nr_hugepages = 26624`（`52 GiB`，写入 `/etc/sysctl.d/99-hugepages.conf` 与 `/etc/sysctl.d/99-zz-hugepages.conf`），服务成功启动（剩余 `HugePages_Free: 1647 / 26624`，`MemAvailable: 4622876 kB` ≈ `4.4 GiB`）。
- **当前启动脚本**（`Thor:<board-data>/qwen4-edgellm/start-cpp-server.sh`）：
  ```bash
  exec <board-data>/qwen4-edgellm/qwen4_http_server_mm_v5_ifb \
    --engine-dir <board-map>/qwen4-builder/engines-256k-mm-bs2 \
    --multimodal-engine-dir <board-map>/qwen4-builder/engines-256k-mm-bs2/visual \
    --checkpoint-dir <board-data>/qwen4-edgellm/ckpt \
    --port 8080 \
    --served-model-name qwen4-35b \
    --drafting-step ${DRAFTING_STEP:-1}
  ```

---

## 三、实测验收数据（`bs=2`，2026-12-07 17:51–17:56）

测试脚本：`<build-host>:<build-dir>/test_bs2_accept.py` 与 `bench.py`

| 测试项 | 实测结果 |
| --- | --- |
| `/health` 状态 | `status="ok"`, `max_batch_size=2`, `ifb_mode="prefillFirst"`, `in_flight_batching=true`, `multimodal=true`, `context_cache=true`, `streaming=true` |
| **真双并发长生成（`2 × 512 tok` 非流式）** | 总墙钟 **`13.337s`**（并发 `1024 tok`，聚合约 **`76.78 t/s`**，无死锁）：<br>• Slot 0：`dt=13.332s`, `pt=54`, `ct=512`, `38.41 t/s`, `finish_reason="length"`<br>• Slot 1：`dt=13.292s`, `pt=48`, `ct=512`, `38.52 t/s`, `finish_reason="length"` |
| **真双并发 SSE 流式（`2 × 128 tok`）** | 总墙钟 **`3.495s`**：<br>• Slot 0：`dt=3.494s`, `TTFT=0.161s`, `chunks=74`, `36.65 t/s`<br>• Slot 1：`dt=3.339s`, `TTFT=0.313s`, `chunks=70`, `38.36 t/s` |
| **多模态识图（128×128 PNG）** | • 红图：`dt=0.241s`，输出 `'红色'`<br>• 蓝图：`dt=0.214s`，输出 `'蓝色'` |
| **多轮 Context Cache（2.5K 续聊）** | • Turn 1：`dt=1.17s`（`pt=2539, reused=0`）<br>• Turn 2：**`dt=0.341s`**（`pt=2581, reused=2537`，准确命中 `'BS2-MULTI-OK'`） |
| **超 `16K` Chunked Prefill（`chunkMax=8192`）** | • 32K（`ptok=31446`）：`dt=14.45s`（`server-mm-v5-ifb-bs2.log`）<br>• 128K（`ptok=125654`）：`dt=101.63s`（`server-mm-v5-ifb-bs2.log`） |

> 注：受当前单槽位有效 `maxInputLen=8192`、`bs=2` 启用 Chunked Prefill 影响，单轮非续聊长输入需分块处理；Hybrid Mamba+Attention 模型的 Context Cache 快照在完整前缀多轮续聊场景下可稳定命中复用（如上 Turn 1→Turn 2 命中 `2537/2581`）。

---

## 四、关键备份与回滚命令

### 1. 回滚至 `v4` / `bs=1`（21504 大页）
```bash
# 1. Thor 回退启动脚本至 v4 (bs=1) 并重启 8080
cp <board-data>/qwen4-edgellm/start-cpp-server.sh.bak-pre-v5 <board-data>/qwen4-edgellm/start-cpp-server.sh
for p in $(ps -eo pid,args | awk '/[q]wen4_http_server/{print $1}'); do kill -9 "$p"; done && sleep 4
cd <board-data>/qwen4-edgellm && setsid nohup bash ./start-cpp-server.sh > server-mm-v4-rollback.log 2>&1 < /dev/null &

# 2. 如需改回 21504 大页
sudo sh -c 'echo "vm.nr_hugepages = 21504" > /etc/sysctl.d/99-hugepages.conf && echo "vm.nr_hugepages = 21504" > /etc/sysctl.d/99-zz-hugepages.conf && sysctl -w vm.nr_hugepages=21504'
```
