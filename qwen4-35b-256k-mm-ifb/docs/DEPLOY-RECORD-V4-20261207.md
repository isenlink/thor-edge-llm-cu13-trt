# Thor Qwen4-35B-A3B v4 优化部署与验收记录（2026-12-07）

- **主机**：`Thor` (`<board>:8080`) / 宿主机 `<build-host>` (`<build-host-lan>`)
- **工程目录**：`<build-host>:<build-host>/Thor-256k-opt-20261207/`
- **服务端二进制**：`<board-data>/qwen4-edgellm/qwen4_http_server_mm_v4`
- **SHA256（本仓发布件）**：`1e620f752a101ec6a1b6b72e5084849fa67d2072a781977098dafdd3d8c6ffc9`（原构建件 `929eedc27a933b7cc64b694759f9b08aa892c597fa9cbbf2328fee2a751d361d`，发布前对二进制内嵌构建路径做等长字符串替换，见 README「SHA 链说明」）

## 优化内容
1. **开启 Prefix / Context Cache 并打通 `>16K` Chunked Prefill 路径**
   - 补丁：`<build-host>:<build-host>/Thor-256k-opt-20261207/context-cache-chunked-v0120.patch`
   - `contextCacheCoordinator.cpp`：`bs=1` 时将 `mMaxPrefillLength` 放宽至 `maxKVCacheCapacity`（`262144`）。
   - `llmRankRuntime.cpp`：为 `runHybridSpecPrefill` 补齐 `bs=1` 分块预填充（`runSegmentChunked`），同时兼容 `hasVolatileTail`（含边界折叠首块上限 `chunkMax - 1 = 16383`）与无尾块长后缀。
   - `http_server.cpp`：启用 `options.contextCacheConfig`（`enabled=true`, `maxRecords=1024`, `maxSnapshots=8`, `encoderEmbeddingCacheBudgetBytes=256 MiB`），请求侧默认设置 `kPrefillStateOnly` 与 `contextCacheReplayTailLength=-1`。
2. **原生 SSE 流式输出（`stream: true`）**
   - 接入 `rt::StreamChannel`（`streamInterval=1`, `skipSpecialTokens=true`），支持 `stream_options.include_usage`、`stop` 参数、OpenAI 标准 `chat.completion.chunk` 与客户端断连 `ch->cancel()`。
   - 补充 `GET /health` 接口、`Transfer-Encoding: chunked` 请求体解码及 `usage.prompt_tokens_details.cached_tokens` / `_meta.reused_tokens` 返回字段。
3. **Thor 大页内存重平衡**
   - 将 `/etc/sysctl.d/99-hugepages.conf` 与 `/etc/sysctl.d/99-zz-hugepages.conf` 从 `vm.nr_hugepages = 26624` 下调至 `vm.nr_hugepages = 21504`（原配置已备份至 `<board-data>/qwen4-edgellm/backups/`）。

## 实测结果（2026-12-07）
- **32K 多轮上下文缓存**：Turn 1 冷预填充 `14.948s` -> Turn 2 续聊 `0.699s`（`reused_tokens=31444/31481`，**21.4× 加速**），完全一致重复请求 `0.389s`（引擎 `0.244s`）。
- **128K 多轮上下文缓存**：Turn 1 冷预填充 `107.588s`（`125654 tok`，`MULTI-128K-OK`）-> Turn 2 续聊 **`1.422s`**（引擎 `0.993s`，`reused_tokens=125652/125690`，**75.7× 整包加速**）。
- **ViT 编码缓存**：重复同图命中 `Encoder embedding cache HIT`（跳过 ViT 编码，`0.264s -> 0.207s`）。
- **SSE 流式**：首字延迟 `TTFT = 0.139s`，`41` chunk，`41.03 t/s`。
- **回归基线（调优大页后）**：
  - 短图多模态：`0.2s`（红/蓝准确）
  - 跨块多模态 `mmlong:32000`：`14.62s`（`ptok=30720`, `GREEN-CHUNK-77` + 绿色）
  - Decode（512 tok）：中文 `46.93 / 45.47 t/s`；代码 `50.22 / 47.29 t/s`
- **系统内存**：`44Gi / 58Gi`（`MemAvailable` 从 `4.5Gi` 提升至 **`14Gi` / `15,185,432 kB`**，`Swap: 0B`，`HugePages_Free: 958 / 21504`）。

## 回滚命令
```bash
# 1. 回滚服务至 v3
cp <board-data>/qwen4-edgellm/start-cpp-server.sh.bak-pre-v4 <board-data>/qwen4-edgellm/start-cpp-server.sh
for p in $(ps aux | awk '/[q]wen4_http_server/{print $2}'); do kill -9 "$p"; done && sleep 4
cd <board-data>/qwen4-edgellm && setsid nohup bash ./start-cpp-server.sh > server-mm-v3-20261207.log 2>&1 < /dev/null &
# 2. 如需恢复大页数
sudo cp <board-data>/qwen4-edgellm/backups/99-zz-hugepages.conf.bak-26624 /etc/sysctl.d/99-zz-hugepages.conf
sudo sysctl -w vm.nr_hugepages=26624
```
