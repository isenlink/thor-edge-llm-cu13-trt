# Thor Qwen4-35B-A3B Edge-LLM v0.12.0 运行目录（<board>:8080）

- **最后更新**：2026-12-07
- **宿主机工程目录**：`<build-host>:<build-host>/Thor-256k-chunked-20261207/`（原 12-06 档案 `<build-host>:<build-host>/Thor-qwen4-edgellm-mm-20261206/`）
- **完整部署与技术总账**：见同目录 `DEPLOY-RECORD-20261207.md`（与 <build-host> `DEPLOY-FINAL-20261207.md` 同步）

## 当前现役服务（:8080）
- **二进制**：`<board-data>/qwen4-edgellm/qwen4_http_server_mm_v3`
  - **SHA256**：`7c39a4356e6cca5fef8b8324683ad8443e8921a9544309a1bb475fe240b72837`
  - **特性**：Edge-LLM v0.12.0 + `chunked-prefill-v0120.patch`（`bs=1` 16K 分块预填充支持 256K 上下文、`16 MiB` 输入上限、跨块视觉偏移、MTP 投机 `--drafting-step 1`）
- **启动脚本**：`<board-data>/qwen4-edgellm/start-cpp-server.sh`（旧版备份 `start-cpp-server.sh.bak-pre-v3`，旧二进制 `qwen4_http_server_mm` 保留）
- **引擎目录**：`<board-data>/qwen4-edgellm/engines-256k-mm-bs1`（`spec_base.engine` + `spec_draft.engine` + `visual/visual.engine`，`max_input_len=16384`, `max_kv_cache_capacity=262144`, `bs=1`）
- **权重目录**：`<board-data>/qwen4-edgellm/ckpt`（**标准 RadixArk NVFP4**，`NO_KITANI`，非 Uncensored）
- **默认对外参数**：`--port 8080 --served-model-name qwen4-35b --drafting-step 1`，默认 `temperature=0.3`、`enable_thinking=true`、`reasoning_effort=high`、`multimodal=1`

## 实测验收基线（2026-12-07）
- 短图多模态：`0.16s / 0.14s`（红/蓝图准确识别）
- 跨块多模态（`mmlong:32000`）：`ptok=30,720`，`14.51s`，命中 `GREEN-CHUNK-77`
- 长上下文捞针：`131072`（`ptok=125,636`, `107.56s`, `KEY-131072-OK`）；`250000`（`ptok=239,609`, `304.69s`, `KEY-250000-OK`）
- Decode 速度（512 tok）：中文 `44.80 / 46.11 t/s`；代码 `50.04 / 48.18 t/s`
- 测后资源：`54Gi/58Gi`（`avail 4.5Gi`, `Swap 0B`），`HugePages_Free: 6477/26624`

## 重启与回滚命令
```bash
# 安全重启（切勿双开导致 OOM，切勿用 pkill -f 匹配命令行自身）
ps aux | grep '[q]wen4_http_server'
kill -9 <PID> && sleep 4
cd <board-data>/qwen4-edgellm
setsid nohup bash ./start-cpp-server.sh > server-mm-v3-20261207.log 2>&1 < /dev/null &
```
