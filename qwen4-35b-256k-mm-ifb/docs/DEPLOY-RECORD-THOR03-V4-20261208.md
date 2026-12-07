# Thor Qwen4-35B-A3B Edge-LLM v0.12.0 `v4` 修复升级记录（2026-12-08）

- **目标硬件**：NVIDIA DRIVE Thor (`sm_110` / `sm_110a`, 64 GiB 统一内存, DriveOS CU13 + TRT 11.5.0.63)
- **基础路线**：TensorRT-Edge-LLM v0.12.0 + `chunked-prefill-v0120.patch`（`bs=1`, 256K Chunked Prefill, MTP `--drafting-step 1`, 多模态 `visual.engine`）
- **现役源码 / 构建脚本**：`src/http_server_thor03_v4.cpp` / `src/build_thor03_v4.sh`（宿主机工程对应 `src/http_server_v4.cpp` / `src/build_v4.sh`）
- **产物二进制**：`bin/qwen4_http_server_mm_thor03_v4`（板上部署名 `qwen4_http_server_mm_v4`）
- **SHA256（本仓发布件）**：`c9ede8de5fbff20a24b15a749a87c3645a61e2c691d68ff9a1c9128b7848cbfb`（原构建件 `3b4fbbffb322163ae982f0208b20690fafb482f337e49f01e8a525cd8078f0a7`，发布前对二进制内嵌构建路径做等长字符串替换，见 README「SHA 链说明」）

---

## 一、升级背景（对比 `v3` 与早期 `v4/v5-ifb`）

1. 原 `v3` 服务端（`http_server.cpp`）在 `Thor` 上仅支持非流式响应，且 `Tokenizer::decode` 默认按 `skipSpecialTokens` 处理会剥离 `</think>`，导致思考过程与正文粘连在 `choice.message.content` 中，同时缺少 `GET /health` 与 OpenAI SSE 流式输出。
2. 此前归档的 `http_server.cpp`（Thor `v4`）与 `http_server_v5_ifb.cpp`（Thor `v5-ifb`）主要围绕 Context Cache 与 IFB 并发化，未包含 Token ID 级 `reasoning_content` 拆分及 `reasoning_effort` 容错规范化。
3. 本次在不切换引擎与不改 `pico` 的前提下，直接在 Edge-LLM v0.12.0 C++ 服务端层面完成协议修复并上线验证。

---

## 二、核心修改点（`http_server_v4.cpp`）

1. **`reasoning_content` 与 `content` 干净分离（非流式 & SSE 流式一致）**
   - 服务端通过 `tokenizer::Tokenizer::loadFromHF(ckptDir)` 加载分词器，识别 `<think>`（ID `248068`）与 `</think>`（ID `248069`）。
   - 结合 Qwen4 Jinja 模板开启思考时在 Prompt 末尾预置 `<think>` 的特性，以 `startsInThink = enableThinking && reasoningEffort != "off"` 初始化状态机：
     - **非流式**：`splitAndDecodeOutput()` 按 token ID 将思考序列与正文序列拆分后再分别 `decode(..., /*skipSpecialTokens=*/true)`，并清理 `</think>` 后的前导换行，独立输出 `choice.message.reasoning_content` 与 `choice.message.content`。
     - **流式**：`consumeStreamToSocket()` 配合 UTF-8 增量状态机逐 token 解码，按 `inThink` 状态切换推送 `delta.reasoning_content` 与 `delta.content`。
2. **标准 OpenAI SSE 流式输出（`stream: true`）**
   - 接入 `rt::StreamChannel`（`streamInterval=1`），支持 `stream_options.include_usage`、`data: [DONE]` 结束帧以及客户端断连 `ch->cancel()`。
3. **`reasoning_effort` / 思考开关规范化（防 Qwen4 Jinja 模板 500）与参数补全**
   - 统一解析 `enable_thinking`、`reasoning_effort`（含 `chat_template_kwargs.reasoning_effort`）与 `thinking.type`（`disabled` / `enabled` / `adaptive`）。
   - 将 `none` / `disabled` / `off` 规范映射为 `off` 并设置 `enableThinking=false`；将 `medium` 映射为 `high`，避免 Qwen4 Jinja 模板仅接受 `xhigh/high/low/off` 导致的 500 报错。
   - 补齐 `max_completion_tokens`、`stop`、`top_p`、`top_k`、`seed` 及 `Transfer-Encoding: chunked` 请求体读取。
4. **新增 `GET /health` 健康检查接口**
   - 返回：`{"backend":"edgellm-cpp","max_batch_size":1,"model":"qwen4-35b","multimodal":true,"reasoning_separation":true,"status":"ok","streaming":true}`。

---

## 三、实测验收结果（2026-12-08）

| 测试项 | 实测结果 |
|---|---|
| `GET /health` | `200 OK`：`reasoning_separation: true`, `streaming: true`, `multimodal: true`, `max_batch_size: 1` |
| 非流式（默认 / `reasoning_effort="medium"`） | `200 OK`：`reasoning_content` 独立输出（`rc_len=66`），`content='4'`，传 `medium` 不再 500 |
| 非流式（`enable_thinking=false` / `reasoning_effort="none"`） | `200 OK`：无 `reasoning_content` 字段，仅返回 `content='4'` |
| SSE 流式（`stream=true`, `include_usage=true`） | `text/event-stream; charset=utf-8`，依次推送 `delta.reasoning_content` chunks（8~12 个）与 `delta.content`（`'4'`），含 `usage` 与 `data: [DONE]` |
| SSE 流式（`stream=true` 关思考） | `rc_chunks=0`，仅推送 `delta.content`，含 `usage` 与 `[DONE]` |
| 短图多模态（`probe_chunked.py mm`） | `MM red: dt=0.16s ('红色')`；`MM blue: dt=0.13s ('蓝色')` |
| 32K 跨块多模态（`mmlong:32000`） | `status=200`, `dt=14.59s`, `ptok=30720`, 输出 `GREEN-CHUNK-77\n\n图片是绿色的。` |
| Decode 速度（512 tok） | `zh_prose`: **`46.87 t/s`** (`think=False`) / **`46.08 t/s`** (`think=True`)；`code_py`: **`50.30 t/s`** (`think=False`) / **`48.39 t/s`** (`think=True`) |
| 大页余量 | `HugePages_Free: 453 / 20600`（与 `v3` 持平，无额外内存开销） |

---

## 四、回滚至 `v3`

```bash
cp -p <board-data>/qwen4-edgellm/start-cpp-server.sh.bak-pre-v4 <board-data>/qwen4-edgellm/start-cpp-server.sh
cp -p <board-data>/qwen4-edgellm/start-256k-chunked.sh.bak-pre-v4 <board-data>/qwen4-edgellm/start-256k-chunked.sh
# 精准 PID 停服并重新拉起即可回退至 qwen4_http_server_mm_v3
```
