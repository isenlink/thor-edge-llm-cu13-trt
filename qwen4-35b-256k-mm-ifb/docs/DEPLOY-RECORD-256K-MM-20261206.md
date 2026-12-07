# Thor Qwen4-35B 256K 多模态部署记录（2026-12-06，Hermes）

> 按 Thor 方式部署（（owner）指令）。执行：Hermes（Hermes）。
> 板：Thor（<board>:8080），统一内存 58G，开机大页 26624×2M=52G（全预留）。

## 部署内容（与 Thor 完全同款）

| 组件 | 来源 | 校验 |
|---|---|---|
| 权重 ckpt 11 分片 44G | <build-host> <model-lib>/qwen4-35b-radixark-nvfp4-20261204/ | 抽验 01/06/11 sha256 双端一致 |
| 引擎 engines-256k-mm-bs1（spec_base 19M + spec_draft 1.6G + visual 13M） | Thor 板上直拷 | 三件 sha256 双端一致 |
| 二进制 qwen4_http_server_mm | <build-host>/Thor-qwen4-edgellm-mm-20261206/bin/（<toolchain-agent> 编译） | SHA256 accd6103… |
| v0120bin 插件库 644M | Thor 板上直拷 | — |
| deploy/cu13 运行库（trt1150lib 2.8G + cu135lib 1.5G + compat135 1.1G） | Thor 板上直拷 | — |
| 启动脚本 start-cpp-server.sh | 照抄 Thor（路径一致） | — |

## 板上路径
- `<board-data>/qwen4-edgellm/`：ckpt/ + engines-256k-mm-bs1/ + qwen4_http_server_mm + v0120bin/ + start-cpp-server.sh + server-mm-20261206.log
- `<board-data>/deploy/cu13/`：三运行库

## 验证（2026-12-06 14:2x-14:3x）
- 服务：`qwen4-edgellm HTTP server on :8080 (model=qwen4-35b, multimodal=1, thinking=high)`
- 文本：正常（thinking high）
- 图片（1×1 红图 base64）：正确识别"纯红色块"——多模态 ✅
- 速度（512tok×3，temp 0）：**43.0/47.6/48.3 均值 46.3 t/s**（对照 Thor 同款 39.8——Thor 快 16%，52G 开机大页之功）
- 内存：54G used / 4G available（服务 ~42G 从大页池走）

## 空间腾挪（清理前均有 <build-host> 归档）
- radixark-dflash2-block8-v1 17G：README-已迁移标记（源在 <model-lib>/Thor-repro-kit-20261023-v2/）→ 清
- radixark-edge27b 21G：qwen3.8 旧权重（<build-host> <model-lib>/embedl-qwen38-27b-thor 41G 完整归档）→ 清
- 清后 58G 可用 → 部署占用 46G

## 注意事项
- 旧 qwen3.8-27b 服务（TRT EdgeLLM 0.11.0+DFlash2）板重启后未自起，8080 已被 qwen4 mm 接管；恢复旧服务需先停 qwen4 mm
- bs=1（kMaxBatch=1 规避合批死锁）、PLE 8M slots、256K KV——与 Thor 同款坑位全部继承

---


- **升级动机**：12-06 版 `qwen4_http_server_mm` 受 `max_input_len=16384` 限制，单轮 >16K 输入报 500；且 Thor 此前被误挂入 `qwen4-35b-un` 组。
- **升级内容**：
  - 停旧进程（PID `10664`），原 `start-cpp-server.sh` 备份为 `start-cpp-server.sh.bak-pre-v3`，部署 `qwen4_http_server_mm_v3`（SHA256 `7c39a4356e6cca5fef8b8324683ad8443e8921a9544309a1bb475fe240b72837`）并开启 `--drafting-step 1`。
- **验证摘要**：`mm` `0.16s/0.14s`、`mmlong:32000` (`14.51s`, `GREEN-CHUNK-77`)、`131072` (`107.56s`, `KEY-131072-OK`)、`250000` (`ptok=239609`, `304.69s`, `KEY-250000-OK`) 均 PASS；Decode `44.80–50.04 t/s`；测后 `54Gi/58Gi`, `Swap 0B`, `HugePages_Free 6477/26624`。
- **完整总账**：`<build-host>/Thor-256k-chunked-20261207/DEPLOY-FINAL-20261207.md`
