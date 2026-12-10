# Thor Edge-LLM — TensorRT cu13 栈

NVIDIA DRIVE Thor（sm_110 / sm_110a）上 **TensorRT Edge-LLM + cu13 兼容层** 的部署与评测项目。
本仓按**模型/评测变体**分目录，同一路线（Edge-LLM on Thor）+ 同一框架（Edge-LLM 0.11/0.12 +
cu13 栈）的所有工作都归入本仓，按变体追加，不另开仓；**同一变体的不同 TRT 版本放在
变体目录下的版本子目录**（如 `apex-qwen38-35b-text/trt-11.4.1/`、`apex-qwen38-35b-text/trt-11.5.0/`）。

当前三条评测线：APEX Qwen3.8-35B 文本 decode、Qwen3.8-27B 多模态 DFlash2、以及
**Qwen4-35B-A3B 256K 长上下文 + 多模态 + In-Flight Batching**（`qwen4-35b-256k-mm-ifb/`，
Edge-LLM v0.12.0 + TRT 11.5.0，含完整运维经验文档 `OPERATIONS-CHEATSHEET.md`）；
另有共用底座 `cuda13-stack/`（CUDA 13.5 栈，2026-12-09 入库，见下）。

> 对外口径：测试在空闲的 Thor 主机上进行，本仓及所有子目录**不带具体主机号**
> （Thor01/03/05 等），统一写 **Thor**。

## 变体目录

| 目录 | 模型 | 形态 | 结果 |
|---|---|---|---|
| [`apex-qwen38-35b-text/`](apex-qwen38-35b-text/) | APEX Qwen3.8-35B Abliterated（MoE 128 experts）NVFP4+MTP | 文本 decode | TRT 11.5.0（cu13.5）bs2 **95.0 t/s**（当前纪录，距 100 t/s 目标差 5%）；TRT 11.4.1（cu13.2）87.7 t/s |
| [`qwen38-27b-mm-dflash2/`](qwen38-27b-mm-dflash2/) | RadixArk Qwen3.8-27B NVFP4 + DFlash2 draft | 多模态（图文）DFlash2 投机解码 | Spec ON 25.75 / vanilla 13.95 t/s，配对加速 **1.846x** |
| [`qwen4-35b-256k-mm-ifb/`](qwen4-35b-256k-mm-ifb/) | RadixArk Qwen4-35B-A3B-NVFP4（HF 开源）| 256K 长上下文 + 多模态 + In-Flight Batching（Edge-LLM v0.12.0，TRT 11.5.0）| 250K 捞针 PASS；128K 续聊缓存 **75.7x**；bs=2 并发聚合 **76.8 t/s**；运维经验见 [`docs/OPERATIONS-CHEATSHEET.md`](qwen4-35b-256k-mm-ifb/docs/OPERATIONS-CHEATSHEET.md) |

底座（非评测变体，供上面三条线复用）：[`cuda13-stack/`](cuda13-stack/) —— CUDA 13.5 交叉编译/运行栈，含 STACK.json 官方包坐标、获取/校验脚本与方法论文档；二进制不入 git，按 sha256 从官方源自取。**现役底座为 `versions/13.5.76-13.11.0.59-cu135u1/`（CUDA 13.5 Update 1，2026-12-10 上线验收）**；`versions/13.5.37-13.10.0.20/`（12-09 GA）与 `versions/13.2-runtime-legacy/` 为历史基线。

三个变体共用同一套 cu13 栈（CUDA 13.2/13.5 兼容层 + TRT 11.4.1/11.5.0 + Edge-LLM
0.11/0.12 重建插件），差异在模型、Edge-LLM 版本、TRT 版本与评测形态。

## 本地部署现役状态（2026-12-10）

本地 Thor 主机已**全面升级到 Qwen4-35B-A3B**：多台 Thor 主机（sm_110a）以
`pico-qwen4 v0.6.0`（**CU13.5U1 全栈** + DFlash2 投机 + 引擎内置 27L BF16 ViT，
4×262K 上下文）在 8080 端口提供 `qwen4-35b` 服务，`/health` 验收
`{"status":"ok","model":"qwen4-35b"}`。**v0.6.0 起 pico 线不再依赖 TensorRT**
（现役二进制 ldd 零 nvinfer；TRT 11.4.1/11.5.0 仅存于本仓 Edge-LLM 评测线）。
Qwen4-35B-A3B 256K 多模态线（`qwen4-35b-256k-mm-ifb/`）为当前主力部署形态。

### 现役部署实测数据（2026-12-10 上线验收，Thor · sm_110a · 50 GiB 大页 · GPU 锁频 1.53 GHz）

**升级对照（v0.5.0 基线 → v0.6.0 + CU13.5U1 + `PICO_HC4_L2_PIN=0`）**：

| 档位 | v0.5.0 基线 | **v0.6.0 + CU13.5U1（现役）** | 变化 |
|---|---|---|---|
| 纯引擎 Decode 单路 | 87.1 tok/s | **87.2 tok/s** | 持平 |
| 4 并发聚合 Decode | 230.9 agg tok/s | **230.9 agg tok/s** | 持平 |
| 20K Prefill（T=20480） | — | **9,307 tok/s** | — |
| HTTP `code_1x`（no-thinking） | 158.2 tok/s | **161.9 tok/s** | +2.3% |
| HTTP `struct_1x` | 208.8 tok/s | **215.9 tok/s** | +3.4% |
| HTTP `code_4x` 4 并发聚合 | 217.4 tok/s | **245.2 tok/s** | +12.8% |
| HTTP `prefill_24k`（23,584 tok） | 7,563 tok/s | **8,693.9 tok/s**（捞针中） | **+15.0%** |
| HTTP `prefill_96k`（94,148 tok） | 7,193 tok/s | **8,664.3 tok/s**（捞针中） | **+20.5%** |
| 纯引擎长文 Prefill 24K / 128K / 256K | 8,218 / 7,969 / 7,685 tok/s | **9,307 / 8,935 / 8,521 tok/s** | +13.3% / +12.1% / +10.9% |
| 145K 全冷启动（`/flush_cache` 强制 cached=0） | — | **8,187.6 tok/s**（捞针命中） | — |

**离线正确性自检**（`env -i` 零环境变量）：`--test-kernels` **63/63 PASS**、
`--test-prefix-cache` **7/7 PASS**（bit-exact）、`--test-parity` **11/11 PASS**
（100% bit-exact，DFlash2 ON 122.3 vs OFF 71.6 tok/s）、`--test-batch4` **4/4 PASS**。

> ⚠️ 口径说明：上表对照基线为 v0.5.0（12-09 GA 栈）；若误用 v0.6.0 默认参数
> （`PICO_HC4_L2_PIN=5`，18 MiB Persisting L2 Cache 与 620.52 compat 冲突），
> 20K Prefill 会腰斩至 ~3,450–3,840 tok/s——生产必设 `PICO_HC4_L2_PIN=0`，
> 根因与修复过程见 [`cuda13-stack/versions/13.5.76-13.11.0.59-cu135u1/README.md`](cuda13-stack/versions/13.5.76-13.11.0.59-cu135u1/README.md)。
> 完整算子级 profile 分解（embed/PLE/HC4/GDN30/QSA10/MoE40 逐算子耗时）见
> pico 部署档案仓 `DEPLOY-RECORD-PICO-V060-CU135U1-20261210.md` 第五节。

Qwen3.8 系列（APEX Qwen3.8-35B 文本、Qwen3.8-27B 多模态 DFlash2）作为**历史评测线
保留**——其测速数据、cu13 兼容层阻塞证据链、TRT 版本对照仍有文档价值，但不再是
本地现役部署模型。新增部署一律基于 Qwen4-35B-A3B + CU13.5U1 栈
（`cuda13-stack/versions/13.5.76-13.11.0.59-cu135u1/`）。

> 对外口径：本仓不带具体主机号，本地 Thor 主机统一称 **Thor 主机**。

## 推荐 TRT 11.5（最低可行 TRT 11.4.1）

- **TRT 10.16（Edge-LLM 0.11 默认）在 cu13 兼容层上 multi-stream 初始化 segfault**
  （rc=139），无 BuilderFlag 可关，属 TRT 10.16 × cu13 兼容层 bug。
- **TRT 11.4.1 修复该 bug**，是 cu13 栈跑 35B MoE / 多模态 DFlash2 的最低可行版本。
- 27B 单流 plan（TRT 10.13）不受影响；35B MoE 与多模态路径触发 multi-stream 才暴露。
- **TRT 11.5.0（CUDA 13.5）为当前推荐版本**：apex-qwen38-35b-text 上 decode 87.7 → 95.0 t/s（+8.3%）。

## 发布边界（各变体通用）

- **不发布**：NVIDIA 专有件（TensorRT 运行时、CUDA userland/compat、cuBLAS）、
  模型权重、tokenizer、ONNX、LLM/DFlash2 引擎。各变体 README 给出官方获取链接 + 校验和。
  `cuda13-stack/` 底座同理：运行库/垫片/工具链二进制不入 git，`STACK.json` 给官方源
  sha256 坐标，`scripts/fetch_stack.py` 自取校验（详见其 `LICENSE-NOTICE.md` 与 `docs/06-publish.md`）。
- **大文件**：超过 GitHub 单文件 100MB 上限的产物（如 `visual.engine`、
  `model.onnx.data`）放 ModelScope（`navyyang` 账号），仓内给链接 + SHA256。
- 二进制保留测试时的 SHA256（不 strip，strip 会破坏已验证哈希）；编译期 build-tree
  路径字符串保留（无 IP/人名/主机号，属构建主机路径，非板路径）。

## 许可

- 本仓文档/脚本：见各变体 `LICENSE-NOTICE.md` / `NOT-REDISTRIBUTED.md`。
- 上游 TensorRT-Edge-LLM：Apache-2.0（`https://github.com/NVIDIA/TensorRT-Edge-LLM`）。
- 模型权重许可见各自模型卡（RadixArk / APEX）。
