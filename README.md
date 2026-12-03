# Thor Edge-LLM — TensorRT 11.4.1 cu13 栈

NVIDIA DRIVE Thor（sm_110）上 **TensorRT Edge-LLM + TRT 11.4.1 + CUDA 13（cu13 栈）**
的部署与评测项目。本仓按**模型/评测变体**分目录，同一路线（Edge-LLM on Thor）+
同一框架（TRT 11.4.1 + cu13）的所有工作都归入本仓，按变体追加，不另开仓。

> 对外口径：测试在空闲的 Thor 主机上进行，本仓及所有子目录**不带具体主机号**
> （Thor01/03/05 等），统一写 **Thor**。

## 变体目录

| 目录 | 模型 | 形态 | 结果 |
|---|---|---|---|
| [`apex-35b-text/`](apex-35b-text/) | APEX Qwen3.8-35B Abliterated（MoE 128 experts）NVFP4+MTP | 文本 decode | bs1 42.9 / bs2 61.7 t/s（对照 CUDA12.8 68.0，-9%） |
| [`qwen38-27b-mm-dflash2/`](qwen38-27b-mm-dflash2/) | RadixArk Qwen3.8-27B NVFP4 + DFlash2 draft | 多模态（图文）DFlash2 投机解码 | Spec ON 25.75 / vanilla 13.95 t/s，配对加速 **1.846x** |

两个变体共用同一套 cu13 栈（CUDA 13.2/13.4 兼容层 + TRT 11.4.1 + Edge-LLM 0.11
重建插件），差异在模型与评测形态。

## 为什么是 TRT 11.4.1

- **TRT 10.16（Edge-LLM 0.11 默认）在 cu13 兼容层上 multi-stream 初始化 segfault**
  （rc=139），无 BuilderFlag 可关，属 TRT 10.16 × cu13 兼容层 bug。
- **TRT 11.4.1 修复该 bug**，是 cu13 栈跑 35B MoE / 多模态 DFlash2 的最低可行版本。
- 27B 单流 plan（TRT 10.13）不受影响；35B MoE 与多模态路径触发 multi-stream 才暴露。

## 发布边界（两变体通用）

- **不发布**：NVIDIA 专有件（TensorRT 运行时、CUDA userland/compat、cuBLAS）、
  模型权重、tokenizer、LLM/DFlash2 引擎。各变体 README 给出官方获取链接 + 校验和。
- **大文件**：超过 GitHub 单文件 100MB 上限的产物（如 `visual.engine`、
  `model.onnx.data`）放 ModelScope（`navyyang` 账号），仓内给链接 + SHA256。
- 二进制保留测试时的 SHA256（不 strip，strip 会破坏已验证哈希）；编译期 build-tree
  路径字符串保留（无 IP/人名/主机号，属构建主机路径，非板路径）。

## 许可

- 本仓文档/脚本：见各变体 `LICENSE-NOTICE.md` / `NOT-REDISTRIBUTED.md`。
- 上游 TensorRT-Edge-LLM：Apache-2.0（`https://github.com/NVIDIA/TensorRT-Edge-LLM`）。
- 模型权重许可见各自模型卡（RadixArk / APEX）。
