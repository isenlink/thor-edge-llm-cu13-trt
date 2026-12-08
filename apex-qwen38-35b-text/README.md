# Edge-LLM APEX Qwen3.8-35B — cu13 栈部署包（TRT 11.4.1 / 11.5.0）

APEX Qwen3.8-35B Abliterated（MoE 128 experts）在 NVIDIA Thor（sm_110）上以
**TensorRT Edge-LLM 0.11 + cu13 兼容层** 运行的完整工具链与文档。
本目录按 **TRT 版本** 分子目录，同一模型/评测形态的所有版本归入此处。

- 归档日期：2026-12-03
- 测试机：Thor（sm_110）
- 模型：APEX Qwen3.8-35B Abliterated，NVFP4 量化（权重不在此包内）
- 测速定稿：`docs/APEX-QWEN38-35B-BENCH-FINAL.md`

## 版本矩阵（同引擎参数：bs2 / maxInputLen=8192 / maxKVCacheCapacity=262144 / maxVerifyTreeSize=4）

| 目录 | TRT 版本 | CUDA 兼容层 | decode 吞吐（bs2 + MTP step=1，5 批均值） | 状态 |
|------|---------|------------|------------------------------------------|------|
| [`trt-11.4.1/`](trt-11.4.1/) | 11.4.1.31 | CUDA 13.2 | 87.7 t/s | cu13 栈最低可行版本 |
| [`trt-11.5.0/`](trt-11.5.0/) | 11.5.0.63 | CUDA 13.5 | **95.0 t/s** | **当前纪录**（距 100 t/s 目标差 5%） |

对照基线：CUDA 12.8 栈 v2（TRT 10.16）68.0 t/s。

## 为什么是 TRT 11.4.1+

- **TRT 10.16（Edge-LLM 0.11 默认）在 cu13 兼容层上 multi-stream 初始化 segfault**
  （rc=139，"Number of total worker streams is 3" 后崩），无 BuilderFlag 可关，
  属 TRT 10.16 × cu13 兼容层 bug。
- **TRT 11.4.1 修复该 bug**，是 cu13 栈跑 APEX 35B NVFP4+MTP 的最低可行版本。
- 27B（TRT 10.13 单流 plan）不受影响；35B MoE 引擎触发 multi-stream 才暴露。
- TRT 11.5.0 在 11.4.1 基础上 decode 再提升 8.3%（87.7 → 95.0 t/s）。

## 目录结构

```
├── README.md                     # 本文件（版本矩阵）
├── docs/
│   └── APEX-QWEN38-35B-BENCH-FINAL.md   # 测速定稿 + cu13 阻塞证据链（已脱敏）
├── trt-11.4.1/                   # TRT 11.4.1 版本包
│   ├── README.md                 # 版本 runbook
│   ├── LICENSE-NOTICE.md         # 许可说明（NVIDIA 专有资产清单）
│   ├── checksums.md              # 全部二进制 sha256
│   ├── scripts/                  # 引擎构建 + 推理/测速脚本
│   ├── test/                     # 冒烟/测速输入
│   └── binaries/                 # 开源 Edge-LLM 交叉编译产物（aarch64）
└── trt-11.5.0/                   # TRT 11.5.0 版本包
    ├── README.md                 # 版本 runbook
    ├── checksums.md              # 二进制 + NVIDIA 专有库 sha256
    ├── scripts/                  # 引擎构建 + 测速脚本（参数化）
    ├── test/                     # decode 测速输入
    └── binaries/                 # 开源 Edge-LLM 交叉编译产物（aarch64）
```

## 发布边界

- **不发布**：NVIDIA 专有件（TensorRT 运行时、CUDA userland/compat、cuBLAS）、
  模型权重、tokenizer、ONNX、LLM 引擎。各版本 README 给出官方获取链接 + 校验和。
- 二进制保留测试时的 SHA256（不 strip，strip 会破坏已验证哈希）。

## 许可

- 本目录文档/脚本：见 `trt-11.4.1/LICENSE-NOTICE.md`。
- 上游 TensorRT-Edge-LLM：Apache-2.0（`https://github.com/NVIDIA/TensorRT-Edge-LLM`）。
- 模型权重许可见模型卡（APEX）。
