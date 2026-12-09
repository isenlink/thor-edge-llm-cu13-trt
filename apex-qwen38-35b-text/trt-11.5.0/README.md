# Edge-LLM APEX Qwen3.8-35B — TRT 11.5.0 cu13 栈部署包

APEX Qwen3.8-35B Abliterated（MoE 128 experts）在 NVIDIA Thor（sm_110）上以
**TensorRT 11.5.0 + CUDA 13.5 兼容层（cu13 栈）** 运行的完整工具链与文档。

- 归档日期：2026-12-03
- 测试机：Thor（sm_110）
- 模型：APEX Qwen3.8-35B Abliterated，NVFP4 量化（权重不在此包内）
- 测速定稿：`../docs/APEX-QWEN38-35B-BENCH-FINAL.md`

## 版本矩阵（同引擎参数，bs2 + MTP step=1）

| TRT 版本 | CUDA 兼容层 | decode 吞吐（5 批均值） | 备注 |
|---|---|---|---|
| 10.16（cu12.8 v2） | CUDA 12.8 | 68.0 t/s | 基线 |
| 11.4.1.31 | CUDA 13.2 | 87.7 t/s | cu13 栈最低可行版本 |
| **11.5.0.63** | **CUDA 13.5** | **95.0 t/s** | 当前纪录，距 100 t/s 目标差 5% |

PDL 对照（11.5.0）：默认开 95.0 vs `EDGELLM_ENABLE_PDL=0` 93.2，PDL 贡献 +1.9%，保持默认。

## 与 11.4.1 的差异

- **TRT 11.5.0.63**（SBSA aarch64，CUDA 13.5）：6 个 .so + `libnvinfer_builder_resource_sm110.so.11.5.0`
- **CUDA 13.5 库栈**：compat_orin + libcudart 13.5.37 + libcublas 13.10.0.20（SBSA deb，LD_PRELOAD 三库）
  ——与仓库根 [`cuda13-stack/`](../../cuda13-stack/) 入库的栈逐件同源（三库 sha256 见
  `cuda13-stack/versions/13.5.37-13.10.0.20/MANIFEST.sha256`，与本目录 `checksums.md` 一致）；
  官方包坐标与获取脚本见 [`cuda13-stack/versions/13.5.37-13.10.0.20/STACK.json`](../../cuda13-stack/versions/13.5.37-13.10.0.20/STACK.json)
- 引擎参数与 11.4.1 完全一致：bs2 / maxInputLen=8192 / maxKVCacheCapacity=262144 / maxVerifyTreeSize=4
- 插件 v7 交叉编译产物（TRT 11.5.0 编译），接口不变

## 目录结构

```
├── README.md                     # 本文件
├── checksums.md                  # 二进制 + NVIDIA 专有库 sha256
├── scripts/
│   ├── build_apex_trt1150.sh     # 引擎构建脚本（参数化，环境变量占位）
│   ├── test_1150.sh              # 测速脚本（bs2 + MTP step=1）
│   └── test_1150_nopdl.sh        # PDL=0 对照（薄封装）
├── test/
│   └── decode_bench10_greedy.json  # 10 请求 decode 测速输入（与 11.4.1 共用）
└── binaries/                     # 开源 Edge-LLM 交叉编译产物（aarch64，TRT 11.5.0 编译）
    ├── libNvInfer_edgellm_plugin.so.1.0
    ├── llm_build
    ├── llm_bench
    └── llm_inference
```

## 运行环境（板上）

```bash
export LD_LIBRARY_PATH=<deploy>/cu13/trt1150lib:<compat_orin>:<cu135lib>
export LD_PRELOAD=<cu135lib>/libcudart.so.13.5.37:<cu135lib>/libcublas.so.13.10.0.20:<cu135lib>/libcublasLt.so.13.10.0.20
export EDGELLM_PLUGIN_PATH=<deploy>/cu13/trt1150bin/libNvInfer_edgellm_plugin.so
```

## 引擎构建

```bash
# base（spec 主模型，~6 分钟）
llm_build --onnxDir <onnx>/llm --engineDir <engines> \
  --maxBatchSize 2 --maxInputLen 8192 --maxKVCacheCapacity 262144 \
  --maxVerifyTreeSize 4 --specBase

# draft（MTP 草稿模型，~4 分钟）
llm_build --onnxDir <onnx>/mtp_draft --engineDir <engines> \
  --maxBatchSize 2 --maxInputLen 8192 --maxKVCacheCapacity 262144 \
  --maxDraftTreeSize 4 --specDraft
```

**坑位**（与 11.4.1 相同）：
- `llm_build` 后台重定向到文件会静默失败——**必须前台 ssh 跑**
- 磁盘满会截断 external 权重拷贝——构建前确认余量 ≥ 40G
- 缺 `libnvonnxparser.so.11` 时 llm_build 直接 127——TRT 库要带全 6 个 .so

## 推理 / 测速

```bash
llm_inference --engineDir=<engines> --checkpointDir=<hf> \
  --inputFile=test/decode_bench10_greedy.json --outputFile=out.json \
  --specDecode --specDraftTopK=1 --specDraftStep=1 --specVerifySize=4 \
  --warmup=1 --batchSize=2
```

- **step=1 是最优**：step=3 只有 42.9/61.7 t/s（bs1/bs2），多步接受率衰减快
- 参数必须 `--key=value` 格式（空格分隔会报错）
- 测速用 llm_inference 的 Progress 时间戳法（≥5 批取均值）

## 测速结果（Thor，2026-12-03）

| 口径 | decode 吞吐 |
|------|------------|
| bs2 + MTP step=1（5 批均值） | **95.0 t/s** |
| PDL=0 对照（5 批均值） | 93.2 t/s |
| 对照：TRT 11.4.1（cu13.2） | 87.7 t/s |
| 对照：CUDA 12.8 栈 v2（TRT 10.16） | 68.0 t/s |
| 35B 目标 | 100 t/s（缺口 5%） |

spec_acceptance 1.305。完整数据与证据链见 `../docs/APEX-QWEN38-35B-BENCH-FINAL.md`。

## 发布说明（GitHub）

**可发布**：`scripts/`、`test/`、`binaries/`（开源源码编译产物）、本 README、`checksums.md`。
**禁止发布**：NVIDIA 专有件（TRT 11.5.0 库、CUDA 13.5 兼容层）、模型权重、引擎文件、ONNX。
GitHub 版本中，禁发布项以 `checksums.md` + 下表获取指引替代。

### 禁发布项获取指引

| 资产 | 获取途径 | 版本/说明 |
|------|---------|----------|
| TensorRT 11.5.0 核心库（6 个 .so + sm110 builder resource） | 官方下载页（需注册 NVIDIA 开发者账号）：https://developer.nvidia.com/tensorrt-download | TensorRT **11.5.0.63**，SBSA aarch64，CUDA 13.5 版。取包后按 `checksums.md` 校验 sha256 |
| CUDA 13.5 兼容层（compat_orin + runtime 库） | apt 仓库：https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/sbsa/ | cuda-compat-orin **13.5** + libcudart 13.5.37 / libcublas 13.10.0.20 / libcublasLt 13.10.0.20（SBSA deb）。板上 LD_PRELOAD 依赖后三者 |
| 模型权重（APEX Qwen3.8-35B Abliterated） | HuggingFace：https://huggingface.co/IsValorum/Qwen3.8-35B-A3B-Distill-APEX-I-MiniPlus-V2.1-Abliterated | 本包实际使用 **NVFP4 量化版**（由上述 HF 原始权重量化，量化产物内部归档，不公开）；量化配方见 `../docs/APEX-QWEN38-35B-BENCH-FINAL.md` |
| ONNX（llm/ + mtp_draft/，~39G） | **可重建**：Edge-LLM 0.11 exporter（源码 https://github.com/NVIDIA/TensorRT-Edge-LLM.git 对应 0.11 版本） | 前置：NVFP4 量化权重 + Edge-LLM 0.11 环境 |
| 引擎文件（spec_base.engine / spec_draft.engine / external 权重） | **可重建，无需分发**：`scripts/build_apex_trt1150.sh` | 前置：ONNX + TRT 11.5.0 库 + 本包 `binaries/`。构建约 10 分钟（base 6min + draft 4min），板上需 ≥40G 余量 |
