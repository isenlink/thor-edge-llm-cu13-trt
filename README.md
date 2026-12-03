# Edge-LLM APEX Qwen3.8-35B — TRT 11.4.1 cu13 栈部署包

APEX Qwen3.8-35B Abliterated（MoE 128 experts）在 NVIDIA Thor（sm_110）上以
**TensorRT 11.4.1 + CUDA 13.2 兼容层（cu13 栈）** 运行的完整工具链与文档。

- 归档日期：2026-12-03
- 测试机：Thor T5000（sm_110，24GB 统一内存）
- 模型：APEX Qwen3.8-35B Abliterated，NVFP4 量化（权重不在此包内）
- 测速定稿：`docs/APEX-QWEN38-35B-BENCH-FINAL.md`

## 为什么是 TRT 11.4.1

- **TRT 10.16（Edge-LLM 0.11 默认）在 cu13 兼容层上 multi-stream 初始化 segfault**
  （rc=139，"Number of total worker streams is 3" 后崩），无 BuilderFlag 可关，
  属 TRT 10.16 × cu13 兼容层 bug。
- **TRT 11.4.1 修复该 bug**，是 cu13 栈跑 APEX 35B NVFP4+MTP 的最低可行版本。
- 27B（TRT 10.13 单流 plan）不受影响；35B MoE 引擎触发 multi-stream 才暴露。

## 目录结构

```
├── README.md                     # 本文件
├── LICENSE-NOTICE.md             # 许可说明（NVIDIA 专有资产清单）
├── checksums.md                  # 全部二进制 sha256
├── scripts/
│   ├── build_apex_trt1141.sh     # 引擎构建脚本（base + draft）
│   └── run_inference.sh          # 推理/测速脚本（环境变量 + llm_inference）
├── docs/
│   └── APEX-QWEN38-35B-BENCH-FINAL.md   # 测速定稿 + cu13 阻塞证据链（已脱敏）
├── test/
│   ├── test_input.json           # 单请求冒烟输入
│   ├── bench_input.json          # 多请求输入
│   └── decode_bench5.json        # 5 轮 decode 测速输入
├── binaries/                     # 开源 Edge-LLM 交叉编译产物（aarch64）
│   ├── libNvInfer_edgellm_plugin.so.1.0   # Edge-LLM TRT 插件 v7（TRT 11.4.1 编译）
│   ├── llm_build                 # 引擎构建工具
│   ├── llm_bench                 # 基准工具（注意：与 GDN 引擎 tensor 名不匹配，见下）
│   └── llm_inference             # 推理工具（测速用时间戳法）
├── nvidia-proprietary/           # NVIDIA 专有资产（本地归档，禁止发布 GitHub）
│   ├── trt1141/                  # TensorRT 11.4.1.31 核心库（sm110）
│   └── cu13-compat/              # CUDA 13.2 兼容层（compat_orin + cu132 runtime 库）
└── private/                      # 内部文档（本地归档，禁止发布）
    └── RESULT-20261202-trt1141-plugin-v7.md   # 插件 v7 内部评估（含内部机器细节）
```

## 版本清单

| 组件 | 版本 | 来源 |
|------|------|------|
| TensorRT | 11.4.1.31（SBSA aarch64，CUDA 13.2） | NVIDIA SBSA 包（`nvidia-proprietary/trt1141/`） |
| CUDA 兼容层 | cuda-compat-orin 13.2.44290101 | NVIDIA SBSA apt（`nvidia-proprietary/cu13-compat/`） |
| Edge-LLM 插件 | v7（TRT 11.4.1 交叉编译） | NVIDIA TensorRT-Edge-LLM 开源源码（https://github.com/NVIDIA/TensorRT-Edge-LLM.git） |
| llm_build/llm_bench/llm_inference | Edge-LLM examples/llm（TRT 11.4.1 交叉编译） | 同上 |
| 模型 | APEX Qwen3.8-35B Abliterated NVFP4 | 权重另存（内部模型库，NVFP4 量化版不公开，见「禁发布项获取指引」） |

## 板上部署布局（Thor，参考）

```
<deploy>/cu13/
├── trt1141/lib/          # nvidia-proprietary/trt1141/*（含 .so.11 符号链接）
├── trt1141/bin/          # binaries/*
├── engines_trt1141/      # 构建产物：spec_base.engine + spec_draft.engine + external 权重
├── hf/                   # HF 量化权重（checkpointDir）
└── onnx/                 # ONNX 输入（构建后 llm/ 可删，mtp_draft/ 保留备重建）
```

## 运行环境（板上）

```bash
export LD_LIBRARY_PATH=<deploy>/cu13/trt1141/lib:<compat_orin>:<cu132/lib>
export LD_PRELOAD=<cu132/lib>/libcudart.so.13:<cu132/lib>/libcublas.so.13:<cu132/lib>/libcublasLt.so.13
export EDGELLM_PLUGIN_PATH=<deploy>/cu13/trt1141/bin/libNvInfer_edgellm_plugin.so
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

**坑位**：
- `llm_build` 后台重定向到文件会静默失败（日志 0 字节、无产物）——**必须前台 ssh 跑**
- 磁盘满会截断 external 权重拷贝（构建"成功"但推理报 corrupted）——构建前确认余量 ≥ 40G
- 缺 `libnvonnxparser.so.11` 时 llm_build 直接 127——TRT 库要带全 6 个 .so

## 推理 / 测速

```bash
llm_inference --engineDir=<engines> --checkpointDir=<hf> \
  --inputFile=test/decode_bench5.json --outputFile=out.json \
  --specDecode --specDraftTopK=1 --specDraftStep=3 --specVerifySize=4 \
  --warmup=1 [--batchSize=2]
```

- 参数必须 `--key=value` 格式（空格分隔会报错）
- input JSON 需 `{"requests":[{"messages":[...],"max_tokens":N}]}`（chat 格式）
- `--specDraftStep` 上限受引擎 `maxDraftTreeSize` 约束（4 → step≤3）
- **llm_bench 与 GDN 引擎 tensor 名不匹配**（decode/prefill 均失败），
  测速用 llm_inference 的 Progress 时间戳法（≥5 轮取均值）

## 测速结果（Thor，2026-12-03）

| 口径 | decode 吞吐 |
|------|------------|
| bs1（5 轮均值） | 42.9 t/s |
| bs2 满批 | 61.7 t/s |
| 对照：CUDA 12.8 栈 v2（TRT 10.16） | 68.0 t/s |
| 35B 目标 | 100 t/s（缺口 38%） |

spec_acceptance 1.30–1.43。完整数据与证据链见 `docs/APEX-QWEN38-35B-BENCH-FINAL.md`。

## 发布说明（GitHub）

**可发布**：`scripts/`、`docs/`、`test/`、`binaries/`（开源源码编译产物）、本 README。
**禁止发布**：`nvidia-proprietary/`（NVIDIA 专有许可）、模型权重、引擎文件。
GitHub 版本中，禁发布项以 sha256 清单 + 下表获取指引替代。

### 禁发布项获取指引

| 资产 | 获取途径 | 版本/说明 |
|------|---------|----------|
| TensorRT 11.4.1 核心库（`nvidia-proprietary/trt1141/`，6 个 .so） | 官方下载页（需注册 NVIDIA 开发者账号）：https://developer.nvidia.com/tensorrt-download | TensorRT **11.4.1.31**，SBSA aarch64，CUDA 13.2 版。注意：PyPI 无 aarch64 wheel（11.5.0.63 仅 0MB 占位）；SBSA apt 仓库最高只到 10.3，11.x 只能从下载页拿。取包后按 `checksums.md` 校验 6 个 .so 的 sha256 |
| CUDA 13.2 兼容层（`nvidia-proprietary/cu13-compat/`） | deb 直链（已验证可下载）：https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/sbsa/cuda-compat-orin-13-2_13.2.44290101-1_arm64.deb ；apt 仓库：https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/sbsa/ | cuda-compat-orin **13.2.44290101**（compat_orin 部分）+ CUDA 13.2 SBSA runtime 库（libcudart.so.13/libcublas.so.13/libcublasLt.so.13 等，cu132/lib 部分）。板上 LD_PRELOAD 依赖后三者 |
| 模型权重（APEX Qwen3.8-35B Abliterated） | HuggingFace：https://huggingface.co/IsValorum/Qwen3.8-35B-A3B-Distill-APEX-I-MiniPlus-V2.1-Abliterated | 本包实际使用 **NVFP4 量化版**（由上述 HF 原始权重量化，量化产物内部归档，不公开）；量化配方见 `docs/APEX-QWEN38-35B-BENCH-FINAL.md` |
| 引擎文件（spec_base.engine / spec_draft.engine / external 权重） | **可重建，无需分发**：`scripts/build_apex_trt1141.sh` | 前置：ONNX 导出（Edge-LLM 0.11 exporter，源码 https://github.com/NVIDIA/TensorRT-Edge-LLM.git 对应 0.11 版本）+ TRT 11.4.1 库 + 本包 `binaries/`。构建约 10 分钟（base 6min + draft 4min），板上需 ≥40G 余量 |
