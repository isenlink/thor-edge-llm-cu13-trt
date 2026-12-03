# 许可说明（LICENSE NOTICE）

## NVIDIA 专有资产（禁止公开发布）

以下资产受 NVIDIA 软件许可协议约束，**仅限内部使用，禁止上传 GitHub 或任何公开仓库**：

| 目录 | 内容 | 版本 | 官方获取途径 |
|------|------|------|-------------|
| `nvidia-proprietary/trt1141/` | TensorRT 核心库（6 个 .so） | 11.4.1.31 SBSA aarch64（CUDA 13.2） | https://developer.nvidia.com/tensorrt-download（需注册 NVIDIA 开发者账号；PyPI 无 aarch64 wheel，SBSA apt 最高 10.3，11.x 只能从下载页拿）。取包后按 `checksums.md` 校验 sha256 |
| `nvidia-proprietary/cu13-compat/` | CUDA 13.2 兼容层（compat_orin + runtime 库） | cuda-compat-orin 13.2.44290101 | deb 直链：https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/sbsa/cuda-compat-orin-13-2_13.2.44290101-1_arm64.deb ；apt 仓库：https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/sbsa/ |

GitHub 发布版本中，上述目录替换为 `checksums.md` 中的 sha256 清单 + 上表下载指引。

## 开源资产（可发布）

| 目录 | 内容 | 来源 |
|------|------|------|
| `binaries/` | Edge-LLM TRT 插件 v7 + llm_build/llm_bench/llm_inference | NVIDIA TensorRT-Edge-LLM 开源源码交叉编译（aarch64，TRT 11.4.1 工具链）：https://github.com/NVIDIA/TensorRT-Edge-LLM.git |
| `scripts/`、`docs/`、`test/` | 构建/推理脚本、文档、测试输入 | 本项目产出 |

## 模型权重（不在本包内，禁止发布）

- 原始权重：https://huggingface.co/IsValorum/Qwen3.8-35B-A3B-Distill-APEX-I-MiniPlus-V2.1-Abliterated（模型方许可约束，按 HF 仓库条款使用）
- 本包实际使用其 **NVFP4 量化版**（内部量化产物，不公开；量化配方见 `docs/APEX-QWEN38-35B-BENCH-FINAL.md`）

## 引擎文件（不在本包内，禁止发布）

`spec_base.engine` / `spec_draft.engine` / `external_nvfp4_moe_weights.safetensors`——
由模型权重 + ONNX 导出构建而来，**可重建无需分发**：
`scripts/build_apex_trt1141.sh`（前置：Edge-LLM 0.11 exporter 导出的 ONNX + TRT 11.4.1 库 + 本包 `binaries/`，构建约 10 分钟，板上需 ≥40G 余量）。
