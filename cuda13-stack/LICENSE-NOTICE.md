# 许可说明（LICENSE NOTICE）

## 本目录内容

| 内容 | 性质 | 许可 |
|---|---|---|
| `docs/`、`README.md`、`scripts/`、`MANIFEST.sha256` | 本项目产出 | MIT（见仓库根 LICENSE） |
| `versions/*/STACK.json`、`NOTES.md` | 版本事实与校验清单 | 同上 |
| `versions/*/include/*.h` | NVIDIA cuBLAS/cublasLt 公开头文件（13.10.0.20） | 随 NVIDIA CUDA Toolkit 分发，按 [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html) 使用 |

## 不入库的二进制（按设计排除，非遗漏）

运行库（`libcudart` / `libcublas` / `libcublasLt`）、驱动垫片（`cuda-compat-orin`）、
`nvcc` 工具链均为 NVIDIA 专有二进制：

- 体积超 GitHub 单文件 100 MB 上限（单个 `libcublasLt.so` 624 MB）；
- 再分发需自行确认 NVIDIA 许可。

获取方式：运行 `scripts/fetch_stack.py --stack versions/13.5.37-13.10.0.20`，
从 NVIDIA 官方 apt 仓库（`developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa`）
按 `STACK.json` 中的 sha256 下载并校验。详见 `docs/06-publish.md`。

## 上游

- CUDA 13.x apt 仓库：https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa
- `nvcc` 宿主机工具链：PyPI `nvidia-cuda-nvcc==13.5.37`
- 目标架构口径：CUDA 13 栈下 Thor 级 SoC = `sm_110`（CUDA 12.8 栈才报 `sm_101`）
