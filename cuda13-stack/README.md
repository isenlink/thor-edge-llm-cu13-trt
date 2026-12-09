# CUDA 13.x 交叉编译 / 运行栈（aarch64 目标）

面向 **x86_64 主机 → NVIDIA Thor 级 aarch64 SoC（sm_110）** 的可复现运行栈：
宿主机交叉编译，板端零环境变量运行。

本仓库解决一个很具体的问题：**工具链自带的 cuBLAS 头文件版本落后于运行库**，
导致用到新版 cuBLAS(Lt) API（例如 grouped GEMM）的代码编不过；
以及**板端驱动低于运行库要求**时如何用官方 compat 垫片跨过。

```
cuda13-stack/
├── versions/                         # 每个版本一个目录，互不影响
│   ├── 13.5.37-13.10.0.20/           # 已验证组合（CUDA 运行库 13.5.37 + cuBLAS 13.10.0.20 + 驱动垫片 620.52）
│   │   ├── STACK.json                # 机器可读：组件版本 / 来源 URL / sha256 / 解包目标
│   │   ├── NOTES.md                  # 版本口径与坑位
│   │   ├── runtime/aarch64/          # 目标端运行库（cudart / cublas / cublasLt）
│   │   ├── compat/aarch64/           # 驱动垫片（官方 cuda-compat-orin）
│   │   ├── include/                  # 与运行库同版的 cuBLAS 头（含 grouped GEMM）
│   │   └── toolchain/                # 交叉编译工具链说明（nvcc 来源与校验）
│   └── 13.2-runtime-legacy/          # 旧基线（仅作 A/B 对照，勿用于新项目）
├── scripts/
│   ├── fetch_stack.py                # 按 STACK.json 从官方源拉取 .deb / wheel 并校验 sha256
│   ├── extract_deb.sh                # .deb → 分层目录（runtime / include / compat）
│   ├── verify_stack.sh               # 校验 sha256、ELF 架构、库版本、符号
│   └── gen_manifest.sh               # 生成 MANIFEST.sha256
└── docs/                             # 一页一个主题
    ├── 01-overview.md
    ├── 02-version-matrix.md
    ├── 03-crossbuild-aarch64.md
    ├── 04-driver-shim.md
    ├── 05-bundle-rpath.md
    └── 06-publish.md
```

## 快速开始

```bash
# 1) 取库（按 STACK.json 从 NVIDIA 官方 apt 仓库下载对应 .deb，校验 sha256 后解包）
./scripts/fetch_stack.py --stack versions/13.5.37-13.10.0.20 --check      # 只核对 URL 与 sha256
./scripts/fetch_stack.py --stack versions/13.5.37-13.10.0.20              # 实际下载并解包

# 2) 自检（sha256 / 架构 / 版本 / 关键符号）
./scripts/verify_stack.sh versions/13.5.37-13.10.0.20

# 3) 交叉编译（示例：把目标程序的 RPATH 指向 bundle 内的相对路径）
nvcc -arch=sm_110 --cudart=shared \
     -I versions/13.5.37-13.10.0.20/include \
     -L versions/13.5.37-13.10.0.20/runtime/aarch64 \
     -lcublas -lcublasLt \
     -Xlinker --allow-shlib-undefined \
     -Xlinker -rpath='$ORIGIN/../cuda13/cublas/lib:$ORIGIN/../cuda13/compat:$ORIGIN/../cuda13/rt/lib' \
     app.cu -o app
```

## 三条硬规则

1. **头与库必须同版**。CUDA 13.5.37 的 `nvcc` 自带 `include/` 里 cuBLAS 头其实是 13.1.x，
   缺 grouped GEMM 等新 API；必须用与运行库同版的头覆盖（见 `docs/03`）。
2. **`--cudart=shared` 必带**。静态 cudart 与共享 cuBLAS 混用会在链接期爆炸。
3. **驱动垫片只在需要时启用**。板端驱动低于运行库要求时，把官方 compat 目录放进 bundle 的
   `cuda13/compat/`，用 `DT_RPATH` 生效，不设任何 `LD_LIBRARY_PATH`（见 `docs/04`、`docs/05`）。

## 版本与来源

所有库均来自 **NVIDIA 官方** apt 仓库 `ubuntu2404/sbsa`（`cuda-cudart-13-5`、`libcublas-13-5`、
`cuda-compat-orin-13-5`）与 PyPI 的 `nvidia-cuda-nvcc` 等 wheel，**本仓库不再分发二进制**，
只保留版本清单、校验和与获取脚本。详见 `docs/02-version-matrix.md`。

## 发布说明

本仓库的大件（`.so` / `.deb` / wheel）已在 `.gitignore` 中排除；GitHub 上只发布
文档 + 脚本 + 清单 + 头文件。需要二进制的使用者运行 `scripts/fetch_stack.py` 自取并校验。
