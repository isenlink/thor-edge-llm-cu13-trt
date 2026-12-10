# CUDA 13.x 交叉编译 / 运行栈（aarch64 目标）

面向 **x86_64 主机 → NVIDIA Thor 级 aarch64 SoC（sm_110）** 的可复现运行栈：
宿主机交叉编译，板端零环境变量运行。

本仓库解决一个很具体的问题：**工具链自带的 cuBLAS 头文件版本落后于运行库**，
导致用到新版 cuBLAS(Lt) API（例如 grouped GEMM）的代码编不过；
以及**板端驱动低于运行库要求**时如何用官方 compat 垫片跨过。

## Changelog：2026-12-10 升级到 13.5.76-13.11.0.59（CU13.5 Update 1，现役）

`versions/13.5.76-13.11.0.59-cu135u1/`：**CUDA 13.5 Update 1 底座**——nvcc 13.5.79
（含 sm_110 PTX 修复 [6874270]）、cudart 13.5.76、cuBLAS(Lt) 13.11.0.59、
CCCL 13.3.5.0.6，驱动垫片仍 620.52。已在 Thor 主机完成交叉编译全套校验 +
`pico-qwen4 v0.6.0` 生产上线端到端验收。两条关键修正见该目录 README：
① 板端原生驱动不满足 13.5，运行期 compat 620.52 必配（推翻"可留空"先验）；
② `pico-qwen4 v0.6.0` 默认 18 MiB Persisting L2 Cache 与 620.52 compat 冲突，
生产必设 `PICO_HC4_L2_PIN=0`（否则 Prefill 腰斩）。

## Changelog：2026-12-09 升级到 13.5.37-13.10.0.20（vs 13.2 基线改了哪些地方）

| # | 改动 | 说明 | 落点 |
|---|---|---|---|
| 1 | **新增同版 cuBLAS 头文件**（仓库唯一入库的"库侧"产物） | `nvcc 13.5.37` 自带的 `cublas_api.h` 版本宏是 13.1.1.3，缺 grouped GEMM API 声明 → 编译报"未声明"；改用与运行库同版（13.10.0.20）的 3 个头覆盖 `-I` | `versions/13.5.37-13.10.0.20/include/`（`cublas_api.h` / `cublasLt.h` / `cublas_v2.h`）；坑位详见该目录 `NOTES.md` 坑 1 |
| 2 | **钉版组合升级**：cudart 13.2.x → 13.5.37，cuBLAS(Lt) 混装（13.11.0.7/13.4.48）→ 同版 13.10.0.20 | 13.2 基线内部版本不齐（cublas 与 cublasLt 不同代），仅作 A/B 历史对照；新组合经四板实测验收（63/63 kernel + 11/11 逐 token bit-exact） | `versions/13.5.37-13.10.0.20/`（`STACK.json` + `NOTES.md`）；旧基线封存进 `versions/13.2-runtime-legacy/` |
| 3 | **新增官方驱动垫片 cuda-compat-orin 620.52** | 板端驱动低于运行库要求时的官方跨级方案，不刷板端驱动；垫片不入库，按 `STACK.json` sha256 自取 | `versions/13.5.37-13.10.0.20/compat/aarch64/`（脚本获取）；用法见 `docs/04-driver-shim.md` |
| 4 | **新增可复现获取/校验链** | 三个官方 .deb 坐标 + sha256 + 大小全部机器可读化；二进制不入 git（体积 + NVIDIA 再分发许可），一键自取 | `STACK.json` + `scripts/fetch_stack.py` / `verify_stack.sh` / `gen_manifest.sh`；口径见 `docs/02` / `docs/06` |

配套编译硬规则（本次实踩固化，见 `versions/13.5.37-13.10.0.20/NOTES.md` 坑 2/3）：
宿主机交叉编译必带 `-ccbin aarch64-linux-gnu-g++`（不带会编出 x86-64 假成功）、
`--cudart=shared`（静态 cudart 与共享 cuBLAS 链接期冲突）、
链接垫片必须 `-Xlinker --allow-shlib-undefined`（写成 `-Wl,...` 形式会失效）。

**没有改的**：CUDA 本体（全部来自 NVIDIA 官方 apt 源，未打任何补丁）；
sm 口径（CUDA 13 栈报 sm_110，12.8 栈才是 sm_101）；
性能上 13.5 栈 vs 13.2 栈 decode/prefill/并发差 1–4%（升级目的是 API 可用性 + 可复现，不是提速）。

```
cuda13-stack/
├── versions/                         # 每个版本一个目录，互不影响
│   ├── 13.5.76-13.11.0.59-cu135u1/   # ★ 现役（CUDA 13.5 Update 1，2026-12-10 上线验收）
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
