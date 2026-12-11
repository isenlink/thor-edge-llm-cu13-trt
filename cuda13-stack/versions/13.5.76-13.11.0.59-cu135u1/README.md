# CUDA 13.5 Update 1（`cu135u1`）底座：13.5.76 / 13.11.0.59 组合（2026-12-10）

> 本文是 `versions/13.5.37-13.10.0.20/`（12-09 GA 基线）的**后继版本**：
> CUDA 13.5 Update 1 把 cudart 从 13.5.37 推到 **13.5.76**、cuBLAS(Lt) 从 13.10.0.20
> 推到 **13.11.0.59**、nvcc 从 13.5.37 推到 **13.5.79**。驱动垫片仍为 **620.52**。
> 已在 Thor 主机（sm_110a）完成交叉编译全套校验 + `pico-qwen4 v0.6.0` 生产上线
> 端到端验收（2026-12-10）。

## 1. 版本演进

| 组件 | 12-09 GA 基线 | **cu135u1（本文）** | 变化原因 |
|---|---|---|---|
| nvcc（宿主机交叉编译器） | 13.5.37 | **13.5.79** | 含 `sm_110` PTX `%perctamemoryoffset` 编译器修复 [6874270] |
| CUDA Runtime（cudart） | 13.5.37 | **13.5.76** | Update 1 同代 |
| cuBLAS / cuBLASLt | 13.10.0.20 | **13.11.0.59** | 含 grouped GEMM API，运行库+头文件同版 |
| CCCL 头文件 | — | **13.3.5.0.6** | 配套 |
| cuobjdump | — | **13.5.76** | 配套 |
| 驱动垫片 compat_orin | 620.52 | **620.52**（不变） | `cuda-compat-orin-13-5_13.5.47659993-1_arm64.deb`（21 项） |

来源：PyPI（`nvidia-cuda-nvcc / crt / nvvm / cccl / cuobjdump / runtime / cublas`）
+ NVIDIA 官方 `cuda-compat-orin-13-5` deb。**NVIDIA 二进制不入 git**（体积 + NVIDIA 再分发许可，
全部组件 wheel 元数据实测为 `LicenseRef-NVIDIA-Proprietary`），按本目录 `STACK.json` 的
官方源坐标 + 全量 sha256 自取校验（`scripts/fetch_stack.py --stack versions/13.5.76-13.11.0.59-cu135u1`）。
仓内只入库**我们自己的产物**：`STACK.json`（机器可读坐标）、`include/` 三个 13.11.0.59 cuBLAS 头、
本文档与校验清单 `MANIFEST.sha256`。

关键运行库 SHA256（解包后自动校验）：

| 文件 | SHA256 |
|---|---|
| `runtime/aarch64/libcudart.so.13.5.76` | `72b600e5037827ef770b120198a8902dc69d8ca9d9d5207c888b616fb5bf5aa7` |
| `runtime/aarch64/libcublas.so.13.11.0.59` | `0f9461e76b5c531612c59ce814cb3e1a5693dc5497d64b2e7910c530ab5b2b1e` |
| `runtime/aarch64/libcublasLt.so.13.11.0.59` | `9ccff93b79556ef6a6f54dd4a29119baa14a8c20c7b88d607d1375e0f6a64e60` |

组件获取坐标（与交付包内 `STACK.json` 一致，二进制不入 git 时的自取校验依据）：

| 组件 | 来源 | SHA256 |
|---|---|---|
| nvcc / crt / nvvm 13.5.79 | PyPI `nvidia_cuda_nvcc / crt / nvvm`（x86_64 wheel） | `076e24ca…` / `3f0bb340…` / `6344a46b…` |
| CCCL 13.3.5.0.6 | PyPI `nvidia_cuda_cccl`（x86_64 wheel） | `d5230098…` |
| cuobjdump 13.5.76 | PyPI `nvidia_cuda_cuobjdump`（x86_64 wheel） | `192bc5e0…` |
| cudart 13.5.76（aarch64） | PyPI `nvidia_cuda_runtime`（aarch64 wheel） | `d991289d…` |
| cuBLAS(Lt) 13.11.0.59（aarch64） | PyPI `nvidia_cublas`（aarch64 wheel） | `76ab1983…` |
| 驱动垫片 620.52 | `cuda-compat-orin-13-5_13.5.47659993-1_arm64.deb` | deb 整体 `0f2bdb91…` |

（完整 64 位哈希见本目录 `STACK.json`；上表为前 8 位缩写，自取校验请用全量值。）

## 2. 两条关键修正（推翻 12-09 基线的两个先验假设）

1. **板端原生驱动不满足 13.5，运行期必须带 compat 620.52**。
   12-09 基线曾假设"Thor 主机原生驱动已满足 13.5、运行期 `compat/` 留空"——
   实机验证 Thor 主机原生 `/usr/lib/libcuda.so.1` 会报
   `CUDA driver version is insufficient`。**运行期 `cuda13/compat/` 必配 620.52**，
   与 `docs/04-driver-shim.md` 的判断流程一致（板端驱动 < 620.52 即需垫片）。
2. **`pico-qwen4 v0.6.0` 默认开启的 18 MiB Persisting L2 Cache 与 620.52 compat 冲突**，
   默认参数启动 Prefill 腰斩（~3,450–3,840 tok/s）。必须设 **`PICO_HC4_L2_PIN=0`**
   （详见 `docs/07-pico-v060-cu135u1-deployment.md` 第 4 节根因分析）。

## 3. 工具链六条硬规（与 12-09 基线相同，新增第 0 条版本纪律）

0. **头库同版覆盖**：编译阶段显式 `-I <base>/include`，把 `cublas_api.h` / `cublasLt.h` /
   `cublas_v2.h` 锁定到 **13.11.0.59**（nvcc 13.5.79 自带头仍是 13.1.x，缺 grouped GEMM 声明）。
1. **nvcc 完整四件套**：nvcc 13.5.79 + `crt/host_config.h` + `nvvm/bin/cicc` + `include/cccl/`
   + cuobjdump 13.5.76 + aarch64 cudart 头与 `libcudadevrt.a` 全部对齐（底座包已集成）。
2. **必传 `-ccbin aarch64-linux-gnu-g++`**：否则 nvcc 默认宿主机 g++，静默产出 x86-64 ELF。
3. **必须 `--cudart=shared` + `-Xlinker --allow-shlib-undefined`**：静态 cudart 与共享
   cuBLAS 冲突；链接 compat 垫片时其依赖板端 `NvRmGpu*`/`NvRmSync*`，宿主机链接必须放行
   未定义符号（写成 `-Wl,...` 形式会失效）。
4. **标准 DT_RPATH**：生产产物统一 `'$ORIGIN/../cuda13/cublas/lib:$ORIGIN/../cuda13/compat:$ORIGIN/../cuda13/rt/lib'`，
   板端免 `LD_LIBRARY_PATH` 启动（`env -i` 零环境变量验证通过）。
5. **板端运行期 `cuda13/compat/` 必配 620.52**（见上第 2 节修正 1）。

## 4. 板端运行时目录布局（自包含 bundle）

```text
<app_bundle>/
├── build/pico-qwen4          # 或任意 CUDA 13.5 应用二进制
└── cuda13/
    ├── cublas/lib/           # libcublas.so.13.11.0.59 + libcublasLt.so.13.11.0.59（含 .so/.so.13 软链）
    ├── compat/               # 必放 compat_orin 620.52（libcuda.so.1*）
    └── rt/lib/               # libcudart.so.13.5.76（含 .so/.so.13 软链）
```

⚠️ SMB/CIFS 共享不保留 Linux 软链接与可执行权限——`runtime/aarch64/*.so` 软链及
`nvcc` 可执行权以 tar.gz 在 Linux 下解包为准，不要直接从 CIFS 目录拷贝使用。

## 5. 交叉编译快速上手

```bash
# 1) 按 STACK.json 坐标自取底座（NVIDIA 官方源，sha256 校验）
./scripts/fetch_stack.py --stack versions/13.5.76-13.11.0.59-cu135u1

# 2) 导入交叉编译环境变量（fetch 后生成，或参考 docs/03-crossbuild-aarch64.md）
source scripts/env-cu135u1-cross.sh

# 3) 交叉编译（自动嵌入生产 $ORIGIN RPATH）
"$NVCC" -O3 -arch=sm_110a -ccbin "$CCBIN" --cudart=shared \
  -I"$CU13_INC" -L"$CU13_LIB" -L"$CU13_COMPAT" \
  -lcublas -lcublasLt -Xlinker --allow-shlib-undefined \
  -Xlinker -rpath="$CU13_RPATH" \
  your_app.cu -o your_app
```

## 6. 板端系统级经验（2026-12-10 实机实证）

- **静态大页决定 ~15%–23% 解码性能**：`vm.nr_hugepages = 25600`（50 GiB）写入
  `/etc/sysctl.d/99-zz-hugepages.conf` 后干净重启分配；大页为 0 时 `cudaMalloc`
  不走大页池，`pico-qwen4` 全链路掉速约 16%。启动脚本应带碎片兜底
  （如 `< 19000` 页则回退 0，避免 4×262K OOM）。
- **OverlayFS 根目录保护的板子**：systemd unit 放 `/etc/systemd/system/` 重启即丢，
  必须并入板的 restore 恢复链（本文案例：恢复脚本第 ⑧ 段 `Q4_ROOT` 指向部署目录，
  断电重启后自动重装 unit 并拉起服务）。
- **严禁停用 Hypervisor/关机/NvLog 原厂守护链**：`nv_virtual_shutdown`、
  `nv_fsicom_daemon`、`bootmgr`、`nv_nvlog_mgr_daemon` 等必须保持启用与运行，
  否则 `sudo reboot` 必卡死。