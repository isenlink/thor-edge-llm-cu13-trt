# 工具链（宿主机侧）

本目录不放二进制，只说明如何得到与 `STACK.json` 配套的交叉编译工具链。

## 1) nvcc（宿主机）

```bash
python3 -m venv ~/cuda-toolchain && . ~/cuda-toolchain/bin/activate
pip install nvidia-cuda-nvcc==13.5.37 nvidia-cuda-crt==13.5.37

NVCC=$(python -c "import nvidia.cuda_nvcc,os;print(os.path.join(os.path.dirname(nvidia.cuda_nvcc.__file__),'bin','nvcc'))")
$NVCC --version | tail -2
# 期望: Cuda compilation tools, release 13.5, V13.5.37
```

## 2) 交叉编译器与目标端运行库

```bash
sudo apt install g++-aarch64-linux-gnu libc6-dev-arm64-cross
```

## 3) 冒烟测试（确认 nvcc 真在为目标架构出码）

```bash
cat > /tmp/probe.cu <<'EOF'
__global__ void k(float* p) { if (threadIdx.x == 0) p[0] = 1.0f; }
int main() { float* p = nullptr; k<<<1,32>>>(p); return 0; }
EOF

$NVCC -arch=sm_110 -ccbin aarch64-linux-gnu-g++ -c /tmp/probe.cu -o /tmp/probe.o
LC_ALL=C readelf -h /tmp/probe.o | grep -E "Class|Machine"   # 期望 ELF64 / AArch64
```

**实测对照（重要）**：不传 `-ccbin` 时，`nvcc 13.5.37` 会用宿主机 `g++`，
产物是 `ELF 64-bit LSB relocatable, x86-64`——看起来编译成功，实际上完全跑不了。
必须显式 `-ccbin aarch64-linux-gnu-g++`（或在构建系统里覆盖 `-ccbin`）。

若 `Machine` 显示 `x86-64`，说明漏了 `-ccbin aarch64-linux-gnu-g++`。

## 4) 头文件版本

**nvcc 13.5.37 自带的 `include/cublas_api.h` 是 13.1.x**，与运行库 13.10.0.20 不同版。
编译用到 grouped GEMM 等新 API 的代码时，务必：

```bash
$NVCC -I versions/13.5.37-13.10.0.20/include ...   # 覆盖工具链自带头
grep -E "define +CUBLAS_VER_(MAJOR|MINOR)" versions/13.5.37-13.10.0.20/include/cublas_api.h
# 期望: 13 / 10
```

（`-I` 的优先级高于 nvcc 自身 include 目录，实测有效；用 `nvcc -E` 可验证实际取到的头。）
