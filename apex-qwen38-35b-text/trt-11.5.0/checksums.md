# checksums.md — trt-11.5.0（sha256，2026-12-03）

## binaries/（开源 Edge-LLM 交叉编译产物，aarch64）
0f3cb41883f6781cb6ad0448453cd56103e41e2208707cc98ed9123ac63f688a  llm_build
ffa983772d14a98da45ad0ead20082fb8494603f9a941c208946dfec7ef2169a  llm_bench
6f1cd1158894ac6e6dd2b68568a46a30f3fdcc665bb3839c71b23c799654ed0f  llm_inference
0ec49f25afc6b5db62f78fceee0867642965a20a947884a8e0f9a86e4306b8ea  libNvInfer_edgellm_plugin.so.1.0

## nvidia-proprietary/（NVIDIA 专有资产，禁止发布，取包后按此校验）

### TRT 11.5.0.63 核心库（SBSA aarch64，CUDA 13.5）
6fa003c8438fcbf1c3cdc1acee7060ebac38e069eafe69541a7b9a8d3cfb9980  libnvinfer_builder_resource_sm110.so.11.5.0
66a834efab42e6d0ea05ffde12ed9a43b12cf5930ab22d530d3b6dc9fe92e9fc  libnvinfer_dispatch.so.11.5.0
096382b71edd0900aac4c8559e87a34cc44e40898dea1f4225c9128330f7f643  libnvinfer_lean.so.11.5.0
c096b0d73dee4fbc11efdf788a74b17144d245444496ae8270f2497371ad1d02  libnvinfer_plugin.so.11.5.0
6158d6322c39b435651737e2a6728e7fc9f9f1109ddd121b8880553f9780b9b9  libnvinfer.so.11.5.0
ef82e1d2d798f9a0ca4c46059383ef7a7d0e9ba73bb2057b03994b04a2a7ca36  libnvonnxparser.so.11.5.0

### CUDA 13.5 兼容层（compat_orin + SBSA runtime 库）

与仓库根 [`cuda13-stack/versions/13.5.37-13.10.0.20/`](../../../cuda13-stack/versions/13.5.37-13.10.0.20/)
入库栈逐件同源（三 .so 的 sha256 与其 MANIFEST.sha256 一致；官方 .deb 包坐标与
sha256 见该目录 STACK.json，可用 `cuda13-stack/scripts/fetch_stack.py` 自取校验）。

9050e4f487c91acf373b63b72128467115d2d6552ab935d36a3d154ac9443288  libcudart.so.13.5.37
67e2805e90d4d705db39ffa4d2996b29955c2346e86540813688c1a70a0f2fff  libcublas.so.13.10.0.20
bc15865aaf76da36068bc0dce529c00c4c6ed807934ec2974e8c6dc7b99b0055  libcublasLt.so.13.10.0.20
