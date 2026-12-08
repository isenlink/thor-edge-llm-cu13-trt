# APEX Qwen3.8-35B Abliterated — Thor 主机部署与测速定稿

定稿日期：2026-12-03（cu13 栈已解锁：TRT 11.4.1 跑通，TRT 11.5.0 为当前纪录 95.0 t/s）

## 〇、TRT 11.4.1 更新（2026-12-03 追加，cu13 栈解锁）

**TRT 11.4.1 已在 cu13 栈跑通 APEX 35B**（用 TRT 11.4.1 SBSA 资产 + v7 插件工具链）：

| 口径 | decode 吞吐 |
|------|------------|
| bs1（5 轮均值：43.3/44.2/44.4/40.4/42.0） | **42.9 t/s** |
| bs2 满批（60.6/62.7 两批） | **61.7 t/s** |

- spec_acceptance 1.30–1.43；MTP step=3 已是引擎上限（maxDraftTreeSize=4）
- 对比 CUDA 12.8 v2（68.0 t/s）：bs2 仅慢 9%
- **multi-stream bug 在 TRT 11.4.1 已修复**（TRT 10.16 的 cu13 阻塞根因消除）
- 板上资产：`<board>/deploy/cu13/engines_trt1141/`（base 1.7G + draft 289M + external 17G）+ `trt1141/`（TRT 11.4.1 库 + llm_build/llm_bench/llm_inference + v7 插件）
- llm_bench 与 APEX 引擎 tensor 名不匹配（GDN 中间态），测速用 llm_inference 时间戳法
- 构建注意：llm_build 后台重定向到文件会静默失败，须前台 ssh 跑；磁盘满会截断 external 权重拷贝（需重传）

## 〇-bis、TRT 11.5.0 更新（2026-12-03 追加，cu13 栈当前纪录）

**TRT 11.5.0.63（SBSA，CUDA 13.5）在 cu13 栈跑通 APEX 35B，decode 95.0 t/s（bs2 + MTP step=1，5 批均值）**：

| 口径 | decode 吞吐 |
|------|------------|
| bs2 + MTP step=1（5 批：95.4/94.6/96.0/95.1/94.2） | **95.0 t/s** |
| PDL=0 对照（5 批：94.0/93.3/92.9/93.7/92.2） | 93.2 t/s |
| 对照：TRT 11.4.1（cu13.2） | 87.7 t/s |
| 对照：CUDA 12.8 栈 v2（TRT 10.16） | 68.0 t/s |

- spec_acceptance 1.305（11.4.1 约 1.29）
- 引擎参数与 11.4.1 完全一致：bs2 / maxInputLen=8192 / maxKVCacheCapacity=262144 / maxVerifyTreeSize=4
- **PDL 保持默认开启**：A/B 验证贡献 +1.9%（95.0 vs 93.2），零重编成本
- **MTP step=1 是最优**：step=3 只有 42.9/61.7 t/s（bs1/bs2），多步接受率衰减快
- CUDA 13.5 库栈：compat_orin + libcudart 13.5.37 + libcublas 13.10.0.20（SBSA deb，LD_PRELOAD 三库）
- 板上资产：`<board>/deploy/cu13/engines_trt1150/`（base 1.7G + draft 289M + external 17G）+ `trt1150bin/`（llm_build/llm_bench/llm_inference + v7 插件，TRT 11.5.0 编译）+ `trt1150lib/`（TRT 11.5.0.63 六库 + sm110 builder resource）+ `compat135/` + `cu135lib/`
- 距 100 t/s 目标差 5%；剩余选项（bs4 需重建引擎、topK>1 DDTree 需 ONNX 重导出 39G）成本高收益不确定
- n256 kernel / m_tile 256 排除：源码侧 bug（selectMmaTilerN() 恒返回 128）/ AOT 包未发布

## 一、测速结果（CUDA 12.8 栈，v2 引擎）

| 场景 | prefill (t/s) | decode (t/s) |
|------|--------------|--------------|
| decode only | — | 68.0 |
| 2K 上下文 | 8154 | 69.1 |
| 17.8K 上下文 | 7356 | 54–63 |
| 71K 上下文 | 4533 | 37–43 |
| 128K 上下文 | 3132 | 29.9 |

对照：v1=59.3 t/s；官方 Qwen3.8-27B=152 t/s。
**35B 目标=100 t/s**（35 t/s 是 27B 目标，35B 目标是 100 t/s）。cu13 栈当前 95.0 t/s 未达标，缺口 5%。
（数据源：实测会话记录）

**配置口径（必须随数据引用）**：
- 模型：APEX Qwen3.8-35B Abliterated（GDN linear attention 混合 + 128 experts MoE）
- 量化：NVFP4（MoE + lm_head）+ FP8 attention
- MTP 投机解码：specDraftTopK 1 / specDraftStep 1（11.5.0 最优）/ specVerifySize 4
- 引擎参数：bs=2 / maxInputLen=8192 / maxKVCacheCapacity=262144 / maxVerifyTreeSize=4
- 栈：CUDA 13.5（compat_orin）+ Edge-LLM 0.11（llm_build + llm_inference）
- 硬件：Thor 主机，sm110
- 引擎名：`apex35b-v2-fp8attn-mtp-in8k-kv256k-bs2`

## 二、cu13 栈（CUDA 13.2）阻塞根因

**既定口径：所有 Thor 板模型必须跑 cu13 栈。** APEX 当前被阻塞，根因如下：

1. APEX 35B NVFP4 必须用 0.11 全链（0.10.1 插件无 NVFP4 GEMM，`strings | grep -c nvfp4` = 0 vs 0.11 插件 160）
2. 0.11 builder 产物 = TRT 10.16 引擎 → **TRT 10.16 自动启用 multi-stream**（无 BuilderFlag 可关；TRT 10.13/0.10.1 是单流）
3. **cu13 兼容层（compat_orin 20261022）在 TRT multi-stream 初始化段 segfault**——日志特征：`[MS] Number of total worker streams is 3` / `The main stream provided by execute/enqueue calls is the first worker stream` 之后崩
4. 已排除非崩因：cudaMalloc 分配失败带（16.88G/0.95G 实测 ret=0）、KV pool（1024 pages 仍崩）、spec/MTP 路径（vanilla 也崩）、cudaStreamCreate/EventCreate/Graph capture API（逐项实测 OK）、context memory（7.66G 不在 17–19.9G 带内）
5. 27B（0.10.1/TRT 10.13，单流 plan `aux_streams={ }`）在 cu13 能跑 → 佐证 multi-stream 是关键差异

**结论**：TRT 10.16 multi-stream × cu13 兼容层 bug，需 NVIDIA 侧修复（TRT 10.17+ 或兼容层更新）后重试。

## 三、0.11 全链构建配方（已跑通，TRT 修复后复用）

板上资产 `<board>/deploy/cu13/`：
- `hf/`：HF NVFP4 量化权重 22G（6 safetensors，sha256 已验）
- `engines_v4/`：spec_base.engine 1.77G + spec_draft.engine 289M + external_nvfp4_moe_weights.safetensors 18.1G + base/draft_config.json（注意：KV 当前为测试降值 1024/65536，正式用需 262144）
- `py011/`：0.11 python runtime（含 payload 插件 `.../jetson-thor-jp70-cu13-sm110/lib/libNvInfer_edgellm_plugin.so`）
- `build_v4_py.py`：0.11 builder 脚本（BuildArgs + build_engine 直调 + artifact 写盘）

关键事实：
- **0.11 builder 直接吃 HF checkpoint，不吃 ONNX**（builder.py 的 model_dir 指向 HF 目录）——ONNX 导出可跳过
- 板上自带 TRT 10.16.2.10 python bindings：`<board>/nvidia-native-ai-v2/runtime/stack/python/`
- 容器参数（builder/runtime 通用挂载+环境）见部署记录；runtime 额外挂 0.11 payload 插件到 LD_LIBRARY_PATH
- 板上**原生**（非容器）也能跑 0.11 runtime：LD_PRELOAD cu132 三库 + LD_LIBRARY_PATH compat_orin/cu132lib/qualified-trt/payload 插件 + PYTHONPATH stack_python+py011——multi-stream 崩点同容器，证明与 Docker 无关

## 四、v2 引擎重建路径（板上引擎已删）

- 板上脚本：`<board>/apex35b-edgellm-20261201/scripts/build_apex_v2.sh`（0.10.1 llm_build，CUDA 12.8 栈）
- 构建机产物：`<build-machine>/works/apex-onnx-v0101-v2/`（v2 ONNX）+ `<build-machine>/works/apex-hf-nvfp4-v2/`（HF 量化权重）
- 重建约 30–60 分钟（build + 传输）

## 五、构建机侧资产

| 路径 | 说明 |
|------|------|
| <build-machine>/works/apex-hf-nvfp4-v2/ | HF NVFP4 量化权重 22G（builder 输入，已传板） |
| <build-machine>/works/apex-onnx-v0101-v2/ | v2 ONNX（0.10.1 栈重建用） |
| <build-machine>/works/apex-onnx-v0110-v4/ | 0.11 exporter 产物（**builder 不需要**，占 39G 可删） |
| <build-machine>/works/thor-driveos/trt-edge-llm-v0110/repo.git/ | 0.11 源码（llmRankRuntime/hybridCacheManager 等） |
| <build-machine>/tmp/probe011/wheel011/ | 0.11 wheel 解包（builder core API） |
| <build-machine>/works/b27/ | 27B 对照引擎集 |

> 本文档全部数据已在 Thor 主机（sm_110）上实测验证。
