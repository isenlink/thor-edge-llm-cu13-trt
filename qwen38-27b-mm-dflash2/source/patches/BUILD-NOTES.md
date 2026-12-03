# Build provenance

- Source: NVIDIA/TensorRT-Edge-LLM at commit
  `95515c2f87fba8982db5a519f9022277667b3cc9` (Edge-LLM 0.11.0 release merge).
- Patch: `edge-llm-0.11.0-trt1141.patch`.
- Patch purpose:
  1. prevent zero-row generation profile dimensions in vanilla and spec paths;
  2. gate the CUDA 12.09 MOE reduce type branch so CUDA 13.1 selects the
     CUDA 13 branch correctly.
- Build backend used for the included effective plugin: CUDA 13, SM110(a),
  AArch64, TensorRT 11.4.1.31.
- The effective plugin has SHA256
  `9fc5730c149ce75657d60458327966d5ae00fd93b2620e6e33e94deecee46b7d`.
- Raw host build output was also present but had `libcudart.so.12` and
  `libnvrtc.so.12` dependencies; it is not the runtime artifact included here.
- Board CLI binaries were copied from the tested `<board>` tree.
