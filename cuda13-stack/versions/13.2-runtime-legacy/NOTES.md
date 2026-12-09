# 13.2 runtime（历史基线，仅作 A/B 对照）

**状态**：legacy —— 不要用于新项目。

来源：早期目标板运行时归档包 `cu132-runtime.tar`（含 `include/` 与 `runtime/`），
本目录只保留当时 A/B 对照用的三个运行库：

| 文件 | 版本串 |
|---|---|
| `libcudart.so.13` | 13.2.x（无显式版本串） |
| `libcublas.so.13` | 13.11.0.7 |
| `libcublasLt.so.13` | 13.4.48 |

**注意**：这一份内部版本本身不齐（cublas 与 cublasLt 不同代），是历史归档包的原貌，
保留仅为复现当时「13.2 栈 vs 13.5 栈」的性能对照（decode/prefill/并发三项差 1–4%）。
新项目一律用 `13.5.37-13.10.0.20`。

它没有对应的官方 apt 包坐标，因此 `STACK.json` 里 `source` 为空、`fetch` 不适用；
需要原始 tar 请查内部归档。
