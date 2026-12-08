# Qwen4-35B-A3B 256K 多模态 — 操作经验与坑位总表（Edge-LLM v0.12.0 / Thor）

> 一页速查：把分散在各 DEPLOY-RECORD 里的运维经验、坑位、回滚方法集中在此。
> 适用：本变体（`qwen4-35b-256k-mm-ifb/`）在 Thor（`sm_110a`，64 GiB 统一内存，
> DriveOS CU13 + TRT 11.5.0.63 + Edge-LLM v0.12.0）上的部署与日常运维。
> 详细验收数据见各 `DEPLOY-RECORD-*.md`；本文只讲"怎么操作、会踩什么坑"。

---

## 1. 服务启停（最容易出事的地方）

**铁律：切勿双开，切勿用 `pkill -f` 匹配命令行自身（会误杀 SSH/会话）。**

```bash
# ① 先用精准 PID 停服（grep 加方括号防匹配到 grep 自身）
ps aux | grep '[q]wen4_http_server'
kill -9 <PID> && sleep 4
# ② 确认大页已释放再启动（HugePages_Free 应回到池满值）
grep HugePages_Free /proc/meminfo
# ③ 启动（setsid + nohup，日志落盘）
cd <board-data>/qwen4-edgellm
setsid nohup bash ./start-cpp-server.sh > logs/serve-chunked.log 2>&1 < /dev/null &
```

- 启动脚本对应关系：`start-cpp-server.sh` = IFB `bs=4`（`qwen4_http_server_mm_v5_ifb_step1`，
  引擎 `engines-256k-mm-bs4-kv4096`）；`start-cpp-server-thor03.sh` = `v4` `bs=1`
  （`qwen4_http_server_mm_v4`，引擎 `engines-256k-mm-bs1`）。**两者引擎目录不同，别混用。**
- 8080 服务**不设开机自启**（避免抢占大页初始化内存）。

## 2. 超时与长输入（客户端/网关必调）

- **`240K–251K` 冷预填充耗时 `305s–330s`**：上层客户端 / 网关 / 桥接的超时**须 ≥400s**。
  短超时（如默认 60s/120s）会在 prefill 未完成时就断开，表现为"卡死后 502/超时"。
- `131K` 捞针约 `107.6s`、`250K` 捞针约 `304.7s`（实测，见 DEPLOY-RECORD）。
- 判断是"真死锁"还是"只是慢"：先看 `HugePages_Free` 是否被 KV 占满、再看日志有无
  `cudaMalloc` OOM；**不要一卡就 reboot**（见 §4）。

## 3. 大页（HugePages）配置

- 池档位按 KV 几何定：`bs=2` 配置用 `vm.nr_hugepages = 26624`（52 GiB）；
  `bs=1` 用 `21504`（42 GiB）即可。`42 GiB` 以下会触发 `cudaMalloc` OOM。
- 改池后**必须重启服务进程**才能让新 KV 几何生效；改前备份原
  `/etc/sysctl.d/99-*.conf` 到 `<board-data>/qwen4-edgellm/backups/`。
- 测后资源基线：`54Gi/58Gi`（`avail 4.5Gi`，`Swap 0B`）属正常；`HugePages_Free`
  随并发 KV 驻留而下降，停服后应回升。

## 4. 重启 / 断电禁忌（DriveOS 特性）

- **禁止直接 `sudo reboot`**：DriveOS 固件已知 `reboot` 可能掉入软件下电态（起不来）。
  需要重启整机时走正常 poweroff 流程并确认跑完，**poweroff 没跑完就断电 = overlay 被吞**。
- 重载板后**多等 60–90s 再断电**，给 MCU 侧关机流程留时间。
- 服务层"卡死"优先用 §1 的精准 PID 停服重启，**不要动整机**。

## 5. 合批 / 并发坑

- `v4`（`bs=1`）：`kMaxBatch=1` 是**故意**规避 Edge-LLM v0.12.0 的合批死锁，别改大。
- `v5_ifb`（In-Flight Batching）：`maxPendingRequests=64`、`ifb_mode=prefillFirst`、
  8 个 HTTP worker 线程；`bs=2` 并发实测聚合 `76.8 t/s` 无死锁。**bs=4 需对应
  `engines-256k-mm-bs4-kv4096` 引擎 + 大页 26624。**
- 带图请求会跳过 Prefix Cache（`allow_pc = img_embeds.empty()`），同图多轮追问每轮
  重算图像 prefill——这是已知取舍，不是 bug。

## 6. 回滚指南

| 目标版本 | 操作 |
|---|---|
| 回滚到 `v3`（仅 16K 单轮） | 停当前进程 → 恢复 `start-cpp-server.sh.bak-pre-v3` → 启动 `qwen4_http_server_mm` |
| 回滚到 `v4` 之前 | 停服 → 用 `start-cpp-server.sh.bak-pre-v4` / `start-256k-chunked.sh.bak-pre-v4` 覆盖回 → 重启 |
| 回滚 `llmRankRuntime` | `backups/libedgellmCore.a.pre-v4` + `backups/llmRankRuntime.cpp.pre-v4` 是 diff 基线，重编时还原 |

## 7. 交叉编译纪律

- **禁止在板上编译应用源码**（板慢且易 OOM）；一律在构建宿主交叉编译
  （`aarch64-linux-gnu-g++` + `libedgellmCore.a` + `libcutedsl_aarch64.a`），
  产物 scp 到板。脚本见 `src/build.sh` / `src/build_thor03_v4.sh` / `src/build_v5_step1.sh`。
- 引擎构建（TRT plan）与 HTTP server 编译是两条线：引擎用
  `scripts/build-256k-mm-bs.sh`（需大页池就位），server 用上述 build 脚本。

## 8. 快速回归测试

```bash
# 从构建宿主发起，探针依赖 /opt/vllm-env/bin/python3 的 tokenizers
python3 scripts/probe_chunked.py http://<board>:8080 health mm speed mmlong:32000
```

- `health` 应返回 `reasoning_separation: true`、`streaming: true`、`multimodal: true`。
- `reasoning_effort` 传 `medium` 不再 500（服务端规范化 `medium→high`，
  `none/disabled/off→off`）；传非法值也不会打崩 Qwen4 Jinja 模板。

## 9. 权重与引擎获取（不随仓发布）

- 权重：RadixArk `Qwen4-35B-A3B-NVFP4`（HF 开源，Apache-2.0）+ `DFlash2` 草稿器。
- 引擎（`spec_base.engine` / `spec_draft.engine` / `visual/visual.engine`）：
  用 `scripts/build-256k-mm-bs.sh` 自建（需 TRT 11.5.0.63 + cu13 + 大页池）。
- 详见变体 `README.md`「Required external artifacts」表。
