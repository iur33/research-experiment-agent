# 代码地图（CODE_MAP）

`research-experiment-agent` 的架构与模块索引，随每个开发阶段同步更新。

## 模块与文件索引

| 路径 | 状态 | 职责说明 |
| --- | --- | --- |
| `pyproject.toml` | `[已实现]` | 项目元数据、分组可选依赖（`ml` / `api` / `eval` / `sandbox` / `dev`）及 `pytest` 配置 |
| `.gitignore` | `[已实现]` | 忽略 `.env`、`.venv/`、`data/raw/`、`runs/` 及 SQLite 数据库文件 |
| `.env.example` | `[已实现]` | LLM 凭证与预算默认配置模板（不含真实密钥） |
| `exp_agent/config.py` | `[已实现]` | 基于 `PROJECT_ROOT` 统一解析路径、加载 `.env` 并提供脱敏配置摘要 `safe_summary()` |
| `scripts/check_env.py` | `[已实现]` | 环境自检 CLI：检查目录完整性、依赖包、CUDA、Docker 及可选 `--check-llm` 连通性 |
| `scripts/download_bidmc.py` | `[已实现]` | PhysioNet BIDMC CSV 并发下载器，对照官方 `SHA256SUMS.txt` 校验并支持断点跳过 |
| `worker/split_bidmc.py` | `[已实现]` | 解析全部 53 份 `Fix.txt` 中的 `MIMIC II matched wdb ID`，按 46 名独立受试者固化 `data/splits/split_v1.json` |
| `data/splits/split_v1.json` | `[已实现]` | 固定随机种子的受试者级 `train / val / test` 切分清单（下载数据后在本地生成） |
| `worker/dataset.py` | `[已实现]` | BIDMC 125 Hz `PLETH` 与 1 Hz `HR` 对齐滑窗、NaN/平线过滤、z-score 标准化及可选 0.5–8 Hz 带通滤波；隔离 `load_train_val_datasets()` 与 `load_test_dataset()` |
| `worker/model.py` | `[已实现]` | 轻量 4 层 PyTorch 1D-CNN 心率估计模型（`PPGHeartRateCNN`） |
| `worker/train_ppg_hr.py` | `[已实现]` | 独立训练 CLI（仅使用 `train / val`），支持 `--resume` 断点续训、原子落盘、NaN 发散检测与 5 类标准产物输出 |
| `worker/eval_test.py` | `[已实现]` | 锁死的独立测试集单次评估 CLI（严禁注册给 Agent 工具层） |
| `exp_agent/harness/schemas.py` | `[已实现]` | 6 个科研工具的 Pydantic v2 入参模型（范围约束、`extra="forbid"`、防路径穿越正则）、OpenAI JSON Schema 自动导出与统一 `ToolExecutionResult` |
| `exp_agent/harness/llm_client.py` | `[已实现]` | `BaseLLMClient` 协议与 `OpenAICompatibleLLMClient` 统一适配器（标准化 `tool_calls` 与 Token/缓存统计） |
| `exp_agent/harness/jsonl_log.py` | `[已实现]` | `EventSink` 协议、V1 `JsonlEventLogger` 以及 S3 原子导出函数 `export_events_to_jsonl`（JSONL 作为 SQLite 导出视图） |
| `exp_agent/harness/tools.py` | `[已实现]` | 4 层拦截 `ToolRegistry`（透传 `tool_call_id`）与 6 个科研工具：默认接入 S3 `ManagedExperimentRuntime`，保留 S2 `SyncSubprocessExecutor` 供 V1 对照 |
| `exp_agent/harness/loop.py` | `[已实现]` | 基于原生 Tool Calling 的单 Agent ReAct 主循环（支持 S3 `resume_state` Event Replay 断点续跑与挂起调用缝合） |
| `exp_agent/cli.py` | `[已实现]` | 命令行控制入口：提供 `run`（默认 S3 Managed Runtime，支持 `--v1-legacy`）、`resume`、`status`、`export-trace` 与 `inspect-trace` |
| `exp_agent/runtime/models.py` | `[已实现]` | Session/Job/Attempt 三层有限状态机枚举、终态不可逆迁移校验、双身份不可变 Record、Canonical JSON + SHA-256 指纹与幂等键派生 |
| `exp_agent/runtime/db.py` | `[已实现]` | SQLite 单一事实源 `RuntimeDB`（WAL + 外键 + `BEGIN IMMEDIATE` 原子事务、四表 DDL、`SqliteEventSink` 与 JSONL 确定性导出） |
| `exp_agent/runtime/runner_base.py` | `[已实现]` | 可插拔 `ExecutionRunner` 协议与 `RunCommandSpec` / `ProcessHandle` / `ProcessStatus` 载体 |
| `exp_agent/runtime/runner_local.py` | `[已实现]` | L1 受控本地子进程执行器（路径白名单、环境变量脱敏、文件重定向 + `CREATE_NEW_PROCESS_GROUP`、`psutil` `(pid, create_time)` 防复用、进程树超时强杀与 Windows 两段式孤儿进程扫描） |
| `exp_agent/runtime/recovery.py` | `[已实现]` | `ManagedExperimentRuntime`（Write-Ahead 幂等执行、A1～A4 崩溃对账、场景 B `--resume` 断点续训）与 `RecoveryManager`（两阶段 Reconciliation + Event Replay 恢复） |
| `exp_agent/runtime/runner_docker.py` / `queue.py` | `[已实现]` | L2 Docker 容器沙箱执行器（S4）与单卡 GPU 并发队列限流（S6） |
| `exp_agent/harness/context.py` / `guardrails.py` | `[已实现]` | 长日志自动摘要压缩、重复调用拦截与 Finish 指标事实核验器 |
| `tests/test_config.py` | `[已实现]` | 测试路径解析、运行目录创建及 API Key 脱敏防泄露 |
| `tests/test_split_no_leak.py` | `[已实现]` | 验证受试者/记录零重叠及多记录受试者整组归属不变量 |
| `tests/test_worker_smoke.py` | `[已实现]` | 验证 5 类产物契约、验证集隔离、`--resume` 续训连续性、NaN/列序处理及独立 `eval_test.py` |
| `tests/test_harness_tools.py` | `[已实现]` | 离线验证 6 工具 Schema 导出、4 层错参拦截、预算/防覆盖/发散回报、环境变量脱敏、防测试集泄漏与 JSONL 序号连续性 |
| `tests/test_harness_loop.py` | `[已实现]` | 离线验证 `AgentLoop` 多轮科研闭环、错参自纠错、步数与实验预算护栏、接口异常兜底及 `cli inspect-trace` |
| `tests/test_runtime_recovery.py` | `[已实现]` | 17 条 Runtime 集成测试：ACID 事务回滚、幂等复用与冲突、L1 脱敏与 PID 复用防误杀、超时进程树清理、A1～A4 强杀零重复恢复、场景 B `--resume` 续训及 `AgentLoop`/CLI 端到端恢复 |
| `exp_agent/api/server.py` | `[已实现]` | 薄 FastAPI HTTP 控制接口 |
| `sandbox/Dockerfile` | `[已实现]` | 纯 CPU 开放式诊断分析容器镜像（断网、无宿主目录挂载、非 root、硬限额） |
| `eval/` | `[已实现]` | 固定评测用例、故障注入、V1 vs V2 消融对照与 Optuna 非 Agent 基线 |

## S3 Managed Runtime 端到端数据流

```text
exp_agent/cli.py（run / resume / status / export-trace / inspect-trace）
  ├── [恢复路径] exp_agent/runtime/recovery.py::RecoveryManager
  │     ├── 阶段 1 Reconciliation：扫描未终态 Job -> 核对 (pid, create_time) / 孤儿扫描 / metrics.json / latest.pt
  │     └── 阶段 2 Event Replay ：按 seq 重放 events 重建 messages 与 pending_tool_calls
  │
  └── exp_agent/harness/loop.py（AgentLoop：支持 resume_state 续跑，透传 tool_call_id）
        ├── exp_agent/harness/llm_client.py（OpenAICompatibleLLMClient -> DeepSeek）
        ├── exp_agent/runtime/db.py::SqliteEventSink（同事务写 events + 同步 sessions）
        │     └── runs/runtime.db（SSOT 四表：sessions / events / jobs / job_attempts）
        │           └── 确定性导出 -> runs/exports/<session_id>.jsonl
        └── exp_agent/harness/tools.py（ToolRegistry 4 层拦截 + 6 工具）
              └── exp_agent/runtime/recovery.py::ManagedExperimentRuntime
                    ├── 先查幂等（idempotency_key + request_fingerprint）-> 持久预算 -> 防覆盖 -> Write-Ahead 预写
                    ├── exp_agent/runtime/runner_local.py::LocalSubprocessRunner（L1 脱敏/重定向/指纹/进程树强杀）
                    └── worker/train_ppg_hr.py（RTX 3060 训练，异常中断自动 --resume 续训）
                          └── runs/experiments/<run_id>/{config,metrics,subject_errors}.json, train.log, checkpoints/

[物理隔离在 Agent 工具层之外]
  worker/eval_test.py（锁死测试集，仅最终选型定稿后人工/评测脚本单次执行）
    └── runs/experiments/<run_id>/test_metrics.json
```

## V2 入口

CLI 的 run / resume 都给 AgentLoop 传入 evidence_dir。两个结束分支调用同一个 publish，防止崩溃恢复绕开成绩核验。工具层在托管模式增加 run_sandboxed_analysis。API 通过 requests 表和 JobQueue 复用 CLI 命令处理器。tests/test_release.py 覆盖状态与护栏，test_api_training.py 连通实际训练，test_sandbox_security.py 检查 Docker 路径。
