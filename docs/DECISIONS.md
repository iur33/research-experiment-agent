# 架构决策记录（ADR）

记录本项目在架构演进中的关键工程取舍与设计边界。

## ADR-001：独立 Git 仓库与数据/密钥边界隔离
- **背景**：实验代码、原始数据集（约 146 MB CSV）、运行期 SQLite 数据库与模型 API 密钥不应与零散学习脚本混放，也不得提交至版本库。
- **决策**：将 `research-experiment-agent` 作为独立 Git 仓库维护并配备专属 `.venv`。切分清单仅在本地生成，生成时使用顺序别名；`.env`、`data/raw/`、`runs/` 与 `*.db` 全部由 `.gitignore` 严格隔离。

## ADR-002：按 46 名独立受试者切分 BIDMC 并锁死测试集
- **背景**：核查 BIDMC 全部 53 份 `*_Fix.txt` 发现其对应 **46 名独立受试者**（其中 3 人 各含多条 8 分钟记录）。直接按文件编号或时间窗随机切分会导致同一受试者跨集合泄漏；允许 Agent 反复读取测试集指标调参同样会引入测试集泄漏。
- **决策**：从 `*_Fix.txt` 提取 `MIMIC II matched wdb ID` 整组切分受试者，固化至 `data/splits/split_v1.json` 并配自动化防泄漏单测；Agent 工具与训练脚本严格限制在 `train / val` 内运行，独立 `test` 集锁死在 `worker/eval_test.py` 中，仅在最终方案锁定后评估一次。

## ADR-003：SQLite 作为单一事务事实源，JSONL 作为导出视图
- **背景**：若在运行期将事件分别独立写入 SQLite 和 JSONL 文件，服务在两次写入之间崩溃会导致状态分裂、难以对账。
- **决策**：V1 基线（S2）先采用最小 JSONL 事件日志；从 S3 起全面切换为 **SQLite 单一权威存储**（关闭驱动隐式事务，统一采用 `BEGIN IMMEDIATE` + `WAL` + `PRAGMA foreign_keys=ON`），将 Session 状态变更、事件追加与 Job/Attempt 状态更新纳入同一数据库事务原子提交，JSONL 改为通过 `export_events_to_jsonl` 从 SQLite 可重复导出的轨迹视图。

## ADR-004：Write-Ahead 提交、双身份模型、幂等四件套与 Windows 进程指纹核对
- **背景**：先起训练子进程再写数据库会在写库前崩溃时造成重启重复启动；Windows 进程退出后 PID 可能被操作系统复用，单凭 PID 无法可靠确认原任务仍在运行；此外在 Windows 真机实测中发现两项系统级边界：（1）直接对全系统进程调用 `psutil.process_iter(attrs=["pid", "create_time", "cmdline"])` 会因受保护/挂起进程耗时超过 40 秒；（2）Windows `.venv\Scripts\python.exe` 为重定向启动器，会派生共享相同命令行的真实 `python.exe` 子进程。
- **决策**：
  - 区分逻辑实验身份（`job_id` / `run_id` / `idempotency_key`）与物理执行尝试（`attempt_id` / `attempt_no`），配合 `request_fingerprint`（Canonical JSON + SHA-256）与 `UNIQUE(session_id, idempotency_key)` 防止重跑与同键异参冲突，且入口严格遵循“先查幂等 → 再查持久预算 → 再查防覆盖 → Write-Ahead 预写”；
  - 采用 Write-Ahead 先事务写库再非阻塞 `Popen`（标准流追加式文件重定向 + Windows `CREATE_NEW_PROCESS_GROUP`）拉起进程，立即采集 `(pid, process_create_time)`；
  - 针对刀口 A2（已拉起但未写 PID 前崩溃）的孤儿进程扫描采用**两段式懒过滤**（先仅拉取 `["pid", "name"]` 筛出 Python 进程再读 `cmdline`，扫描耗时从 42.6s 降至 ~53ms）与**顶层祖先优选**（自动匹配与 `Popen.pid` 一致的父进程句柄）。

## ADR-005：混合执行策略（L1 受控本地进程防护 + L2 Docker 诊断沙箱）
- **背景**：模型训练耗时高且需要严格复现、幂等与 Checkpoint 断点续训，而科研异常诊断常产生无法预先穷举的临时分析与绘图需求。
- **决策**：抽离可插拔的 `ExecutionRunner` 接口：
  - 训练作业走白名单结构化工具 + `LocalSubprocessRunner`（L1 受控进程防护：目录/日志路径白名单、环境变量脱敏不透传 API Key/Secret、超时进程树递归强杀；明确界定为受控脚本防护，不夸大为完整 OS 级硬隔离）；
  - 开放式分析与绘图代码走 `DockerSandboxRunner`（L2 容器沙箱：`--network none` 断网、数据与结果 `:ro` 只读挂载、仅挂载独立 `artifacts/` 可写、非 root、CPU/内存/超时硬限额）。

## ADR-006：分阶段交付优先级
- **决策**：按 `P0 → P1 → P2 → P3` 推进——优先打通 P0（实验闭环 + 可靠 Managed Runtime 恢复）与 P1（Docker 诊断沙箱 + 故障注入与基线对照评测），再补 P2（FastAPI 薄控制面与单卡 GPU 并发队列限流，且明确区分并发任务限流与显存硬隔离），P3 扩展优先选择高预算动作的人工审批暂停/恢复机制。

## ADR-005 诊断输入、成绩发布和接入审批

容器不挂载实验目录，防止同一目录后续新增独立测试成绩时被诊断脚本读取。临时脚本只获得当前会话成功的验证指标。结构化成绩从这些文件重建，自由文本保留在事件中供复查。代价是正式输出不包含未经核验的原因分析。

控制请求在创建会话前完成审批，使用独立 requests 表区分等待与运行。单进程队列降低单卡竞争，代价是长任务会阻塞后续请求。队列自身不提供多进程选主或身份鉴权。
