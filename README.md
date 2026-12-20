# Research Experiment Agent

[English](README.en.md)

REA 在 BIDMC 脉搏波心率估计任务上执行实验、恢复中断任务，并从验证文件生成可复核的排名。V1 保留同步执行器。V2 默认使用 SQLite 托管训练。

```mermaid
flowchart LR
  CLI --> Loop
  API --> Queue[审批与串行队列] --> Loop
  Loop <--> LLM
  Loop --> Tools[Pydantic 工具校验]
  Tools --> Runtime --> Worker[本地训练]
  Runtime <--> DB[(SQLite)]
  Worker --> Val[验证产物] --> Finish[核验与排名]
  Val --> Docker[断网诊断容器]
  Docker --> Tools
  Tools --> Loop
```

## 离线回放与结果复核

仅需 Python 3.10 以上版本的标准库，无需下载数据、配置模型或使用 GPU。

```sh
python -m eval.openlab.replay 163 stack code
python -m eval.openlab.replay 163 stack both
python -m eval.openlab.replay 151 tone both --first
python scripts/verify_results.py
```

前两条命令回放同一复合故障。每行依次展示是否翻转极性、滤波频率、校准人数和前段 MAE。仅代码组最终保留极性翻转，后段 MAE 为 3.069 bpm。联合组取消翻转，后段为 8.467 bpm。人数相同的动作可能涉及不同对象，摘要已移除具体编号、逐人误差和模型原文。

| 评测 | 主要发现 |
| --- | --- |
| 运行时 | 模拟回执丢失的重复启动从 20 次降至 0 次，有断点恢复从 0/20 升至 20/20 |
| P0 调参 | 完整反馈 3.346，TPE 3.293，随机期望 3.306 |
| P1 诊断 | 仅均值 9/30，完整观测 21/30，专用规则 25/30 |
| P2 交互 | 逐步 4.585，一次提交 6.369，贪心 3.749。逐步组消耗约 5.59 倍 Token |
| P3 修订轮 | 标准 4.490，仅假设 5.193，仅代码 4.810，联合 5.369，规则 4.249 |

误差为心率平均绝对误差（MAE，bpm），越低越好。P0 比较验证最优成绩。P2、P3 使用专用评测循环和匹配的健康参考，在相同验证受试者的前后时间段上诊断与评分。受控干预结果不代表独立受试者上的泛化表现。参阅[配对实验](eval/paired/README.md)、[假设与代码实验](eval/openlab/README.md)及[数值口径](eval/reports/README.md)。

## 从源码运行

在仓库根目录使用 Python 3.10 或兼容版本的独立虚拟环境。按平台选择 PyTorch 构建。Docker 指令使用外部 CLI，不需要 Python Docker SDK。

```bash
python -m pip install -e ".[ml,api,eval,dev]"
python -m pytest -q
python -m eval.run_benchmark
python scripts/download_bidmc.py
python -m worker.split_bidmc
python scripts/check_env.py
```

离线对照依赖源码树下的测试 Worker。真实 Agent 还需复制 .env.example 为 .env，填写兼容 Tool Calling 的模型配置。切分文件在本地生成，使用可关联的顺序别名。连接模型会向配置的服务发送任务和工具观测，可能产生费用。请先核对数据使用条件和[运行边界](SECURITY.md)。

```bash
python -m exp_agent.cli run --session-id demo01 --goal "训练一组默认基线，查看验证误差" --max-experiments 1
python -m exp_agent.cli status --session-id demo01
python -m exp_agent.cli inspect-trace --session-id demo01
# 仅在原控制进程退出后恢复
python -m exp_agent.cli resume --session-id demo01
```

每次对照使用未占用的新前缀。Optuna 可重复采样，Agent 提示要求尽量探索不同组合。每组 5 次、每次 10 轮，比较最低验证 MAE。两条命令均不会评估独立测试集。仅在锁定模型后，由独立操作者一次性使用 worker/eval_test.py。

```bash
python -m eval.baseline_optuna study01 optuna
python -m eval.baseline_optuna study01 agent
docker build -t rea-analysis:1 sandbox
python -m eval.sandbox_check
python -m uvicorn exp_agent.api.server:app --host 127.0.0.1 --workers 1
```

## 服务和故障边界

- 本地 /docs 提供交互接口。POST /sessions 的请求体示例为 `{"goal":"运行基线","budget":6}`。用 GET /sessions/{id} 查看进度和成绩。预算范围 1 至 12，超过 5 次等待 POST /sessions/{id}/approve 或 /reject。失败且会话未终结时可 POST /sessions/{id}/resume。
- 仅限可信本机单服务进程使用。审批发生在创建 Agent 会话之前。请求状态持久化到 requests 表，关闭重启后保留。服务串行消费，不限制其他命令行进程，也不隔离显存。无账号鉴权，请勿对公网开放。
- 训练只接收结构化参数。容器经标准输入接收当前会话验证指标，无宿主目录挂载，断网、只读根目录、非 root、1 CPU、384 MiB、48 个进程、32 MiB 临时盘。默认 15 秒，镜像缺失直接报错。输出只接收限定大小的日志、PNG 和 JSON，按不可信内容处理。
- 正式报告只重建已核验的验证排名。原始模型分析保存在 SQLite 及导出轨迹。累计 160000 Token 在下一轮请求前检查，可能超出最后一轮用量。连续三批相同调用后停止。单条长工具返回只保留关键字段及尾部，完整结果可查事件。
- 环境变量 REA_TRAIN=1 启用真实训练接口测试，REA_DOCKER=1 启用容器测试。后者要求当前主机已构建镜像。参阅 [结果与口径](eval/reports/README.md)、[代码地图](docs/CODE_MAP.md) 和 [设计决策](docs/DECISIONS.md)。

## 数据集来源与致谢

- **BIDMC PPG and Respiration Dataset (v1.0.0)**：https://physionet.org/content/bidmc/1.0.0/  
  Pimentel, M. A. F., Johnson, A. E. W., Charlton, P. H., Birrenkott, D., Watkinson, P. J., Tarassenko, L., & Clifton, D. A. (2017). *Toward a Robust Estimation of Respiratory Rate From Pulse Oximeters*. IEEE Transactions on Biomedical Engineering, 64(8), 1914–1923.

## 开源设计参考

本项目在各阶段按需参考了 Microsoft RD-Agent、Learn Claude Code、DeepSeek Harness、Huey、LangGraph、Temporal Python Samples、Smolagents、MLflow 与 Optuna Examples 的设计思想，具体取舍记录于 [docs/DECISIONS.md](docs/DECISIONS.md)。

数据集作者为 Marco Pimentel、Alistair Johnson、Peter Charlton 和 David Clifton。[PhysioNet 数据页面](https://physionet.org/content/bidmc/1.0.0/)列明数据许可为 Open Data Commons Attribution License v1.0。

## 许可证

项目代码 © 2026 iur33，采用 [MIT 许可证](LICENSE)。数据集适用上文列出的独立许可。
