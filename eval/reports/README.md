# 基准快照

2026-12-19，Windows RTX 3060 Laptop GPU。bench19.json 是 5 组配对工具层场景及 5 个成绩发布用例。ok 仅指工具成功返回，发散以 status 为准。重复提交为丢弃成功回执后重建工具并传入相同调用 ID。无断点退出和发散应保留失败。context 两项分别为原始和压缩后的合成消息字符数。

rea19_agent 与 rea19_optuna 各运行五次，模型 deepseek-flash，固定种子 42。最佳验证 MAE 分别为 3.3347 和 3.3941 bpm。首组相同配置差 0.0496，分别覆盖 5 和 3 种组合，单次结果不足以推断策略优劣。按最低验证 MAE 锁定 rea19_agent_exp02，唯一一次独立测试 MAE 2.7035、RMSE 4.0641 bpm。未对另一策略执行独立测试。

sandbox19.json 来自 Mac 上单独的 Linux Docker 环境。5 项合成条件检查和绘图正对照通过。此结果不代表 Windows 节点具备 Docker 或容器能抵御所有攻击。

## Recomputing the comparisons

Run `python scripts/verify_results.py` from the repository root. The script reads [scores.json](scores.json). Each row below describes one array in that file. Numeric records support aggregation only. They omit free text, raw waveforms, checkpoints, model responses and participant-level details.

| Array | Row fields in order |
| --- | --- |
| pool | training seed, candidate index, validation MAE |
| search | seed, strategy, ordered indices of the five choices |
| faults | simulated case, runtime version, valid result, duplicate launches, false success |
| diagnosis | observation mode, exact action match |
| p2 | later MAE for untreated, greedy, batch and sequential strategies, then batch and sequential token counts, then their accepted probe counts |
| results / revised | training seed, controlled case, strategy, untreated later MAE, selected later MAE |

P0 uses 12 candidates for each of five seeds. Random expectation averages over every four-element subset of the remaining eleven after fixing candidate zero. The actual five random samples average 3.28519. P1 has 30 cases per mode. In P2, 23 of 40 cases had three accepted probes on both sides. In this selected subset, sequential and batch scores were 4.650 and 5.030. Probe counts depend on policy behavior, so this subset is descriptive.

| P3 round | Previous rule | Updated rule | Fixed | Ledger | Code | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 6.158 | 4.249 | 5.513 | 5.713 | 6.066 | 6.180 |
| Revised | 6.158 | 4.249 | 4.490 | 5.193 | 4.810 | 5.369 |

P3 uses three seeds and eight cases. The revised protocol changed instructions and supplied a common overview after the initial round. Rules are reused. Do not pool the rounds or attribute differences to a single change. Aliases in the split generator apply to new local runs. The published metrics are historical observations.
