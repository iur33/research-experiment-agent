# REA P3 · 受限可编程诊断

## 先看已保存的例子

在仓库根目录运行。使用 Python 3.10 或更高版本，回放只需要标准库，不调用模型。

```sh
python -m eval.openlab.replay 163 stack code
python -m eval.openlab.replay 163 stack both
python -m eval.openlab.replay 151 tone both --first
```

上述三条命令默认读取 examples 中的脱敏摘要。加 --local 才会读取本地生成的 runs/openlab/revised，配合 --first 可读首轮 results。以下数量指原实验记录。每轮各含144份记录，24个案例乘6个策略。results_audit.json 和 revised_audit.json 分别记录复核汇总。两轮共享同一批案例和规则，不能把它们当作两批受试者。

## 执行顺序

1. data.py 使用原BIDMC训练和验证分区，新训练3个基础模型。保留每个种子最低验证MAE的检查点，并在输入或预测上叠加受控扰动。首段59窗，间隔1窗，尾段59窗。同一人相邻段，不能视作独立验证。每次重新生成数据都应在新的工作目录，避免沿用旧结果。
2. study.py 每例先诊断再提交3次完整干预。默认首轮，--revised 为修订轮。工具调用使用原项目的客户端、ToolRegistry和Pydantic校验；评测用专用循环，未接入生产队列。运行需要CUDA、项目依赖和环境变量 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL_ID。仅在服务支持时设 LLM_DISABLE_THINKING=1。不要提交.env。
3. numeric.py 不编译、不直接执行模型源码。小型解释器只处理一维数值数组、有限算子和赋值。P是501个频点的归一化功率，F为频率，D是分人平均偏差变化，A、B分别对应前29窗与随后30窗，C为波形与干净对照的平均相关。代码组最多600字符、180个语法树节点和16个输出数值。模型只收到计算结果、计划和前段反馈。校准量按当前输入处理后预测相对健康参考的差异估计。
4. audit.py 在GPU重新加载检查点、核对动作和后段误差，重放诊断程序并替换P、A、B、C观察输出变化。不计模型调用费用。响应输入不等于程序正确。每例以四个模型组最少的有效动作数截断做敏感性分析，可能截断到0。此分析受处理后行为影响，仅作为补充。

```sh
python -m eval.openlab.data
python -m eval.openlab.study
python -m eval.openlab.study --revised
python -m eval.openlab.audit
python -m pytest -q tests/test_openlab.py
```

## 读结果

fixed为标准诊断，ledger增加显式假设记录，code改为可编程诊断，both同时启用。legacy复用P2贪心的选择顺序，限14/20Hz和单人校准。rule使用完整频谱概览和两人校准，是主要规则参照。修订轮所有模型初始就有相同概览。显式假设组由程序记录增益是否达到0.15bpm，标记仅描述整组动作。单轮调用没有得到唯一且通过校验的工具参数时记空，不能进一步区分格式错误、无调用与多调用。

比较MAE时负边际变化代表改善。代码效应为两种假设条件下开关代码的平均差，假设效应同理。交互为联合组减去两个单独组再加固定组。改善/相近/恶化的0.15阈值不是统计显著性。秒数包括接口等待、调度和共享计算缓存，不能解读为独占运行时间。原始数据与模型权重不在源码包内，需在本地生成。
