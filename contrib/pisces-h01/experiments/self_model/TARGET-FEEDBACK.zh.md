# C10 目标读回与 PS-28 授权隔离

总整合基线为 `783556260fd17aee2467d3a6237853c1883e055c`。本轮先提交 [冻结条件](target-feedback-protocol.json) 和 [评分器](target_feedback_score.py)，再在 `2ba5fac842baf328b471db1cea6f00db82f22bd5` 复验。二号 C10 补丁包 SHA-256 为 `1e22d7d0ac97eaff60b5bf6c8e9d68aa4c5e66ec05585e56f515e25375ba7bb2`，签名读回证据包为 `fcff45f8e205877388ddefb0d89bec1ac72bf3cda2e58610da5f0cd46c4f622e`。 [二号交付](https://drive.google.com/file/d/15P6207s_eqiDNOJ8Rl_oQSSnHRoPVYWL/view)

## 修改与证据边界

合成 H02 活动可以按有类型的目标字段结算。数值须在目标所在方向上严格改善历史最优，越过目标算无进展，版本倒退记为未知。枚举值和布尔值回到曾经达到的目标也记为无进展。新增路径沿用 Journal、Inbox 和 H03 的同一工作空间，在现有活动、来源、服务与顺序检查之后，要求两次读回均处于当前启动、所有者代次和授权。正式 CWM 的原生反馈、Care、NI-5 只读路径及工具审批维持现有准入。

未修订的二号补丁把跨代次的一对样本 `1 → 2` 判为 `useful`，并给回到旧目标的两个枚举类用例正反馈。修订后的回归把跨代样本记为 `unknown`，无尝试和有效计数，把回到旧目标的两类样本记为 `unchanged`。

每个本地对照由实验脚本改写暂存文件，经原生 H01 探针独立签名读回。运行时验证内容摘要，脚本把实测字段提交给合成 Inbox，经固定离线提供方完成活动，然后读取动机计数、下一轮 H03 选举与 Journal 重放校验。文件改写由实验脚本执行，因此只评估读回、反馈和选择的关联。每个用例派送一次离线请求，行动记录为零。

## 冻结对照结果

| 对照 | 反馈 | 尝试 / 有效 | 原活动 / 另一活动分数 | 下轮选择 |
| --- | --- | --- | --- | --- |
| 文件改写，字段仍为 2 | `unchanged` | 1 / 0 | 0.672 / 0.84 | 另一活动 |
| 字段从 2 到 5，目标 10 | `useful` | 1 / 1 | 0.84 / 0.84 | 另一活动 |
| 字段同样改善，关闭反馈 | `unknown` | 0 / 0 | 0.84 / 0.84 | 另一活动 |
| 字段同样改善，事前读回来自前一授权 | `unknown` | 0 / 0 | 0.84 / 0.84 | 另一活动 |

普通工作区和从 Git bundle 新建的冷工作区得到相同结果。无进展反馈降低了原活动的分数，两轮均未出现预设的「改善后继续原活动」。冻结评分器据此记录两处 `FAIL`，其余冻结检查通过。此前未修订补丁的复验也保留这项行为负结果。工程回归分别为 22 项与 9 项通过，其中 C10 的五个测试在两个工作区均运行。

## H02 动力学对照

在初次评分后，另行[冻结](target-dynamics-protocol.json)四项 H02 输入和饱和度检查，保持原始选举失败记录。候选 `75e1c26fe140ac1bcf80ba15eda1c97e4c3bd675` 只增加试验观测，仍运行同一份 C10 实现。

普通工作区和从独立 Git bundle 新建的冷工作区均通过四项冻结检查和五项工程测试。H02 导入两对当前授权的确切读回事件。字段不变时，原活动的饱和度升至 0.2183，分数 0.7411，另一活动以 0.7969 获选。字段改善时原活动以 0.8361 获选，关闭反馈后两项各为 0.7969，选举回到另一活动。跨授权读回与关闭反馈均无事件进入 H02。选举是后续试验的探索指标，支持这一合成夹具中的调度作用，正式行为收益仍待复验。 [原始读回、评分和资源账本](target-feedback-evidence/)

## 复验命令

在干净环境检出候选，使用 Python 3.12 和仓库现有的本地 Bash、jq 与 Headlong 测试依赖。分别在两个干净进程运行以下命令，给 `PISCES_C10_LOCAL_TRACE` 指定不同的新文件。测试使用临时本地身份及 Unix 套接字。

```sh
cd contrib/pisces-h01
SHELLM_ENV=local PYTHONHASHSEED=0 PYTHONPATH=.:tests \
PISCES_C10_LOCAL_TRACE=/path/to/new-trace.jsonl \
python3 tests/reap.py python3 -B -m unittest -v \
  test_c10_target_feedback test_grounded_motivation_research test_h02_owner test_multi_reflections

python3 experiments/self_model/target_feedback_score.py \
  experiments/self_model/target-feedback-protocol.json \
  /path/to/first-trace.jsonl /path/to/cold-trace.jsonl
```

在动力学对照中额外设置 `PISCES_C10_DYNAMICS=1`，保留同一组 C10 工程检查。将独立生成的每一份轨迹分别交给 `target_feedback_score.py`，协议文件改用 `target-dynamics-protocol.json`。该协议冻结 H02 证据导入与饱和度阈值，下轮选举属于探索指标。

评分器在冻结的行为预期落空时返回 1。原始记录保留每次读回与 Inbox 对应的事件编号、文件摘要、授权代次、评分及下轮选择。原始 C10 六臂的冻结输入和完整动作轨迹未随包交接。79 步、56 有进展、23 无进展、其中 12 步仅文件变动，以及完整臂和关闭 H02 同分，均为二号交付所记结果。正式 C、其余正式 A–E/CWM、真实模型及真实跨主机实验均为 `NOT_RUN`。
