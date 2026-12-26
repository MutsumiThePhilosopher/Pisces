# PS-26／27 已记账许可与 H03 排名及普通呈现

在 `af7fdcb42a7f91556584bdc2fbbe2820ed314502`，H02 投影仍停在用量为零时，即使两笔计算已真实记账，H03 以及普通 H02 请求仍采用 0 风险。五组固定对照使用同一个 Journal、原生选举、许可分配、固定模型替身和实际文件工具，由独立观察者读回后续策略标签。 [冻结方案](budget-risk-protocol.json) · [固定评分](score_budget_risk.py)

| 冻结条件 | 基线 H03／普通风险 | 候选 H03／普通风险 | 候选规则替身写入 |
| --- | --- | --- | --- |
| 四份许可中两份记账，H02 尚未刷新 | 0／0 | 0.5／未知 | `check` |
| 同一条件，禁用扩展自我快照 | 0／0 | 0.5／未知 | `check` |
| 两份记账后刷新 H02 | 0.5／0.5 | 0.5／0.5 | `reserve` |
| 已记账的一份许可随后结算 | 0.25／0.25 | 0.25／0.25 | `continue` |
| 显式使用最后一份许可 | 无可选提名／0 | 无可选提名／0 | `continue` |

运行候选 `48350a1b0b02a36c327edcdc2d4ecba3d4cd4811` 使用原有账本计算已用份额。H03 在记录的 H02 风险过时后读取当下的签名授权记录，把其引用与 H02 根一同绑定到选举。风险低估的两组中，两个候选各从 0.79 调整到 0.73，原始 H02 游标保留。普通请求暂将过期风险标为未知。当前请求的自身预约只从首呈现核对视图排除，额度仍照常扣记。最后一份许可的额外派送被拒。 [带来源的排名、普通提示与签名读回](budget-risk-evidence/)

同一冻结条件下，基线 `c2bb27274010d6ae80213575f80e0e9d5426e795` 通过 3/5，候选完整检出通过 5/5。每组各有一次发布和独立签名读回。首版夹具将受保护的最后许可当成可选提名，并在同笔在途对照 中漏做初始 H02 投影。修订改用原生显式最后请求并给在途场景建立真实起始状态，旧版自体开关遵守已有约束。保留原失败。独立复算 0.06 的排名扣分，评分器拒绝旧值、缺失授权参照、重复记账和错误读回四份改写证据。 [原失败和复算记录](budget-risk-evidence/)

既有许可视图 5/5、宿主视图 6/6、占用时钟 3/3、温冷视图、双提名和账本 13/13。自我模型 16/16、固定公开 NI-5 同循环 3/3、持续原生 7/7。后三组归一化效果与前一候选一致，30 项公开输入和九项依赖核验通过。 [冷运行与原始轨迹](budget-risk-evidence/)

`check`、`reserve` 和 `continue` 是固定规则替身写入的标签。两条实际提名的分值均发生变化，组内相对顺序无已测差异。外部模型调用和新增费用均为零。真实模型自主收益、四号真实私有恢复、正式 A–E／CWM、物理跨机和七天依原台账。

## 复建

在完整检出的 `contrib/pisces-h01` 使用 Python 3.12.14、断网 Linux 命名空间与 272 MiB 私有 tmpfs。`OUT` 为新建的可写证据目录。 [固定 NI-5 和持续原生复建](CURRENT-JOINT-RECHECK.zh.md)

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.budget_risk_trials
python3 -B -m experiments.self_model.score_budget_risk "$PISCES_SELF_TRACE"
```
