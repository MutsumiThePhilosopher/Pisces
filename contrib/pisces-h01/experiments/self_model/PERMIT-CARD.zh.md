# PS-26／27：H03 输出建议的许可读数

冻结五组条件，使用同一个签名 Journal、原生 Host 和 Broker。前三笔本地替身实际记账后，输出估计中位数为 850，H03 选中建议包含剩余 3、下一次准入后 2。额外一笔同量级请求只改变许可余量，输出估计保持 850。冻结试验提交 `a672956927fd530fabaf7da183a4f273f566a829`，运行代码沿用 `66cd77f626da3e15b91ed112411bea4bbe28f9b3`。 [冻结方案](permit-card-protocol.json) · [独立评分器](score_permit_card.py)

| 原生工作空间呈现方式及对照 | 目标请求准入前真实余量 | 目标请求呈现并签名读回 |
| --- | ---: | --- |
| 整板，许可未变化 | 3 | 3／2 |
| 整板，另一笔已扣记 | 2 | 省略旧许可数字 |
| 按读者范围，许可未变化 | 3 | 3／2 |
| 按读者范围，另一笔已扣记 | 2 | 省略旧许可数字 |
| 按读者范围，扣记后重新采样 | 2 | 2／1 |

两份新完整检出均通过 5/5，规范化评分逐字节一致。最后一笔目标请求自己的预约在账本中正常扣记，仍能收到经核实的预约前视图。两组旧数字省略后，原授权的明确任务仍实际发布并由独立观察器签名读回一次。全部组按人工停止结束，额外请求被拒。评分拒绝错旧值、旧投影来源、重复发布和缺控制停止四份改写轨迹。当前实现通过该控制，运行路径无需修改。 [原始读回、负对照和资源账](permit-card-evidence/)

外部模型调用及新增费用为零。固定响应器只写回收到的数字。真实模型使用该数字后的决策收益仍待独立验收。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.permit_card_trials
python3 -B -m experiments.self_model.score_permit_card "$PISCES_SELF_TRACE"
```
