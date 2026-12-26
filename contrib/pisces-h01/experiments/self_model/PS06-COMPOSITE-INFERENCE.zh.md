# PS-06 复合端点推断独立复验

三号公开合成 ZIP 的 44 项内部清单和冷跑八项稳定工件均匹配。固定六份继承权重、320 个留出世界产生 1,920 份预测，之后经 Gymnasium 1.1.1 结算 800 条去重路线、4,505 步。独立脚本按棋盘和离散动作逐条重放状态并检验指纹，重新计算四组到达率、Brier 和成对区间。原始包 SHA-256 `ae04e52f194c3f0a8208d699e18d81852b2f097459fafcfd1fa152d93b99d1ce`。 [原交接包](https://drive.google.com/file/d/1JOcjl6k1_KGl7Krg4uJMzhFhVmYY-MHj/view) · [独立复算](ps06-composite-inference-evidence/independent_actions.py)

| 冻结对照 | 短循环图 | 汇合树 |
| --- | --- | --- |
| 八轮相对等预算重启，问后 | +12.50 点，下界 +7.71，通过 | +7.71 点，下界 +3.54，失败 |
| 八轮相对等预算重启，静置 | +15.83 点，下界 +10.83，通过 | +7.71 点，下界 +3.54，失败 |
| 中点换态 | 2/2 通过 | 2/2 通过 |
| 中点冻结、清零、固定展开 | 各 0/2 | 各 0/2 |

八轮相对直接编译四组通过，相对四轮四组未过门。1,920 个显式展开预测向量与迭代逐值一致，严格联合为 `FAIL`。原 G4/G5 为 `FAIL`，正式行动和真实七天为 `NOT_RUN`。 [逐项评分和负结果](ps06-composite-inference-evidence/)

冷跑墙钟 11.696 秒，预测 CPU 5.036 秒，原生模拟器结算 CPU 1.340 秒。外部模型调用、GPU 和新增费用均为零。初次启动时现有环境缺 pip，改用原有锁定 wheel 离线展开依赖。普通沙箱未开放实验所需的网络命名空间，保留原日志。独立评分器首版要求每个真值端点必须被至少一臂选中，修订后按实际访问集计分，未被选择的真值在所有臂计未到达。归档解包后重算结果一致。 [冷运行与原始归档](ps06-composite-inference-evidence/RAW.sha256)

按原包提供的冻结、预测、结算、封存和审计顺序复跑。断网脚本接受含 Gymnasium 1.1.1 的本地路径，以 `PISCES_PYTHON` 指定 Python 3.12 与 NumPy 2.3.5。独立动作审核直接读取冷跑 `rebuild/result` 和冻结 `prereg.json`。 [复建脚本](ps06-composite-inference-evidence/verify-offline)
