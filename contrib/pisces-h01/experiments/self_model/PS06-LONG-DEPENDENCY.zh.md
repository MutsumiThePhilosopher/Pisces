# PS-06 长程依赖独立冷复验

第三号公开合成包 SHA-256 `80cc158269c25f6c760291d9585f6ab4c3457243f59a39a2fbf3dc04d71c1bdd`。39 项清单及冷复建的八项稳定工件匹配。冻结的 512 个合成世界和 2,048 份预测通过 Gymnasium 1.1.1 结算。独立从原棋盘、输入和指纹重新执行 978 条去重轨迹的 5,359 步，再按同一世界的两种条件重算成对的到达率、Brier 和对数损失。 [原交接包](https://drive.google.com/file/d/1cLSf_e9FwDvov12jv7w9MuivWRqahAah/view) · [原始记录与复算](ps06-long-dependency-evidence/)

| 远端行为对照 | 分支树／问后与静置 | 带桥梯形网／问后与静置 |
| --- | --- | --- |
| 八步相对四步的到达率 | +18.75／+18.75 点 | +21.88／+23.44 点 |
| 中点交换、清零及冻结 | 三机制各 2/2 | 三机制各 2/2 |
| 等槽线性传播 | +0.78／+0.78 点，区间跨零 | −0.39／+0.78 点，区间跨零 |
| 树消元 | 两组均相同 | +2.73／+4.30 点，区间跨零 |

四组线性传播的 Brier 改善区间下界均为正，近端相对签名拉普拉斯的非劣门 4/4，独立于远端行为门。2,048 份显式展开预测逐值一致。严格联合及原 G4/G5 保留 `FAIL`。真实模型服务、正式行动及七天为 `NOT_RUN`。 [锁定判据和完整评分](ps06-long-dependency-evidence/verified.json)

断网固定包冷跑墙钟 21.887 秒，锁定预测 CPU 3.613 秒，模拟结算 CPU 2.629 秒。外部模型、GPU 和新增费用为零。原始证据打包后重新解包并重计，匹配归档前结果。 [原始归档及资源账](ps06-long-dependency-evidence/RAW.sha256)

在三号源包根目录按冻结、预测、结算、封存、审计顺序执行。断网脚本接受 Gymnasium 1.1.1 依赖目录，`PISCES_PYTHON` 选择 Python 3.12 和 NumPy 2.3.5。独立复算读取 `rebuild/result` 与 `prereg.json`，并通过 `PYTHONPATH` 使用上一轮的独立动作复放脚本。 [复建脚本](ps06-long-dependency-evidence/verify-offline) · [独立动作复放脚本](ps06-composite-inference-evidence/independent_actions.py)
