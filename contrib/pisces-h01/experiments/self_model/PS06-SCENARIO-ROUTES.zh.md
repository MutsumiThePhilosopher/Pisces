# PS-06 相关场景路线筛选独立复验

三号公开合成包 SHA-256 `5a9cfefe9be91050e6bc2f371c30fe82d4b1528f0e2f7d3b99bbe386e4d15ba0`。36 项原清单及八项冷跑稳定工件匹配。384 个世界、2,304 份锁定读出通过固定 FrozenLake 执行。独立按格状态重放 4,764 条路线和 20,438 步，重算配对到达率，以及固定 16 条路线在相关场景分布下的精确积分。 [交接包](https://drive.google.com/file/d/1HFTlmwWjga8vDNlGEOI5UFoL3GJdgS_n/view) · [轨迹及上界复算](ps06-scenario-routes-evidence/independent_routes.py)

| 冻结指标 | 车道故障 | 交叉锋面 |
| --- | ---: | ---: |
| 八轮实际到达率 | 32.12% | 33.33% |
| 八轮相对四轮 | +4.34 点 | +2.95 点 |
| 固定路线集内精确积分相对边际乘积的预期提升 | +1.80 点 | +2.12 点 |
| 精确积分相对八轮筛选的预期提升 | +2.57 点 | +2.40 点 |

八轮对四轮两组低于冻结的五点阈值，同预算筛选对照、换态和清零均未过门。问后与静置各自保持原负判，2,304 份显式展开与迭代逐值一致。精确积分的上界来自固定候选路线和封存场景分布，原生到达率与之分列。严格联合及 G4/G5 为 `FAIL`，正式行动和真实七天为 `NOT_RUN`。 [固定评分及算式审计](ps06-scenario-routes-evidence/)

冷复建墙钟 24.778 秒，实际模拟器结算 CPU 2.230 秒。问后及静置分别 256、768 次路线检查，原审计复算 528 个向量和 32 次封闭见证。冷跑单次精确积分 CPU 中位数 0.0048 ms，问后筛选 0.222 ms，静置筛选 0.595 ms。外部模型、GPU 和新增费用为零。原始归档解包后的独立复算一致。 [原始归档与校验](ps06-scenario-routes-evidence/RAW.sha256)

将原包解到 `source/`，同级建 `rebuild/`。复建脚本第一个参数为 Gymnasium 1.1.1 的固定依赖目录，`PISCES_PYTHON` 选择 Python 3.12 与 NumPy 2.3.5。独立脚本读取冷复验 `rebuild/result` 和原 `prereg.json`。 [断网复建脚本](ps06-scenario-routes-evidence/verify-offline)
