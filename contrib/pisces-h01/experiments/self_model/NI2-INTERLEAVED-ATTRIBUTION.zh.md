# NI2 无名交错写入的原生归因复验

三号公开合成包 SHA-256 `2749c1f33e78f493ea601349f74f921876deffcf9898b0732dd33c8266093706`。53 项清单及十项冷运行稳定工件逐字节匹配。固定的四份父轮资产、320 对布局、1,280 条锁定读出与 24 个封闭见证保持一致。冷复建重跑 FrozenLake 和 MiniGrid 的 18,510 条原生轨迹、77,825 个动作，另从落盘轨迹独立重计成对到达率和各门槛。 [三号交接包](https://drive.google.com/file/d/1VmhrUk0t4CLE7rYNehQXB6yB5tfRO7VM/view) · [独立聚合评分](ni2-interleaved-attribution-evidence/independent_arrivals.py)

| 六格包环境与障碍 | 到达率 | 相对合并槽 | 相对匹配换史 | 相对同容量无名精确计数 |
| --- | ---: | ---: | ---: | ---: |
| FrozenLake · 6 | 90.21% | +6.25 点 | +17.92 点 | −6.67 点 |
| FrozenLake · 7 | 96.04% | +2.92 点 | +7.92 点 | −3.33 点 |
| MiniGrid · 6 | 91.67% | +7.08 点 | +23.75 点 | −6.46 点 |
| MiniGrid · 7 | 95.63% | +3.12 点 | +17.29 点 | −2.50 点 |

相对合并槽，两个六障碍组达到冻结五点门槛，两个七障碍组未达到。匹配换史与等容量乱序各通过 4/4。硬指派和同容量无名精确计数非劣各为 0/4，严格联合保持 `FAIL`。两格包的主合并门 0/4，归因纯度低于六格包。原生与 PA 既有结果保持原判，正式行动、PS-06 和七天均为 `NOT_RUN`。 [原始轨迹及评分](ni2-interleaved-attribution-evidence/)

冷复建墙钟 88.924 秒，实际模拟结算 6.544 秒。逐项重算写入和混合风险 288 次，最大差异 2.98e-08，核验进程峰值 117,292 KiB。外部模型、GPU 和新增费用为零。归档解包后的独立聚合结果一致。 [资源账和原始归档校验](ni2-interleaved-attribution-evidence/RAW.sha256)

将原包解到 `source/`，同级创建 `rebuild/`。脚本第一个参数为固定依赖目录，使用 NumPy 2.5.5、Gymnasium 1.1.1、MiniGrid 3.0.0 和 pygame 2.6.1，`PISCES_PYTHON` 指定 Python 3.12。独立到达率复算接受 `rebuild/result` 和 `prereg.json`。 [断网复建入口](ni2-interleaved-attribution-evidence/verify-offline)
