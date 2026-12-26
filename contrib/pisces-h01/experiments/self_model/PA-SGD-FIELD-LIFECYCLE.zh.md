# PA-01 同字段请求生命周期的独立冷复验

在断网 Linux 上从三号冻结包、上轮配对包和官方 SGD `e852981ae34990f4358979625854259302feaa78` 重建。两个包的 25 项和 63 项清单及 44 个稳定结果均匹配。两份原始文件摘要随附，复建使用 Python 3.12.14、NumPy 2.3.5 和 SciPy 1.17.0。 [本轮冻结包](https://drive.google.com/file/d/1YgPKD1u2jC66NqYBcUDL-cdVkLPS5roF/view) · [上轮配对包](https://drive.google.com/file/d/1fW7k3xiYxkOW5_x-wjUKR-25CnX6A4CM/view)

| 队列 | 覆盖 | 冻结结果 |
| --- | --- | --- |
| 旧名单 | 393 对，56 次封闭读出 | 六个合格面板的历史概率、同字段绑定和单名额效用均为 `FAIL` |
| 双侧新名单 | 211 段测试、26 段验证对话，穷举得 0 个同输入合法配对 | `NOT_RUN` |
| 单侧新受体 | 56 对，56 次封闭读出，旧供体只提供历史 | 最大分层 17 个有效受体，低于预登记的 24 个，全部为 `NOT_RUN` |

在旧名单达到人数门的面板中，等容量逐字段明文记录与近期明文记录的 Brier 非劣合计 6/6，首选非劣 4/4。独立复验重建实际后续请求、配对所用的当前数值包、严格大于 0.20 的单名额决定和命中计数，并核对两个明文基线的配对区间。供体结局读取数为零。预登记的单名额效用为命中 +1、误占 −0.25 和等待 0。这里的单名额决定是公开标签上的离线反事实，正式 H03 行动及七天实验依各自账本。 [独立核验器](check_pa_sgd_field.py)

状态 64 B，当前输入 712 B，输出 96 B，活跃逻辑上界 872 B。完整冷复建墙钟 153.003 秒，生成阶段宿主与工作进程峰值均为 505,196 KiB。候选读出 CPU 中位 68.296 μs，本地 Python 临时分配峰值 21,032 B。原生概率独立重算最大差 1.49e-08。GPU 和外部模型调用均为零。此报告随附聚合和摘要，逐条对话、逐案分数与拟合权重留在本地。 [冻结配置、核验结果和资源账](pa-sgd-field-lifecycle-evidence/)

按冻结包的 `HANDOFF.zh.md` 在新的本地输出目录运行 `bash rebuild.sh /path/to/sgd /path/to/paired-residual.zip /path/to/cold`。复核时在 `PYTHONPATH` 加入该复建目录的 `nc/ni`，以同一隔离 Python 运行 `python check_pa_sgd_field.py /path/to/sgd /path/to/cold/target /path/to/cold/receiver`。
