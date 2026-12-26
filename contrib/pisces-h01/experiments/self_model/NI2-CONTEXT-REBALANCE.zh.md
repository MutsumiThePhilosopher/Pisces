# NI2 历史容量分配的独立冷复验

三号冻结包在断网环境从公开 Memory Gym `a94f2b60d1769ea44df3226561488768e1dff9f4` 和六个锁定 wheel 复建。先比较留出种子的承诺和冻结状态，再打开种子。原生 Mystery Path Grid 重放 192 个目标布局、17,280 次历史动作、15,808 次共同预测轨迹动作、132,842 次实际干预动作及 20 份封闭状态见证。32 项稳定摘要匹配。总整合另从原始记录重算 144 项配对效果及置信区间，校验分区内换史和零状态与关闭机制的完整动作记录一致。

| 起点与目标 | 历史改变行动 | Brier 概率 | 相对精确回执非劣 | 历史容量或晚期非劣 |
| --- | --- | --- | --- | --- |
| 西侧，早期 | FAIL | PASS | FAIL | FAIL |
| 西侧，晚期 | FAIL | PASS | PASS | FAIL |
| 北侧，早期 | FAIL | PASS | FAIL | FAIL |
| 北侧，晚期 | FAIL | PASS | FAIL | FAIL |

历史占 49 B，早期四槽各 8 B，晚期四槽各 4 B，另有 1 B 保留位。完整活动状态 101 B，查询 36 B，输出 16 B。槽内换史保持预算和时期，实际环境动作未达到冻结收益门，联合结果保留 `FAIL`。当前证据支持受限场景的概率改善，正式 Pisces 行动、长期转移及七天试验继续按各自验收。

运行器与评分全流程耗时 107.647 秒。生成部分墙钟 43.880 秒、CPU 41.415 秒，宿主与工作进程峰值均为 58,804 KiB。原生重放与评分墙钟 62.264 秒。GPU 和外部模型调用均为零。

冷回放时取三号冻结包，校验整包和内部清单，解包到新目录的 `handoff`。将证据目录里的 `verify-offline` 复制到同级，使用同一公开源码和冻结 wheel 目录运行 `bash verify-offline /path/to/memory-gym /path/to/wheels`。评分复核可从本目录运行 `python check_ni2_rebalance.py ni2-context-rebalance-evidence/raw ni2-context-rebalance-evidence/protocol`，版本使用冻结的 NumPy 2.5.5。

[三号冻结包](https://drive.google.com/file/d/1oR5HLGVDznW4Q-zK77e1V82TIHkNEywi/view) · [冻结配置、原生轨迹、独立评分和资源账](ni2-context-rebalance-evidence)
