# PS-27 低内存下的工作区暂存与发布

原 Broker 读一个小文件时为完整的 8 MiB 文件上限申请缓冲。在只剩 6 MiB 虚拟地址空间的隔离进程中，复制工作区的第一步失败。候选从已打开且经过普通文件校验的描述符取得长度，按实际大小加一个字节读取。原 8 MiB 上限先于分配检查。文件在长度采样和读取之间增减时，沿用 `file_readset_changed` 拒绝路径。

| 冻结测量 | 基线 | 候选冷检出 |
| --- | --- | --- |
| 8,192 B 样本的 Python 分配峰值 | 8,393,446 B | 13,062 B |
| 实际 `RLIMIT_AS` 留出 6 MiB | 分配失败 | 复制、比较、核对与发布完成 |
| 最后一处发布闸门触发次数 | 0 | 1 |
| 独立读取目标文件 | 原内容 | 与发布回执一致的新内容 |
| 夹具在读取前实际增减已打开文件的长度 | 两种变更均被读入 | 两种均被拒绝 |

空文件、恰处上限的文件、超限及符号链接按原边界检查。冻结撤权对照中原文件保留，临时发布文件被清除。直接发布夹具使用合成文件和真实文件系统，内存上限退出时恢复。原生文件发布、失败回滚和 B9 同次独立读回另用固定模型替身复跑。合计 6/6，墙钟 31.493 秒。独立的 96 MiB tmpfs 存储过期批次耗时 53.013 秒，三个真实 `ENOSPC` 对照均通过原冻结评分，覆盖预留后和呈现后过期。两个批次的外部模型调用均为 0。 [存储原始轨迹](stage-memory-evidence/storage-expiry.jsonl) · [独立评分](stage-memory-evidence/storage-expiry-score.json)

冻结协议 `d5d03a1`，统一两版读前变长注入的夹具 `4af2e3391648e3aab349635541475daf7a3bf603`，候选源码 `8aefd5bcb9333db7ae85820c1e27addd45bdddb2`。冷检出采用 Linux、Python 3.12.14、bubblewrap 和无网络命名空间。完整 Git 检出后从 `contrib/pisces-h01` 运行。

```sh
SHELLM_ENV=local PYTHONPATH=.:tests python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.stage_memory_trials
```

此证据覆盖局部工作区处理的缓冲区失效。整机物理内存耗尽、持续运行下的真实模型决策和真实生产恢复仍待验。 [冻结判据](stage-memory-protocol.json) · [基线与冷跑原始记录](stage-memory-evidence)
