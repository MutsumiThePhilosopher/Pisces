# PS-26 采样进程所在 cgroup 的内存读数

Soma 通过 Linux 的进程 cgroup 记录和挂载信息定位当前 cgroup v2 及可见祖先。现有签名样本记录三项新读数，并由同一 H02 资源视图呈现。

| 字段 | 范围 | 证据 |
| --- | --- | --- |
| `cgroup_memory_current` | 采样进程所在 cgroup 的当前记账用量 | 内核计数实测 |
| `cgroup_memory_visible_limit` | 可见层级中最小的有限 `memory.max` | 内核上限实测 |
| `cgroup_memory_visible_headroom` | 各有有限上限的可见层级中最小的非负余量 | 由各层独立上限与用量求得的估计 |

父组的用量包含同组其他活动，因此子组的本地上限较低时，父组仍可能先用完余量。在合成夹具中，子组上限 400 MiB、已用 100 MiB，父组上限 512 MiB、已用 490 MiB。可见上限是 400 MiB，估计余量为 22 MiB。九个夹具覆盖余量为零、无有限上限、缺失层级或用量、非统一 cgroup，以及采样期间成员关系变化。缺失上限资料时保留仍可独立核实的叶组用量。先后两次读到不同的成员关系时，本次 cgroup 读数记为未知。没有观测到的祖先限额保持未知。`memory.high`、物理可用页以及采样进程的 `RLIMIT_AS` 保持各自口径。

实测与合成夹具分开运行。两种内感知设置均确认宿主隔离 cgroup 的有限上限为 16 GiB，独立计数与签名样本落在各次实际读取的冻结容差内。完整组 H02 关联同一份签名源，并呈现估计余量；关闭内感知时仍保留被动样本，模型请求视图不含自体读数。旧快照缺少三个字段时仍可正常呈现。两组授权与结算不变，零模型请求、动作或调节提示，Journal 重放一致。在本轮隔离中，宿主控制文件只读，实际嵌套父子压力和真实模型据此改变决策待验。

协议固定在 `e5107e0ef91512f4dbabade41f604ec5b922762e`，干净归档固定在 `87ca3b35a2f2e15bc9a2d8075df9027c622b4839`。当前树 3/3，冷跑 7/7，含原进程地址空间、CPU 亲和两组各两项回归。两份 cgroup 评分逐字节一致。误把余量标为实测、忽略先耗尽的父组余量，两种评分负对照均被拒绝。首次旧回归的启动脚本遗漏亲和轨迹路径，两项报错保留；补齐同一实验路径后通过。使用固定候选干净 Git 归档中的 `contrib/pisces-h01` 作为 `BASE`，在 Linux 与 bubblewrap 下执行复验包中的 `run-cgroup`。

```sh
./run-cgroup "$BASE" "$OUT" experiments.self_model.cgroup_memory_trials.CgroupMemoryTrials
python3 -B "$BASE/experiments/self_model/score_cgroup_memory.py" "$OUT/recovery.jsonl"
```

[原生样本、合成对照和资源账本](cgroup-memory-evidence)
