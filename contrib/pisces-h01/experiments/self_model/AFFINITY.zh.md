# PS-26 真实 CPU 亲和变化复验

实测线程从允许使用 5 个逻辑 CPU 缩到 1 个，再恢复为 5 个。H01 签名观察和启用内感知的 H02 自体视图均给出 `5 → 5 → 1 → 5`。第二个 5 来自尚未到期的签名样本。正常更新边界到达后，视图才引用新的实测值。

## 判定与对照

判据在 `d5fbaad` 冻结。实际采集代码和独立计分器固定为 `6153c6c5123052394a9356d0a4837ca3aa8fca62`。在原工作目录和干净 Git bundle 检出各运行了两臂，评分逐字一致。亲和变化只作用于短时试验线程。环境是 Linux，`/proc/thread-self/status` 独立读取获准 CPU 的数量。采样窗口使用夹具时钟，掩码调整和内核读数是真实操作。

| 时点 | 内核实时读数 | H01 签名样本 | 完整臂 H02 自体视图 |
| --- | ---: | ---: | ---: |
| 初始 | 5 | 5 | 5 |
| 缩小后，下一采样前 | 1 | 5 | 5 |
| 缩小后，正常采样边界 | 1 | 1 | 1 |
| 恢复后，正常采样边界 | 5 | 5 | 5 |

关闭内感知的对照仍有相同签名采样，其 H02 视图没有 CPU 亲和声明。两臂均保留单一 Journal，独立重放一致，许可数保持原值。没有当选的调节提示、动作或模型调用。冷复验额外通过了 H02 磁盘实测、未知和过期样本的原有回归。

亲和掩码记录线程可在哪些逻辑 CPU 上调度。CPU 吞吐、cgroup 算力额度及能耗继续按未知处理。本轮检验了感知更新和呈现，未测试 CPU 变化对行动选择的影响。真实模型仍为 `NOT_RUN`。 [预登记](affinity-protocol.json) · [原始轨迹与账本](affinity-evidence/)

## 复验

```sh
cd contrib/pisces-h01
export SHELLM_ENV=local PYTHONHASHSEED=0 PYTHONPATH=.:tests
export PISCES_AFFINITY_TRACE=/absolute/path/to/new-trace.jsonl
python3 tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.affinity_trials test_h02_soma
python3 -B -m experiments.self_model.score_affinity "$PISCES_AFFINITY_TRACE"
```
