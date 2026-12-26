# PS-26／27 首次呈现前的 H03 重选与零调用撤回

原请求已经取得本地镜像预留。夹具在释放原镜像回执前释放真实私有 `tmpfs` 文件，将隔离进程的注入墙钟回拨两个采样间隔。Soma 常规采样恢复到有余量，H02 读取新证据，H03 移除原请求中捕获的候选。开始派送前，旧建议已经不在当选集合。原生模型响应使用固定本地替身，Broker 执行与文件读回使用真实本地路径。

| 冻结场景 | 基线 | 候选 |
| --- | --- | --- |
| 整板投影重选 | 未派送，结算未知，任务未发布 | 签名零调用撤回，原调度器重选同一任务，发布并读回 `ordinary` |
| 按读者签名投影重选 | 未派送，结算未知，任务未发布 | 签名零调用撤回，原调度器重选同一任务，发布并读回 `ordinary` |
| 重选后、派送前停止角色 | 无调用或发布，保留原预留及未知结算 | 无调用或发布，保留原预留及未知结算 |

候选在签名来源、当次读者范围及其余 H03 载体全部核验后，才把未呈现的过时采样建议交给既有 `changed_before_send` 撤回。整板投影同时核对新一代当选序列只移除了原请求所带的旧采样建议。两组原请求的呈现回执为空、调用为 0、账户为 `withdrawn`。保留原预留占用，连同后续调用共记 2 个本地许可。随后通过现有 `Cognition.opportunity` 发起一次调度，签名 `focus.arbitration` 选择同一任务。后续请求只呈现一次，成功发布一次，停止后没有再派送。未将撤回扩展为外层镜像的费用或调用证明。

冻结协议 `f140ebd`。基线 `7807fd2d0f6bdbcc4f060aeb814b3bda102f062e` 由原运行代码 `da560a0` 加冻结夹具 `23daf6b` 和调度验证夹具 `e0cc914` 构建。候选完整检出 `e0cc9145aac726a8e7589c9ae9f18d6fa34a5616`，运行修复 `0739c8d134f2939ba2e02c8e54772a47f9ca0892`。基线 1/3，候选 3/3，两侧均冷重放匹配。冷跑耗时分别 23.305 与 34.001 秒。兼容回归 13/13，覆盖原回拨、首次呈现后的 H03 重选、来源撤回和读者范围，耗时 87.707 秒。全程外部模型调用及新增费用为零。 [原始对照、签名任务轨迹及评分](clock-advisory-unsent-evidence)

本轮实验在完全隔离的固定替身下验证了恢复。外层模型结算、真实模型收益、正式部署与七天实验依各自原验收。

## 复跑

从完整检出进入 `contrib/pisces-h01`，沿用 [墙钟回拨夹具](CLOCK-ADVISORY-PRESENTATION.zh.md) 的断网 Linux 命名空间、只读源树和独占 272 MiB `tmpfs`。将 `OUT` 设为隔离环境的可写结果目录。

```sh
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/recovery.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
    experiments.self_model.storage_advisory_presentation_trials.ClockRollbackAdvisoryUnsent
python3 -B -m experiments.self_model.score_clock_advisory_unsent "$PISCES_SELF_TRACE"
```
