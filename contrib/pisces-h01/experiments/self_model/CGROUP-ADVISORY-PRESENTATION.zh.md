# PS-26／27 内存余量建议的首次呈现时效

沿用磁盘建议的首次呈现三组对照，将输入换成签名的 cgroup 可见余量。夹具只替换现有采样器读取的三个 cgroup 数值，保留原生签名、观察缓存与 Journal。测试工作分区的 `statvfs` 和独立 `df` 仍实测，余量始终大于磁盘告警线。内存余量从模拟零值转为正值；没有更改内核内存上限或造成实际耗尽。

| cgroup 新样本时点 | 原版 `c1c86ec` | 候选 `268c383` |
| --- | --- | --- |
| 没有替代样本 | 原建议呈现，独立读回 `low` | 原建议呈现，独立读回 `low` |
| 预留后、首次呈现前转正 | 原请求未呈现，结算为 `unknown`；未发布 | 原请求以零调用撤回；同一任务重编译，独立读回 `ordinary` |
| 首次呈现后转正 | 原请求已呈现，文件发布被阻断 | 已消费的建议保留为历史输入，独立读回 `low` |

磁盘与 cgroup 建议现在共用一个首次呈现核验。原 H03 选举始终检查样本是否新鲜。派送时先核对签名卡、受众、授权与实际携带的投影，再对尚未呈现的建议核对样本。仅样本更新时，已呈现的请求仍须通过原有权限、来源、工作空间与工具发布检查。三组分别只有一次实际文件发布和独立读回。授权指纹、原始停止条件及 Journal 重放核对均通过。评分负对照分别注入不明结算、丢失原有效果和停止后额外调用，全部拒绝。

冻结实验 `12e38ce`。最初两次基线试跑使用带模拟标志的样本，原生进程的 H01 步前采样按既有规则替换了该样本，未触及待测携带路径。保留两次原始记录。修正后的 `6392346` 仅替换本地测试采样器的字段，确保首次呈现前能核对到完整签名样本，三个时点、判据和生产基线均用于同一对照。候选 `268c383756e23599fce0b09bebea165a977a9750` 的内存与实际 tmpfs 磁盘对照各 3/3，通过同一评分器。15 项兼容回归全部通过，含既有 cgroup 选举与消融、CWM 共享输入、提供方建议及工作空间。三批墙钟分别为 31.755、30.715、120.428 秒，外部模型调用 0。 [冻结判据](cgroup-advisory-presentation-protocol.json) · [原始轨迹、评分和资源](cgroup-advisory-presentation-evidence)

冷跑需要完整 Git 检出、CPython 3.12.14、272 MiB 私有 tmpfs 和无网络命名空间。每次使用一个新结果文件。内存测试使用固定模型替身和实际本地文件读写。实际 cgroup 内存耗尽、真实模型选择和生产适配器在途取消保持待验。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PISCES_SELF_TRACE=/absolute/new-output/recovery.jsonl
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.storage_advisory_presentation_trials.CgroupAdvisoryPresentation
python3 -B -m experiments.self_model.score_storage_advisory_presentation "$PISCES_SELF_TRACE"
```
