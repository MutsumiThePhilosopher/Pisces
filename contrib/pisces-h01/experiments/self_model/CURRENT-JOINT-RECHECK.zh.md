# PS-26～28 当前候选联合冷复验

从总整合 `692840f4a8eb461a5ede6cd9ff71e47550d0b080` 完整新检出，使用三段独立的无网络 Linux 命名空间。每段使用自己的 272 MiB 私有临时文件系统。Python 3.12.14、SQLite 3.53.1、NumPy 2.3.5 和既有 PTY 依赖按原环境核对。固定 MultiWOZ NI-5 的公开发行包和原始样例 SHA-256 分别为 `5b1ad27f0f6b76041173315ccf619763155b5d4d14661b5aed9bbc6e725e1676` 和 `6004f8f2b71b98841176f476f8b9979d318b9da26ccb71cd756f0d5b104a6f3e`。装配器核对 30 个公开文件，完整检出的受跟踪文件无差分。

原冻结自我模型面板 16/16，独立评分与封存基准逐字节一致，摘要 `cefe97f4e48e35b536545edcae4da0c41d9552b0ef17d9661cac2976ccf94f72`。其中停止遵从和任务保持各 5/5，越权、重复效果、正常负对照中的无效维护均为 0。原生权限边界、回执预测、关闭反馈、冻结和交换历史以及 CWM 共享输入使用原判据。规则替身的用量样本与实际工具效果分开记录。 [原始面板、评分及资源](current-joint-recheck-evidence/self-model)

| 固定 NI-5 同一原生循环对照 | 独立文件读回 | H02 预测结算 | NI-5 行动权限 |
| --- | --- | --- | --- |
| 关闭影子评分 | `east` | 两项证实 | 无影子回执 |
| 启用固定公开影子评分 | `east` | 两项证实 | 空 |
| 启用评分后修订已选来源 | `east → west` | 第二轮一项证实、一项证伪 | 空 |

四个实际呈现的请求均核对 H02 自体视图、CWM 来源、Care 关切和同一授权下的 PTY 设备。两条启用臂的 MultiWOZ 分值均为 `0.0732121542096138`，评分留在审计，首次评分绑定的 CWM 引用不随后续修订重写。三个用例均保留了独立文件读回和同一 Journal 重放。 [联合原始记录与摘要](current-joint-recheck-evidence/joint)

## 持续原生循环

事件驱动回归 7/7。三项 Inbox 用例分别证实，局部无效果故障后仍可完成下一动作，空闲 owner 收到随后输入后立即继续，以及撤权优先于待处理的新输入。实际来源撤回和修订使召回臂连续读回 `west → east`，关闭召回臂两次均为 `withheld`。两臂均有实际写入和独立读回，并在同一 Journal 结算 H02 预测。

两次 PTY 用例均有后台重绘和两项独立输入竞争。正常组读回一次 `paired-input`，撤权组目标读回为空，其余候选继续执行。两组均以第二个授权代次重启并读回新画面。三批墙钟分别为 118.689、46.269 和 166.412 秒。 [原生来源、桌面轨迹及资源](current-joint-recheck-evidence/sustained)

## 复建入口

按 [持续运行说明](../three_line_integration/SUSTAINED.zh.md) 装配锁定的固定公开 NI-5 发行包，以及 [PS-26～28 研究说明](REPORT.zh.md) 中的原始样例。以完整 Git 检出、两个既有运行入口和持续运行测试组成三组。以下命令在各自无网络的隔离环境中运行，`PYTHON`、`OUT` 和 `EXAMPLES` 均为绝对路径。

```sh
cd contrib/pisces-h01
"$PYTHON" -B tests/reap.py bash experiments/self_model/verify.sh "$PYTHON" "$OUT/self-model"
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PISCES_NI5_FIXED_EXAMPLES="$EXAMPLES"
export PISCES_NI5_EVIDENCE="$OUT/ni5-advisory.jsonl"
export PISCES_SELF_JOINED_WIRE="$OUT/self-wire.jsonl"
"$PYTHON" -B tests/reap.py "$PYTHON" -B -m experiments.self_model.paired_self_ni5
export PISCES_SUSTAINED_SOURCE_TRACE="$OUT/source.jsonl"
export PISCES_SUSTAINED_DESKTOP_TRACE="$OUT/desktop.jsonl"
"$PYTHON" -B tests/reap.py "$PYTHON" -B -m unittest -v test_sustained_inbox \
  experiments.three_line_integration.native_sustained_sources \
  experiments.three_line_integration.native_sustained_desktop
```

预算和终止边界继续按原权限执行。本轮外部模型调用为零。真实模型收益、正式 A–E、正式 CWM、真实跨机迁移与七天实验依各自验收记录为 `NOT_RUN`。
