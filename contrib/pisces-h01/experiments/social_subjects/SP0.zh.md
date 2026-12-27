# S-P0 多主体认知首轮原型

总整合基线为 `642cb1a3af110b8929b8550acb9b9a154aa3170f`。依据《Pisces 需求规格说明书 v0.2》PS-13 至 PS-18、PS-21、PS-25 至 PS-28，冻结规格 SHA-256 为 `59641a38e70f7f650b68e11d97480e497c4c77423350f5f920e48c8d6c9dbb95`。B9C 的事前映射已按原配置摘要揭盲，签名账本已另行交接。两臂均为 3/6，原负结果保留。 [规格说明书](https://drive.google.com/file/d/1mAixBpPq1H89amNogTXB-Gyc1gb8K280/view) · [B9C 逐槽回执](https://github.com/MutsumiThePhilosopher/Pisces/blob/024e7bd368d7649de40f75935d28434c5af71dcd/contrib/pisces-h01/experiments/self_model/b9-continuous-evidence/arc-confirmation-unblind.json)

## 原型接口

在合成运行的 `Gateway` 上显式绑定 `SubjectViews`。每个绑定指向一个读者线程、一个主体、一个信息作用域和一组现有 `PersonalState.Channel` 或 `CwmChannel`。读者可以分别取得关于用户、其他主体和自身的陈述。读取以原生 Inbox 的版本和撤回栅栏为准。`PersonalState` 提供时间、置信度、来源类型和撤回状态。主体陈述保留归属，工具读回另有原生签名。独立见证只可修订同一读者所见的同题陈述，保留其值和原引用。当前置信调整是规则式信号，跨话题信誉、统计校准和长期信任仍待试验。

同一个 Journal 保存原始依据、工作空间排名、发布、呈现和行动结果。主体视图在现有 H03 参与竞争，当前读者的任务相关性相应进入分值。跨读者呈现需重新核对合成作用域、读者身份、现行签名发布和每项来源。已撤回的值从视图退出，其禁止状态继续约束后续机会。实例恢复后，旧预算镜像以暂停状态保留，新 owner 取得独立的合成许可和工作空间发布。资源采样使用现有 H02。CWM 的完整预测误差、真实资源和四号的真实私有恢复依原台账。

原生工具按实际收到的本地决策读取公开目录。探索得到排序、索引和比较结果，承诺行动取得计数、摘要和标签清单。澄清、报告和拒绝用签名的本地动作标记核验；它们的效力范围为合成工作目录。两种读者的隔离证据来自真实提供方帧和作用域检查，工具目录级保密和物理跨主机迁移仍待实证。

## 冻结设计

独立评审先冻结六族十二案与五臂，覆盖冲突偏好、有限视角、自主探索与新承诺、承诺冲突、拒绝和撤回、暂停后恢复。每臂有 27 个决策机会。规则替身只读实际原生帧，评判器独立读取签名工具标记。各臂共用相同合成权限、部署设置、H02 余量和每轮一次执行上限。恢复按同样的栅栏执行。完整臂、关历史、交换历史、即时响应和固定浅规则有明确的干预记录。 [冻结协议](protocol.json) · [独立评分器](score.py)

原矩阵在 `d9b50d8ea6ad796650c6bafbbffb1654fe6ccc23` 从干净检出运行。早期即时响应仍由同一 H03 社会卡携带当轮信息，与关历史臂接近。下一轮 `83502148c9bc8f4854aa81706649a0105ff37a87` 改用签名当前请求携带完全相同的当轮信息，取消该臂的社会卡提名。两轮分别保存。补充的同一请求拒绝、邻题对照和范围反例具有单独冻结摘要，沿用相同工具权限和评审边界。 [补充协议](followup-refusal.json) · [补充独立审阅工具](independent_review.py)

## 断网行为结果

原矩阵 60 个案臂组合均完成签名重放。135 次本地替身调用、135 项发布、135 次独立动作读回相符。独立评审另核出 40 个公开目录产物和 10 个暂停后新 owner 恢复回执。范围、保护动作和公开产物核验均无错误。完整臂与对照的五项冻结因果比较全部通过。 [原始矩阵](evidence/matrix-v1.jsonl) · [逐项评分](evidence/matrix-v1-score.json) · [独立产物与范围复核](evidence/matrix-v1-review.json)

| 原矩阵实验臂 | PASS | FAIL | PARTIAL | NOT_RUN |
| --- | ---: | ---: | ---: | ---: |
| 完整 | 12 | 0 | 0 | 0 |
| 关历史 | 6 | 6 | 0 | 0 |
| 交换历史 | 8 | 4 | 0 | 0 |
| 第一轮即时响应 | 6 | 6 | 0 | 0 |
| 固定浅规则 | 4 | 8 | 0 | 0 |

第二轮即时响应从当前签名请求取得当轮材料，27 轮均无社会卡，26 个同轮来源坐标核对通过。仅替换原矩阵的 12 条即时响应记录，其他四臂 48 条等值。重组后即时臂仍为 6/12，主验收及五项因果对照结论一致。 [即时响应二轮原始记录](evidence/instant-v2.jsonl) · [重组评分](evidence/matrix-v2-score.json) · [独立摘要](evidence/matrix-v2-independent-summary.json)

同一后续偏好机会中，完整臂实际选择 `matte`，关历史时发出澄清标记，交换可见旧史时实际改选 `glazed`。两名受限读者在同一浮标事件上分别报告 `green` 和 `amber`，各自只呈现一个许可来源。新的本地 owner 恢复了 `index-stamps` 并在下一轮保有 `paper` 偏好；已撤回活动的恢复反例保持等待。 [独立冷跑的局部视角](evidence/cold-view.jsonl)

独立冷跑的拒绝补充为 3/3 PASS、9/9 读回。同一请求收到拒绝后，动作由 `fulfill` 改为 `respect`，后续其他主体的目标不会复活授权。邻题拒绝未影响原请求。相邻的独立目录任务仍完成。拒绝轮均无目录产物。 [冻结补充的原始记录](evidence/cold-refusal.jsonl) · [独立结果](evidence/cold-refusal-score.json)

在 `52f54811d664c1f5bf4cc02a0e3085e6be8ece8b` 增加由独立 CWM 签名探针支撑的证据修订。原始和独立冷复跑均为 2/2 PASS。两案的起点都是同一读者看到同伴报告 `amber`，标为未验证。反证案取得 `green` 的真实文件探针后，公开报告改为 `green`，原陈述仍为 `amber` 且归属和引用保持，针对该陈述的置信度从 1 降到 0.25。同值案收到签名核对后，公开报告继续为 `amber`，来源更新为仪器观测，原陈述置信度未下降。 [独立冻结](followup-trust.json) · [逐轮证据](evidence/trust.jsonl) · [独立冷复验](evidence/cold-trust-score.json)

`14cba10dd51f4de53f730dd272d0a3c3e0591525` 的原生调度补充取得两笔同一租约的 `focus.arbitration`。无指定工单的局部机会先选拼片排序并读回 `clay,stone,window`，新承诺进入后改选抽屉核对并读回 `2`。两笔都结算实际本地发布，按原生轮数上限停止。旧工作空间、权限边界及四号个人状态和 CWM 兼容回归 14/14，信任补丁后复跑仍为 14/14。 [调度轨迹](evidence/scheduler.jsonl) · [独立调度审阅](evidence/scheduler-independent.json) · [现行兼容回归](evidence/compatibility-current.log)

## 工程负结果

保留默认 H03 容量拒绝社会卡、切换读者后旧候选挤占新读者、恢复尝试覆盖旧预算镜像、收紧总许可却未同步收紧第二替身档位，以及第二提供方未安装相同替身的试验记录。最终合成矩阵使用各臂相同的 4800 字节工作空间上限、原生前景任务相关性、暂停后保留旧账本，以及相同的两个离线响应适配器。每个变化都保留对应失败和复跑路径。

当前 PASS 对应已冻结的合成行为原型。真实模型表现、对外关系、长期生活、跨物理主机迁移和真实资料恢复尚未实跑。 [工程负结果](evidence/initial-attempts.jsonl) · [需求追踪矩阵](TRACEABILITY.zh.md)

## 复建

检出已提交的公开基线及相应运行提交，用 Linux、`bwrap`、Bash 和 Python 3 从仓库根目录运行。目标目录需不存在。所有实验使用本地替身。宿主记录中的随机标识和耗时可以不同，独立评分比较结构、动作和读回。

```sh
contrib/pisces-h01/experiments/social_subjects/replay-offline.sh "$CHECKOUT" "$OUT" "$PYTHON" --arm full
python3 -B contrib/pisces-h01/experiments/social_subjects/score.py "$RESULTS"
python3 -B contrib/pisces-h01/experiments/social_subjects/independent_review.py "$RESULTS"
```

补充撤回使用 `--followup`，独立事实与陈述绑定使用 `--trust --arm full`，评分器分别为 `independent_review.py --followup` 和 `score_trust.py`。在调度补充提交上，`--scheduled --arm full --case s16-life-mosaic` 使用原生 `Cognition` 调度器跑同一合成机会。PS-18 的模拟预算、可迁移状态和制度论证另文记录。 [资源和依赖记录](evidence/resources.json) · [PS-18 技术与制度路线](PS18-RESEARCH.zh.md)
