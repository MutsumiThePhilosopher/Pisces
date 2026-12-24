# C-Pilot-L2：关闭已执行关注的空转，保留真实持续关切

冻结 `CONTINUITY_V2_PREREG.md`；未修改更早 `longitudinal.py`、L1 原始观察记录、C01/2 学习器、C03 reducer、C04 独立执行 gate 或正式主线。新研究模块 `pilot_continuity.py`、`longitudinal_v2.py` 在 C-Pilot 合成 host 内工作。旧 seed 7201–7205 只作 regression，新增 seed 7211–7215 做相同场景模板 fresh DEV（不是全新任务族）。

## 修复

实际当前 C02 `Case.evidence_refs` 明确作为 `world_refs`，与全部 `Opportunity.refs`（包括合法历史学习、效用反馈）分别保留。新 `Admission` 仅为 synthetic host 的调度引用 metadata；不存当前世界事实值，不授权操作，也不建立新事实库。首次关注和真正新 world ref 可以准入；相同未处理 open 关注可继续竞争，但只加入 history feedback、时钟变化、先前见过的 world refs 或改变目标动作却没有世界变化不能重开。旧 proof 不再是当前 proof 子集时保守拒绝；不把单纯历史支持当作世界证据。现有完整 C03 state/proof 与 C04 gate 仍是约束。

在进入全局 attention 前用现有 C04 `_journal_state` 和参数/成本检查对 scope/goal、当前证据、合法公开 affordance、预算、问答通道和既往 accepted semantic-effect/refusal/unknown 只读检查。无可行候选不能占用 slot。用户撤销/goal 关闭、未确认结果、已接受同 semantic target 的动作（包括 failure）均不自动重试。真正新 world evidence 加不同合法 target 可产生新 admission；获选后再核验 C04 当前权限和实际 `execute`，action ID / semantic effect key 保持不变；激活事件引用改绑定具体新 admission 版本，而不是把旧 actref 当作可重复执行许可。C04 gate 独立核验、账本记账和无重复执行规则均未被替代。局部失败继续隔离。

## 40 日矩阵实测

| continuous 指标 | regression L1 | regression L2 | fresh L1 | fresh L2 |
|---|---:|---:|---:|---:|
| 合法询问覆盖 |25/25|25/25|25/25|25/25|
| 核验实际回答 |15|15|15|15|
| 独立核验帮助 |10/15|10/15|10/15|10/15|
| care elections |234|40|232|40|
| 无 ActionResult 的 care elections |194|**0**|192|**0**|
| 其他独立活动选举 |30|41|32|38|
| 不必要询问/帮助 |0/0|0/0|0/0|0/0|
| 重复问/重复帮助 |0/0|0/0|0/0|0/0|
| 撤销后实际效果 |0|0|0|0|
| 拒绝/unknown/故意 ordinary failure |5/5/5|5/5/5|5/5/5|5/5/5|
| failure 后另 scope 正常成功 |5/5|5/5|5/5|5/5|
| 日志重建不一致 |0/135|0/135|0/135|0/135|
| 模拟工具计价单位 |27.5|27.5|27.5|27.5|

最关键目标（无结果选举比例 <=5%）在这两组同类型场景中均达到：83%→0%、83%→0%。40 次均得到实际 gate 结果；没有靠降低有效帮助或重复行动换取改善。`event_only` 组无结果选举同样从4→0、3→0；response-only 仍零自主帮助。旧 regression 的连续/事件驱动最终核验帮助仍同为10/15；fresh 连续10/15 vs 事件驱动9/15，差异来自一个日程切换时的真实已验证 draft 没有后续 event pulse，不是语言理解提升。

原 L1 其他目标延迟：大部分首次行动约52–76h；L2 两 split 的 answered_clear、direct_help、ordinary failure、declined、no_response、novel 均在到达 tick 0h 完成首次试验，而被独立活动打断的 answered_help 均延后1h、跨 JSON 重建保留真正未处理的 open concern。正常完整新目标不再被过去已完成关注挤掉。该回答后独立核验 draft 旧种子9–11h、fresh6–34h（仍受外部 mock 活动干扰），event-only 720–731h 或未处理一例。L2 每组真正 open 跨重建共5，而旧31中多数是无效重开；没有删去合理未完目标。fresh L2 共拦截425 个 terminal/accepted effect、131 个 goal_unresolved_quarantine、106 个无公开可行 offer、904 个 no_current_opportunity；旧回归分别433、134、109、916。这些是重复 pulse 的资格检查记录，不能当成同样数量的新世界学习。

## 证据、复现、限制

7/7 新单元验证通过（0.008s）：反馈/时间不重开、同效应不重试、实际新世界+新效应可以、证明撤销不被历史支持替代、权限重新检查、unknown/refusal隔离。旧 seed 已有 L1 原始结果读取为对照；新 seed 重新运行 L1 与 L2；所有 L2 新 raw 保存，原文件未覆盖。全矩阵 22.24 CPU 秒、22.28 墙钟秒、RSS 43196 KiB；零模型 API/GPU/费用或真实发信。

```sh
cd contrib/pisces-h01
python -m unittest experiments.care_loop.test_pilot_continuity -v
python -m experiments.care_loop.longitudinal_v2
```

原始：`results/longitudinal_v2/longitudinal_v2_raw.jsonl`、`longitudinal_v2_summary.json`。原 L1：`results/longitudinal/`。

结论：L-Pilot attention/终止项误重开修复 PASS（隔离合成 regression + fresh seeds）；C-Pilot 一般生活能力仍 PARTIAL。输入 `world_refs` 可信由本合成 host 从实际 typed Case 提供，未实现原生签名 world-vs-history 证据分类；生产必须让唯一 Journal/Gateway 提供并验证此语义，不能允许模型标记假 world refs。JSON 主机重建是纯研究回放，不是真实进程/数据库 crash 验证。固定任务类型、模板化 tool affordance、历史 typed labels、有限授权、不是真实生活长期观测或正式原生多域原子授予权限；这些全部保留为未验收边界。
