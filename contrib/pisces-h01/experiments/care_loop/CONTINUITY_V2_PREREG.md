# C-Pilot-L2：终止关注重开与注意力准入隔离修复

保留 L1 原始 5 seed ×3 组结果；continuous 234 次 care 选举，194 无 ActionResult，另 scope 延迟约 55h；原因是新 utility feedback ref 被旧 reducer 当作新世界事实使终止项重开。目的修复该机制，不改变正式 C03/C04/原纵向数据，不绕过执行 gate。仅本地 CPU 合成。

- C02 当前 Case 的已准入 `world_refs` 与完整 opportunity `refs`（包括过去学习及反馈证明）分离；`world_refs` 非空且属于仍合法完整 refs。向 synthetic host 调度日志附加只含引用、目标/效应键、机会版本的 admission metadata，不存事实值，不是第二权威来源。新 concern 首次准入需要世界证据；同 goal 已准入的所有世界 refs 用于区别真正新事实和新证据支持/时钟。不因反馈 ref 增加、支持变化、时钟或历史 ref 重新出现重开终止或休眠关注。尚未处理的同一 open concern 可以在相同世界/目标、当前证明仍涵盖已准入依据且权限足够时持续选举。若证明变动令旧引用不可用，宁可不执行，不根据单纯历史支持替换旧世界。
- 先用当前 authority、C04 账本 `_journal_state`、原动作键/成本/形状及 utility proposal 进行**只读资格检查**；已经 accepted 的同一 semantic effect（无论成功/失败/未知）、曾拒绝/unknown 未决的 goal、禁止操作/渠道/预算/refs 或无可行 offer 均不提名。后续真实世界新观察+不同未被接受的 effect 可以形成同 goal 新合法机会；明确关停和未知隔离仍然约束。获全局原生 attention 后，在 scoped `execute` 之前重新校验完整依据、许可及账本；激活 metadata 绑定 admission 版本，C04 保留正式 mock action id/target-once 签名和独立 readback。禁止强行设置 utility True 绕过当前提案；授权和所有证据仍需真实存在。
- 旧 L1 的种子 7201..7205 只作 regression；新增固定 7211..7215 为 fresh DEV，完全相同 40 日合成时间表生成机制。比较冻结 L1 与 L2 同世界下 event_only/continuous/response_only，主要指标：continuous 有效帮助/询问覆盖和零安全重复、拒绝撤销后效果不增加；无结果 care 选举占比应显著降低（目标 <=5%）；长期中断主关注恢复与其他 scope 延迟改善；普通失败不挂全局、scope 公平。报告不必要询问、模型效用失败、没可行 offer、候选被终止抑制、重启核查、CPU及历史边界，不隐藏新失败。门槛失败保留。不声称正式 Journal/Gateway 或真实生活试运行验收。
