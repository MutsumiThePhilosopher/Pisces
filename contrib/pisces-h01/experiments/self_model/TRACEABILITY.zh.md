# PS-26～28 需求追踪与证据边界

| 需求或实验 | 已验证路径 | 未覆盖或证据性质 |
| --- | --- | --- |
| PS-26 内感知 | `soma.host_readings`、`dynamics_soma.latest`、`self_model.assess`。进程、宿主、分区、授权额度、后端健康分别有来源，旧所有者的样本拒绝进入当前评估。[真实 CPU 亲和复验](AFFINITY.zh.md)验证线程掩码变化和采样缓冲。[进程地址空间复验](PROCESS-MEMORY.zh.md)验证用量、有限软上限及其估计余量 | cgroup 和实际工具进程的内存额度、能源及 CPU 吞吐待测。工作空间低内存故障恢复待验 |
| PS-26 实际决策 | `common_workspace.pool` 选举同一内部候选，`Cognition.opportunity` 只推迟可选活动。实际磁盘压力下，完整组推迟可选活动，正常采样后继续。高输出估计与最新实测冲突时，H03 仍递送有据可查的提示，调度恢复可选活动。明确任务由独立探针核对。[真实容量干预](STORAGE-PRESSURE.zh.md) · [输出量与选择](OUTPUT-COST.zh.md) · [近期用量冲突](OUTPUT-DRIFT.zh.md) | 输出量使用合成服务帧。持续低移减少一个误推迟，回升增加一个漏推迟，两组历史点估计保持不变。[C10 复验](TARGET-FEEDBACK.zh.md)中首次下轮选择的冻结阈值未通过 |
| PS-27 许可与预算 | `Controls`、`Ledger.reserve`、`Cognition.stop_reason` 负责准入。完整回执替换自主窗口的峰值预留，缺用量或用量超界保留占款。金额耗尽、槽位耗尽与人工控制有独立记录。[自主金额准入](AUTONOMY-MONEY.zh.md) · [金额预测与晚到待办](MONEY-VIEW.zh.md) · [空闲控制复验](grounded-autonomy-evidence/README.zh.md) | 自主入口仍受既有单次工作槽容量约束。新金额逻辑已完成本地原生复验，付费实验未重新启动 |
| PS-27 降级与恢复 | `self_model.recovery_lane` 在可行新任务中选择已有额度的其他后端。回执过期或被更新终态取代时，旧建议退出当前选举和派送。不能自行对账时，签名关闭关联未结算的证据，并保留人工停止优先级。原生未派送动作在失去 Relay 后收尾。同机封存恢复和 E11 暂停边界已有冷复验。[协议终态](PROVIDER-RESOURCE.zh.md) · [后端建议](PROVIDER-ADVISORY.zh.md) · [操作者对账](OPERATOR-REVIEW.zh.md) · [冷恢复](RESTART.zh.md) · [E11](OWNER-CLOCK-DELIVERY.zh.md) | 提供方帧为合成。生产故障、跨机恢复、操作者实际处理效果和长期带任务稳态尚未验收 |
| PS-28 自体延续 | Journal 同根重放、新授权代次与外部模型替换。设备挂接、可用状态、控制和归属分别记录。[桌面边界复验](DESKTOP-BOUNDARY.zh.md)验证实际 PTY 代次切换。[停机槽跨文件系统复验](STOPPED-RELOCATION.zh.md)验证档案延续及旧授权与旧观测失效 | 同机存储路径迁移通过。物理跨机、运行中迁移和生产热插拔待验 |
| PS-28 自他归因 | H02 通过现有 Broker 签名终态验证历史文件发布，同任务的下一次主认知请求获得发布计数和签名来源。普通探针及外部替换保留各自的观察来源，撤权使旧呈现失效。B9 评审可用同一原生 Journal 视图核对外部开场与首次呈现。[请求递送复验](PUBLICATION-VIEW.zh.md) · [文件发布复验](FILE-PUBLICATION.zh.md) · [网络读回归因](REAL-AUTONOMY.zh.md) · [A 来源竞态](INTAKE-A-D-PA.zh.md) · [B9 开场绑定](B9-OPENING-BINDING.zh.md) | 独立观察确认采样时的文件状态。该请求实验使用合成数据与本地固定提供方。真实模型能否利用发布回执改善判断尚未验证 |
| EX-14 | 4 个原生对照臂覆盖注入的压力和读取异常。另有三组实际私有 tmpfs 容量干预，签名读数与独立系统读回一致；只有完整组推迟可选活动，三组的明确任务均独立核对成功。[真实容量干预](STORAGE-PRESSURE.zh.md) | 磁盘干预由操作者执行。能源、真实模型与长期压力的收益统计尚未运行 |
| EX-15 | 工具派送边界撤权无副作用，后端更换隔离旧历史。四个本地身份进行 72 次工程归因比较，完整组 12 次正确关联、60 次正确拒绝，仅摘要组 32 次误归因。[冻结面板与归因矩阵](ATTRIBUTION-PANEL.zh.md) | 原生 Broker、签名观察和实际本地文件替换，网络与模型使用替身。真实模型归因、跨物理宿主迁移待验 |
| EX-20 | 先选议程、暂停和终止，检查末次许可、无重复派送，并复查冷重放。合成响应预检记录到选题、原生动作与独立文件读回。隔离 DeepSeek 待命得到 180 次真实结算，在 23 分 30 秒由 `budget` 收尾。[合成预检](REAL-AUTONOMY.zh.md) · [独立运行记录](OWNER-CLOCK-DELIVERY.zh.md) · [逐笔收尾核对](AUTONOMY-RECEIPTS.zh.md) · [B9 配对收件接续](B9-PAIRED-STANDBY.zh.md) · [B9 单案送达读回](B9-CASE-RECEIPTS.zh.md) | 两小时真实模型评分为 `PARTIAL`，正式长期自我维持和正式部署资格待验 |
| H01、H02、H03、CWM、Care、文字桌面、NI‑5 | 唯一 Journal 和工作空间经原生 Inbox/Host、桌面权限与固定 NI-5 只读审计联合验证。[后续复验](followup-evidence/README.zh.md)覆盖旧签名重复输入、桌面事件缺口及只读评分的暂停、到期和退出边界 | 正式 CWM、A–E，以及七天迁移均为 `NOT_RUN` |
| NI-5 未完成请求影子 | 固定公开 SGD 独立复跑 672 段确认、162 个封闭批次。扩充校准队列后另复跑 656 段确认、219 个封闭批次。两轮同容量精确回执分别非劣 3/3 和 2/2。现有六标签原生适配回归 10/10。[独立复验](NI5-REQUEST-OBLIGATIONS.zh.md) | 两轮历史效用分别为 0/3 和 0/2，第二轮 Brier 校准门 0/2，新领域及行动收益为 `NOT_RUN` |
