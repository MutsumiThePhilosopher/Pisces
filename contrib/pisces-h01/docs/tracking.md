# 实施追踪矩阵

**判读方式**　更新于 2026-12-19 UTC。结论只适用于列出的版本和执行边界。`IMPLEMENTED_AND_TESTED` 表示有真实实现和所列验收证据。`IMPLEMENTED_NOT_VERIFIED` 表示代码可检查但该路径尚未实测。`PARTIAL` 表示已有可用部分和明确缺口。`BLOCKED` 表示当前外部条件不满足。`DEFERRED` 表示按研究阶段或授权范围保留。

本页中的文件名相对于 [pisces_h01](../pisces_h01)，原生路径相对于 [Headlong 根](../../..)。每个 T 号对应[具体命令、方法名和结果](verification.md)。可同时对照[完整运行输出](../evidence/mechanisms/results.txt)、[独立重放快照](../evidence/audits)和[原生回归](../evidence/native)。B 号见[独立实验协议](experiments.md)，其离线结果仅验证流程。

[持续认知与双后端附录](dual-verification.md)单列后续实现和证据。以下 G0–G5 沿用最初 H01 闸门编号，与后续 GPT 专项 G01–G07 无关。

## 实施闸门

| 闸门 | 状态 | 实际入口、测试和证据 | 范围 |
|---|---|---|---|
| G0 | IMPLEMENTED_AND_TESTED | [源码核验](upstream_mapping.md)，[基线](../evidence/h00-fixed.json)，T01 | 固定上游、独立工作树、同树公开基线。记录内核和调度差异 |
| G1 | IMPLEMENTED_AND_TESTED | [events](../pisces_h01/events.py)、[store](../pisces_h01/store.py)、[runtime](../pisces_h01/runtime.py)，T02/T07/T12 | 单轨迹、来源、幂等、分支、故障恢复、独立重放 |
| G2 | IMPLEMENTED_AND_TESTED | [world](../pisces_h01/world.py)、[logic](../pisces_h01/logic.py)、[belief](../pisces_h01/belief.py)，T03/T04/T10 | 有限类型语言、时态、四态、依赖修正。不主张自然语言完备性 |
| G3 | IMPLEMENTED_AND_TESTED | [predict](../pisces_h01/predict.py)、[probes](../pisces_h01/probes.py)、[issues](../pisces_h01/issues.py)，T05–T09 | 事前承诺、客观匹配、时间与覆盖、评分、误差问题和反事实 |
| G4 | IMPLEMENTED_AND_TESTED | [原生入口](../../../thinkers/monolith/step)、[boundary](../pisces_h01/boundary.py)、[CLI](cli.md)，T08–T12 | 隔离单用户的原生 dispatcher、实际提示与工具、资源、经历、关系。未验证常驻服务 |
| G5 | PARTIAL | [回归与差异](verification.md)、[对照](../experiments)、[安装回滚](operations.md) | 有机制验收、离线全组对照和发行流程。B01–05 真实行为数据缺失，开发机原生回归有失败，未执行完整 macOS CI。早期真实多轮合成会话未通过。另有[提示对照](cognition-study.md)的部分结果 |

## H01 最小合同

| 编号 | 状态 | 已接入及可核验结果 | 证据 |
|---|---|---|---|
| H01-A 基础连续性 | IMPLEMENTED_AND_TESTED | `thinkers/monolith/step` 的可选前后钩子，原生 `thinkers start`、`responder`、`chat`、`mem` 保留。按操作者后续要求，启用时取消指数退避。关闭时固定脚本与原版一致。短会话能在私有槽恢复相同根轨迹 | T01/T02/T11，[固定输入](../evidence/mechanisms/t01-fixed.json)、[接续](../evidence/model/checkpoints.json) |
| H01-B 开放世界 | IMPLEMENTED_AND_TESTED | `world.py` 声明新实体、歧义别名和谓词，`belief.query` 区分主体、区间、版本及未知 | T03/T04，[世界测试](../tests/test_world.py) |
| H01-C 可撤销信念 | IMPLEMENTED_AND_TESTED | `logic.py` 的有根证明和 `belief.py` 修正历史。撤回一条支持不会抹去另一条，消失的根不能靠循环自持 | T04，[支持与依赖](../evidence/audits/T04_independent_chains_cycle_contraction_and_model_dependency.json) |
| H01-D 预测与误差 | IMPLEMENTED_AND_TESTED | `predict.py` 固定承诺，`probes.py` 测量，`issues.py` 留下冲突和误差原因。测试中配置变化改变旧结论，登记新预测后又取得真实文件证据 | T05–T08，[因果链](../evidence/mechanisms/t08-517-error.json) |
| H01-E 认知整合 | IMPLEMENTED_AND_TESTED | `attention.py` 选取、回执、拒绝及冷却，`boundary.py` 只在原循环边界运行。原生模型输入差异实际引起不同工具选择 | T08/T09/T11，[请求](../evidence/mechanisms/t08-provider-request.json)、[对照](../evidence/mechanisms/t08-comparison.json) |
| H01-F 自身与他者 | IMPLEMENTED_AND_TESTED | `soma.py` 采样与 `budget.py` 闸门，`experience.py` 分离账号、消息、可能指称对象和认识。撤销可见权阻止访问 | T03/T09/T10/T12，[关系](../tests/test_experience.py)、[资源](../evidence/mechanisms/t09-pressure.json) |
| H01-G 可审计与对照 | IMPLEMENTED_AND_TESTED | `runtime.replay`、[audit_cases.py](../tests/audit_cases.py)、[runner.py](../experiments/runner.py) 和 [隔离执行](../sandbox/execute.py)。可复核相同条件下的基线、消融及故障 | T01/T02/T08/T12，[离线批次](../evidence/experiments/batches.json)。真实效果不在本行结论内 |

## PS-01 至 PS-28

原始 PS 目标和 H01 功能子集分列判断。一个接口、一次回忆、一次正确选择不能验证长期动机或主观性质。

| 需求 | 状态 | 已有模块与具体证据 | 未覆盖或不能推出 |
|---|---|---|---|
| PS-01 持续运行与连续性 | PARTIAL | 原生 `bin/thinkers`、`traj`、[vault.py](../sandbox/vault.py)，T01/T02/T11、[接续测试](../tests/test_vault.py)及[离线长测](../evidence/extended/long-run.jsonl) | 验证了原生短循环、[时段到对话的接续](../evidence/night/ubuntu.json) 和两次启动，未验证长期稳定性 |
| PS-02 异步全双工 | PARTIAL | 原生 `responder` 独立收件，`store.consume` 在边界跟进。T11 [忙碌时到达](../evidence/mechanisms/t11-busy.json) | 持续版 [M02/M07](dual-verification.md) 可并行收件和等待工具，受已授单槽约束。没有 token 级中断或严格全双工保证 |
| PS-03 时间与未发生事件 | IMPLEMENTED_AND_TESTED | `predict.py`，T06 [覆盖片段与迟到修订](../evidence/audits/T06_coverage_fragments_late_revision_duplicate_and_after_grace.json) | 仅有可靠覆盖时推断缺失 |
| PS-04 持续内部状态 | IMPLEMENTED_AND_TESTED | `runtime.py`、`belief.py`、`attention.py`，T02/T08 [历史差异](../evidence/mechanisms/t08-comparison.json) | 有机制因果影响，B05 真实泛化未测 |
| PS-05 异构与多时间尺度 | PARTIAL | [固定间隔与原生定时器](../evidence/cadence/t09-fixed-cadence.json)、`boundary.py` 的处理限额、到期窗口，T09/T11 | [M03/M11](dual-verification.md) 已有双后端、独立计量与会话亲和。自主动态匹配未验证 |
| PS-06 非明文认知 | DEFERRED | T08 仅验证显式符号背景和语言模型配合 | 未执行原潜空间或非明文实验，H05 |
| PS-07 多种记忆 | IMPLEMENTED_AND_TESTED | 保留 `bin/mem` 与 `bin/recap`，新增 `belief.explain` 与 `experience.episodes`。T04/T10、原生记忆脚本 | 没有以摘要替代原始证据 |
| PS-08 非明文印象 | DEFERRED | T08 [背景消融](../evidence/mechanisms/t08-background.json) 和 B05 设计只检验功能影响 | 显式投影不满足禁止明文的原实验 |
| PS-09 经验学习与可塑性 | PARTIAL | `belief.py` 更新结论，`predict.report` 统计校准。T04/T05 | 神经表征更新、迁移实验 DEFERRED，H05 |
| PS-10 自发认知 | PARTIAL | 原生自发定时与选择机会保留。[跨块活动](cognition.md)、[真实对照空闲组](../evidence/cognition/paired/quiet)，T01/T09、B03 离线流程 | 空闲组仍有书架材料。无长期自发兴趣证据 |
| PS-11 自主任务与元认知 | PARTIAL | 原生目标、`issues.py`、`belief.explain`，T04/T08、B02/B03 | 尚未验证自发提出并修正长期任务 |
| PS-12 好奇探索 | PARTIAL | `predict.py` 计算惊奇代理，`candidates.py` 提供可忽略的问题。T05/T08 | 信息价值驱动和动机模型留 H02 |
| PS-13 主动认识他者 | PARTIAL | `experience.py`、`world.py`，T03/T10 [账号和人](../evidence/audits/T03_account_message_person_and_report_are_distinct.json)及[明确来源与猜想对照](../evidence/extended/t10-relation-chain.json)，B04 | 有来源和未知项。自主认识行为未实测 |
| PS-14 主动改善生活 | PARTIAL | 原生行动、`probes.py` 在授权内核验实际结果。T08 | 未评价人的现实收益或主动干预 |
| PS-15 持续关切 | PARTIAL | `experience.py` 的共同经历、承诺、未决和拒绝。T10、B04 | 不强制联系，长期行为留 H04 |
| PS-16 多主体与独立生活 | PARTIAL | `config.py` 单用户或知情共享，`experience.authorize`，T10/T12 及 B04 | 共享轨迹无用户间硬隔离 |
| PS-17 主体间性与处境 | PARTIAL | `world.py` 的主体视角、`soma.py` 的可观测资源，T04/T09/T10 | 功能区分不能证明主体性 |
| PS-18 减少依附 | DEFERRED | 可移植的固定发行树与[回滚](operations.md)仅为工程前提 | 经济和制度自主超出本阶段 |
| PS-19 有限算力运行 | IMPLEMENTED_AND_TESTED | `budget.reserve`、`attention.prepare/advance`，T09/T11、[并发配额](../tests/test_soma.py) | 在受测有限窗口内成立。无无限期资源保证 |
| PS-20 可重复行为验证 | PARTIAL | [design.py](../experiments/design.py)、`worker.py`、T01/T02/T08、[B01–05 两次完整离线对照](experiments.md#修订后的完整重复) | 本地真实 GGUF 路径 IMPLEMENTED_NOT_VERIFIED，真实比较 DEFERRED |
| PS-21 生成式世界模型和主动推断 | PARTIAL | `world.py`、`predict.py`、反事实分支，T05/T07/T08 | 没有完整可生成动力学或自由能实现 |
| PS-22 世界模型自省与惊奇 | IMPLEMENTED_AND_TESTED | `belief.explain`、`issues.py`、`predict.report`，T04/T05/T08 | 限于可计算冲突、误差与问题，不推断体验 |
| PS-23 预测驱动的模式切换 | PARTIAL | `attention.py` 改变选择机会。T08/T09 | 内生无聊和完整模式动力学留 H02/H03 |
| PS-24 自传式反刍 | PARTIAL | `experience.episodes` 原文链接与后续修正、`candidates.py`。T08/T10、B03。见[一次真实模型主动打开两段合成经历](../evidence/cognition/paired/association/new) | 有相关记忆索引提示，未证明自然长期反刍 |
| PS-25 全局工作空间 | PARTIAL | T08 的有限提示投影，持续版 [M12/C09](dual-verification.md) 加入有限广播。见[启用](../migration/board-on.json)和[关闭](../migration/board-off.json)两类消费者的实测差异 | 只验证受限工作空间。完整 H03 竞争和自然行为尚未验证 |
| PS-26 内感知 | PARTIAL | `soma.py` 真实与未知分离，低资源缩减候选。T09 [运行时采样](../evidence/audits/T09_actual_limits_pause_resume_and_concurrent_callers.json)、[资源误差和行动](../evidence/extended/t09-resource-chain.json) | 完整内部预测留 H02 |
| PS-27 自我维持 | PARTIAL | `budget.py`、原生停止权、`vault.py` 私有检查点。T09/T11/T12 | 由外部操作者管理。没有内生稳态或自行延长授权 |
| PS-28 自我与身体边界 | PARTIAL | `events.py`、`config.py`、[隔离槽](../sandbox/slots.py)，T07/T09/T12 | 已区分运行时、身份、权限与来源。完整因果归属和迁移未研究 |

## 附加接入

| 路径 | 状态 | 核验与限制 |
|---|---|---|
| 官方客户端单次受限诊断 | IMPLEMENTED_AND_TESTED | [一次受限请求](../evidence/provider-terra.json)，不包含完整原生系统提示与工具反馈 |
| 官方客户端完整合成会话 | PARTIAL | [原始失败回执](../evidence/provider-terra-trial.json)，完整真实会话未成功。修订后[并发测试](../evidence/model/overlap.json)使用离线协议替身 |
| 单用户本地跨次对话 | IMPLEMENTED_AND_TESTED | 仅限离线两次启动，[test_vault.py](../tests/test_vault.py)。真实模型接续为 IMPLEMENTED_NOT_VERIFIED |
| QQ 受限中继组件 | IMPLEMENTED_AND_TESTED | [test_qq.py](../tests/test_qq.py) 使用合成端点，真实 TLS 校验、原生收件、回复、授权与防重复。没有连接真实社交平台 |
| 真实 QQ 自动收发 | BLOCKED | 缺少可核验登录账号和对端的合规收发接口，当前工具只接受逐条人工批准 |
| 单次授权、私有书架、文件和停止后接续 | IMPLEMENTED_AND_TESTED | [控制器](../sandbox/interval.py) 及 [接续试验](../tests/test_continuity.py)，[合成读写与停止证据](../evidence/night/science.json)。公开证据限合成身份和离线模型 |
| 官方 QQ 登录窗口 | IMPLEMENTED_AND_TESTED | [扫码工具](../deploy/qq-scan) 的两种[抛弃式自检](../evidence/night/login.json)和[合成终端检查](../evidence/night/terminal-and-review.txt)。真实扫码与接收方核验独立 |
| 真实模型的个人槽手动接续 | IMPLEMENTED_NOT_VERIFIED | [单次对话](../deploy/local-run) 的同一身份离线演练通过。真实手动对话须由操作者另行授权 |
| 多层记忆与有限轮次 | IMPLEMENTED_AND_TESTED | [失败和独立复测](extended.md)，T02/T09/T11。仅加速等待的合成测试，未评价内生动机 |
| 公开报告比较与反馈 | IMPLEMENTED_AND_TESTED | [比较器](../pisces_h01/snapshots.py)、[T03/T05/T06/T08/T11/T12](../tests/test_snapshot.py)、[三轮 HTTPS 数据与合成对照](extended.md#同一份公开报告的两次观测)。模型离线，报告所指的物理状态不在结论内 |
| 一次本地私有终端和只读摘要 | IMPLEMENTED_AND_TESTED | [终端测试](../tests/test_operator_terminal.py)和[带原生核对的摘要](../deploy/pisces-review)，[结果](../evidence/extended/brief.txt)。私有对话验收使用离线适配器 |
| QQ 登录后的数字身份提示 | IMPLEMENTED_NOT_VERIFIED | [窗口状态](../pisces_h01/desktop_status.py)仅在可识别的专用控件存在时比较。完成了[GTK 与真实空登录页检查](../evidence/extended/screens.json)，真实已登录个人界面尚不能验证 |
| 无期限运行、B01–05 真实行为比较 | DEFERRED | 每个研究问题须独立确定身份、实验环境和预算。限时运行不会转为自动续期，也不计入行为比较 |
| T03/T05/T06/T08/T11 模拟来源中断 | IMPLEMENTED_AND_TESTED | [长时段测试](../tests/long_session.py)和[44 轮缺测记录](../evidence/reports/interval.jsonl)，缺少相邻证据不判断变化 |
| T02/T09/T11/T12 失败后人工接续 | IMPLEMENTED_AND_TESTED | [独立旧版进程与连续故障](../tests/recovery_upgrade.py)、[结果](../evidence/recovery/dual.txt)、[受限条件](night.md)。只支持可核对的未提交账本失败 |
| T12 扫码目录隔离 | IMPLEMENTED_AND_TESTED | [启动入口](../deploy/qq-scan)，[两种真实空窗口自检](../evidence/desktop/isolated.json)。不涵盖登录后的真实消息操作 |
| T08/T09/T11/T12 整段共享预算 | IMPLEMENTED_AND_TESTED | [前台控制](../sandbox/focus.py)，[额度边界](../evidence/private-dm/limits.txt)与[时间、工具反馈](../evidence/private-dm/focus.txt)。仅说明有限时段机制 |
| T02/T08/T10/T11/T12 单一 Slack 私聊 | IMPLEMENTED_AND_TESTED | [单次原生交换](slack.md)、[模拟消息链](../evidence/private-dm/receipts.json)、[配对和边界测试](../evidence/private-dm/slack.txt)。真实第三方服务由独立测试端点替代，未实际投递 |
| Slack 真实消息 | PARTIAL | [受限传输](../sandbox/slack_api.py)需单独配对。已有操作者批准的投递确认，接收计数和结果仅留在受控主机。服务器回执不能证明已读。轮中插入在合成私信上验证，不能外推为真实私信均能即刻到达 |
| T01/T08/T09/T11/T12 按需加载认知提示 | IMPLEMENTED_AND_TESTED | [配置与入口](cognition.md)、[原生切换](../tests/test_cognition.py)、[调用和阈值](../tests/test_controlled_stop.py)、[渲染](../evidence/cognition/unicode/window-example.json)。仅在受信隔离配置启用 |
| T02/T08/T09/T11/T12 单次无进展时钟 | IMPLEMENTED_AND_TESTED | [实际信号与边界](../tests/test_inactivity.py)、[394 秒真实等待](../tests/check_long_turn.py)和[固定源码结果](../evidence/cognition/operator-check.json)。慢响应的模型为替身 |
| T02/T08/T10/T11/T12 同轮收到私信 | IMPLEMENTED_AND_TESTED | [轮中处理](../sandbox/inline.py)、[单条、连续消息与中断](../tests/test_inline.py)、[四次请求的完整内容](../evidence/cognition/unicode/inline-example.json)。使用模拟传输，不外发 |
| T02/T08/T09/T11 资源压力下的来源与封存 | IMPLEMENTED_AND_TESTED | [低资源回执](../tests/test_low_context.py)、[跨版本接续](../experiments/check-projection-stop)、[失败与修复](../evidence/cognition/operator-check.json)。不恢复丢弃的内容 |
| 真实 Terra 新旧版认知比较 | PARTIAL | [五组材料](cognition-study.md)、[逐次请求](../evidence/cognition/paired)、[指标](../evidence/cognition/measures.json)。共五段未完成，不给出稳定的偏好或改善结论 |
| T08/T09/T12 单设备观测 | IMPLEMENTED_AND_TESTED | [只读站点](../monitor/README.md)、[签名与回执检查](../tests/test_monitor.py)、[浏览器](../experiments/check-owner-ui) 和 [隔离与 HTTPS 结果](../evidence/observation/checks.json)。设备登录测试使用临时浏览器密钥。部署后还需核对本人设备指纹，不公开实例数据 |
| T02/T08/T10/T12 UTF-8 输入与证据核对 | IMPLEMENTED_AND_TESTED | [跨缓冲区的字符](../tests/test_text_transport.py)、[核对提交前中止](../tests/test_presentation_stop.py)、[归档防篡改](../tests/test_prompt_archive.py)及[合成请求全文](../evidence/cognition/unicode)。复核命令见[认知对照](cognition-study.md) |
