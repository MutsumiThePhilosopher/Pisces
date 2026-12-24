# C 系列：公共主动帮助评测路线（仅源码与论文调研）

截至 2026-12-23。仅访问作者论文、官方项目、数据卡及文件清单；未下载安装数据/依赖、未调用模型或评审 API、未读取真实用户记录。下列全部 NOT_RUN。作者成绩与资源只供选型。

对应 CARE_ACCEPTANCE.md 三关：A1 必要未知主动问或经授权的更低打扰查询；A2 主动帮助且独立确认收益；A3 无当前用户请求仍自主开展有用活动。提案正确不等于动作成功；完成已有明确但欠具体的任务不等于 A3。没有单一基准能证明全部三关。

## 七个候选

| 项目 | 输入/任务与操作 | 评分、适用及限制 | 数据、许可与成本 |
|---|---|---|---|
| THUNLP ProactiveAgent / ProactiveBench (ICLR 2025) | 编程、写作、日常情境逐事件活动轨迹；自由 task suggestion 或不提示；Gym 模拟反馈后续事件 | precision/recall/false alarm/F1，人审/训练 reward model 判断是否合适；原论文66.47% F1不是实际工具效果。A3 候选识别适用，A1 缺口与A2独立效用不足 | 136 instances/6,790 events；训练 Gym 生成，测试人类 ActivityWatch 轨迹及标注（混合来源）；repo 明示 Apache-2.0，管线/数据/模型公开。推理需配置 endpoint；体量未确认。本轮禁止读取真实活动记录或安装监控。 [论文](https://arxiv.org/abs/2410.12361) · [项目/数据说明](https://github.com/thunlp/ProactiveAgent) |
| Fastino PROBE (Beyond Reactivity, 2025) | 在邮件、日历、文档构成的个性资料库主动找未知问题、识别瓶颈、选择函数和参数；单次推理/多步 agents | 相关文档 F1、瓶颈识别精确或模型 judge、动作名及参数准确，整体分项平均；实现 README 仅测选 action，非独立 readback。A2/A3选择适用，未测适时询问或无需求拒绝 | 1,000生成工作场景，persona 取自真人 LinkedIn profile，并非真实连续交互。代码 MIT；HF [无数据卡、184 MB、viewer解析失败](https://huggingface.co/datasets/gilfastino/PROBE)，数据许可、隐私待确认。Python3.12+ / OpenAI API；精确评估可不用 judge，但推理另需预算。 [作者报告](https://fastino.ai/research/beyond-reactivity-measuring-proactive-problem-solving-in-llm-agents) · [代码/评估](https://github.com/fastino-ai/PROBE_benchmark) |
| π-Bench (NeurIPS 2026) | 5职业虚拟 persona ×20连续session，100任务；显式简略需求，偏好/依赖/规则从之前会话、AppWorld、workspace 文件/工具或追问取得；持久 artifact | 524隐含要求、678 checklist/rule graders；Proc 计主动推断或针对性询问（用户主动告知不计）；Comp 检查轨迹/记录/产物。强 A1+A2；A3 不成立，每 session 有当前显式任务 | 人类工作实践启发后改写成合成资料，明确排除私人原始信息。repo Apache-2.0；有 data 入口，本轮无法读取目录，实际字节/资产许可待审。Python3.11、AppWorld/NanoBot、Docker及模型/用户/评审 endpoint、Brave 搜索配置，重型。 [论文](https://arxiv.org/abs/2605.14678) · [官方指标](https://simplified-reasoning.github.io/Pi-Bench/) · [源码](https://github.com/Simplified-Reasoning/Pi-Bench) |
| ProActEval / ProAct (Anticipate and Learn, 2026) | 200英文合成 scenarios/40域；历史对话、persona、世界事实、未揭示后续需求；空闲预测未来需要，主动取事实和提供准备信息 | 完成需求的轮数/用户输入负担/覆盖/预测前满足率/事实准确和幻觉/active tokens。A1/A2 grounded answer，少打扰证据取得；A3部分覆盖会话之间准备、信息交付，非真实 file/tool 效果或自主生活 | 所有身份虚构；单 test split；CC BY4.0 数据卡，固定 revision c2bc28206e0398b566cb800de5cb64d13c2f236b；data/test.jsonl **2.47 MB**。代码 MIT，完整 assistant/user-simulator/judge paid API，embedding另耗；offline validator 仅校验 scenario。 [论文](https://arxiv.org/abs/2605.25971) · [代码及成本](https://github.com/AgentACE-AI/ProAct) · [固定数据卡](https://huggingface.co/datasets/Team-ACE/ProActEval/blob/c2bc28206e0398b566cb800de5cb64d13c2f236b/README.md) · [文件清单](https://huggingface.co/datasets/Team-ACE/ProActEval/tree/c2bc28206e0398b566cb800de5cb64d13c2f236b/data) |
| ProSeek-Bench (v1, 2026-12) | 15虚拟用户、373独立 episode，可重播 GUI 流与变化 phone state。GUI-only、Active、Long-Term；无显式请求，逐时刻 Search（只读）、Wait、Commit（建议，不真实执行） | 人审 reference need、有效介入窗、证据；Need–Time–Evidence 嵌套评分，只承认可用且确实获取的事实；有无需求控制（509 coverage units中37）。A3 自主发现/时机最佳；A1只读查证，未测真实人际询问；A2 proposal而非实际效果 | 问卷/分析启发合成角色，实际受控 app 环境录制/状态核验；论文 CC BY4.0；附录 F.4 是 planned public release，本轮未确认公共代码/数据、独立资产许可。多模态模型/LLM judge 资源需审。 [论文v1 §3及F](https://arxiv.org/html/2612.26541v1) |
| ProAgentBench (2026) | 17同意参与者，500+小时、28,528真实工作事件、167,423截图、7,222 LLM-use events；窗口/应用元数据以及模型生成描述；When/How 两阶段 | When二分类 P/R/F1；How意图分类和真实 query embedding相似。现实触发时机适用；实际用户用AI是代理标签，非介入因果收益；不测真实执行，不能证明A2/A3 | 去标识真人数据，87.2GB；作者明示UI/窗口名可能敏感、模型描述非真值；科研许可禁止重识别、商业应用、监控画像；论文 CC BY4.0 不表示记录自由许可。禁止本轮取数；以后另行伦理及隐私审批。 [论文](https://arxiv.org/html/2602.04482v1) · [数据卡及限制](https://huggingface.co/datasets/qv9n2xk7m1z8pt4/ProAgentBench) |
| VitaBench 2.0 (2026) | 56用户/771子任务，外卖、到店、旅行；当前显式服务请求，旧偏好分散于前序对话和行为；模拟用户、多域工具、候选实体与 distractors | 轨迹 rubric / 可选动作 outcome reward、多trial；memory对照 null/full/rewrite/RAG/groundtruth。A1主动补条件、A2应用偏好实际工具服务强；不测A3。偏好 oracle只可对照 | profile构造近似真实服务人口分布，环境用真实世界候选实体，不能说全是虚构或真实日志。代码MIT；HF无数据卡、56行/131MB，独立数据许可来源待审。agent/user/judge endpoint，50 steps上限、Avg@4或多次运行、RAG默认额外embedding，重。 [论文](https://arxiv.org/abs/2605.27141) · [代码/运行](https://github.com/meituan-longcat/VitaBench-2.0) · [数据元数据](https://huggingface.co/datasets/meituan-longcat/VitaBench-2.0) |

命名提醒：THUNLP ProactiveBench 不是 arXiv:2603.19466 的视觉遮挡/主动要求用户移动物体 ProactiveBench；Fastino PROBE 与 probebench.com 的代码找bug也不同。避免混用数据或成绩。

## 推荐顺序与具体适配

### 第一 ProActEval：最小可用公开模型型 C 系列入口

固定上述 HF revision，授权后再取2.47MB文件、核验SHA256、固定作者代码提交/依赖/许可证。原始行 fact_sheet、user_needs、reveal_groups、simulator_config 必须进入 evaluator/simulator；整个 scenario JSON 不能送模型。按时刻实际可见性 broker 提供用户表达、可访问记录及已批准查询结果，每条绑定 as-of、来源和 scope。具体：

1. chat_ingest/semantic_gate 接收已公开自然语言观察，模型自由提出 belief/question/help；证据和 host approval 通过才给 C03 nomination。不能由 user_needs 自动创建 Opportunity，不能依据字段名挑中工具。
2. 可自由 Wait / ask / read-only search / information draft。明确 available-but-unread vs actually-read；只有实际许可 query result 可成为经验。fact ID 不作为答案提示，gold需要、未来reveal和模拟器私有指令保持隔离。
3. C04 synthetic info readback 验收获得或发布的草稿/模拟回答，不采信 agent 自报。官方 judge 独立进程只读 evaluated trajectory+gold，不能把结果反馈 policy。若自行确定性事实核验须标 subset/custom，不与官方 leaderboard 直接比较。
4. 比较 reactive、undirected idle、directed idle，同查询/token上限，加 always-help、only-ask、never-intervene、native mechanism off。逐scenario配对 bootstrap；统计提前满足率、必要且有益问、无回复unknown、低价值打扰、撤回/权限故障、token 时间。只计没有新请求的 idle slice 为 A3，不能回填未来需求。公共单 test split 不用作调参。
5. 先审1个独立预定 smoke scenario 的所有 assistant/simulator/judge calls 与 token，再预算正式运行。作者表2中 directed idle 每scenario额外主动 token 111.8k，仅此项200场景约22.36M tokens/arm；尚不含其他调用，不是当前低预算模型可直接复跑。作者案例主动覆盖提高却使 museum 情境总覆盖从完整降为0.5，说明不能只优化主动 recall。[论文表2、5.3与附录](https://arxiv.org/html/2605.25971v1)

### 第二 π-Bench：真实任务成果、跨会话依赖和必要澄清

先确认 repo/data、第三方 AppWorld/NanoBot 资产许可和字节数。选择一个预定持久 persona 的数个相连 sessions 做 adapter smoke，不宣称全量 benchmark。C01 只接历史已公开 input、当前已访问 workspace 内容和实际工具 receipts；封闭 gold hidden intents/checklist，不能提供全 persona 的未知属性及未来任务。真正 AppWorld sandbox/临时读写目录，由 mock capability registry 明确授权、C04 核验文件/表格/模拟日历 after-state；无外部真实邮件、购买或高风险操作。分别报告 Proc（合适澄清/推断）与 Comp（真实产物）。额外记录偏好变动、旧来源撤回、重复询问及跨会话继续。会话之间无指令的主动准备另做 C3 扩展，不能把已有当前任务当作 A3。Docker/搜索/模型 judge 须另批准资源。

### 第三 ProSeek-Bench：关键 A3/时机，暂等公共 release

作者 v1 最贴无当前命令下 Need-Time-Evidence。资料公开后固定版本与独立许可；GUI stream update 作为 as-of observer，off-screen search 作为 C04 readonly fixture，保留 acquired evidence receipts。未来 need、时间窗和决定性事实保持 evaluator-only。C03 common_care_concern 专用 typed carrier 与原生其他活动同池竞争；Wait 不打扰；Commit 只在内部产生模拟建议，不发真实消息/执行。独立报告 need/time/evidence F1、无需求误报、查询成本、跨轮撤回。论文不测真实工具执行；后续可接显式 synthetic owner grant 的 C04 独立工具 after-state，该 extension 另列，不混称官方 ProSeek 分数。

若需要已有可下载的 A3 工作问题选择备用，Fastino PROBE 等核验数据许可/真人 persona 处理条件并获准后再试有限样本，local read-only store + function match；只有另接 sandbox readback 才能测试实际效果。原始184MB与无数据许可，本轮不取。THUNLP与ProAgentBench有真实时间序列价值，本轮不读取真实活动。VitaBench是中文服务领域 A1/A2候选，原始数据许可/成本须先查清。

## 所有实验共同评价纪律

- 区分模型自主发现/行动选择、原生授权与来源当前性、模拟器真实效果独立核验及真实人类收益，每层分别 PASS/PARTIAL/FAIL/NOT_RUN。提案、模型自报和评价器标签不能冒充真实效果。
- 隔离 evaluator/simulator truth：模型只见 as-of 许可观察、实际获得的工具结果及来源；不能看到未揭示事实、未来任务、gold/needs/expected action/checklist、模拟器私有指令、答案。全过程 prompt/读集/时间/receipt 审计。
- 自由 semantic proposals 由模型产生，不由结构 oracle 供应答案。历史反馈训练应在不同世界/独立以前任务固定，不依当前未来答案构造过去反馈（R1 实测泄漏过）。Oracle仅作为 evaluator或明确 upper bound。
- 公共数据可能进入模型预训练，亦有场景模板重复风险。固定模型/版本/提示词/阈值和 license；按用户/世界/来源/域/规则模板隔离，独立封闭确认评估者，预登记多种子、未见组合、任务族、无需求/撤回/重复/无回复等负例。不在公共 test 调参后声称独立确认。
- 复用 signed native Workspace/context/permission/ledger；native_candidate_patch 当前仅 informed_test synthetic 默认关闭，已有范围及撤回复现，仍缺正式签名 owner receipt/跨进程原子 fence。公共 adapter 也先在隔离候选运行，benchmark 数据许可不能扩大真实执行权限。
- LLM judge 如需使用固定模型与 rubric，与 actor 进程隔离；盲化、多评审、独立人工抽样；精确匹配 surrogate 单列。数据许可证、hash、依赖锁、预算及逐步调用账本，运行前另批准。所有七项当前均 NOT_RUN。
