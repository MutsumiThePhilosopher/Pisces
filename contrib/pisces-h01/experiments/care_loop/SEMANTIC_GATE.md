# C 系列自由语义候选边界（隔离）

基线 maintenance/checked-handoff@3ec8497a52c09b352f122e67949d5ef7a7fe7b59。状态：**能构造约束输入、验证候选并拒绝旧授权，尚未真正调用语义模型**。本轮不读取真实聊天档案、不使用 GPU/API/网络/新增费用、不部署、不修改正式身份。

## 用法与权限边界

semantic_gate.py 提供一个未来本地语义模型（或另行获准的提供者）可以使用的狭窄接口。宿主需先经 chat_ingest.admit 建立已核对的本人档案范围，并单独选择本次语义调用的数据字段及允许引用。不能从旧聊天中的授权文字直接形成现实授权。

```python
from experiments.care_loop.semantic_gate import (
    prepare_chat_request, generate
)

def refresh():
    # load_current_admission 与 current_reviewed_extracts 由可信宿主实现。
    # 只使用目前被授权并在此刻可见的档案和人工/宿主审核结果。
    return prepare_chat_request(
        load_current_admission(), current_reviewed_extracts(),
        as_of=current_utc_timestamp(),
        source_refs=explicitly_selected_message_refs,
        belief_fields=explicitly_disclosed_nonsensitive_fields,
        proposal_fields=explicitly_permitted_nonsensitive_field_names,
    )

prepared = refresh()
results = generate(prepared, fake_local_generator, refresh=refresh)
```

fake_local_generator 在测试中只接收一个不可变 JSON 字符串，产生测试夹具响应。它不接收 Admitted/Grant、当前权限、模型 API 凭证、宿主源码/隐藏评价器、未选中语料、原始 review-only 文本、原始发言人/会话/身份 ID。此 Python 约定不构成 OS 安全边界；真实回调必须在隔离进程或远端独立权限控制中运行，不能通过调用方闭包、继承环境、文件系统等取得私有信息。外部模型调用和数据外发必须另行明确批准。

### 两种不自动混合的来源模式

- **chat 模式**：复用真正的 Admitted.view(as_of)，只取宿主显式选择且在该时刻可见的许可元数据（ref、owner/assistant/third_party 归属及两个时间）。只有 raw_refs 明确授权的原始文本才出现；review-only 原文永远不加入模型输入，除非原文另有独立 raw 权限。允许单独显示 chat_ingest.projection 从已审核记录得出的部分非敏感 C01 摘要和允许引用的事实 ref，绝不显示 review receipt ID、隐藏 grant 字段或未选中的敏感属性。所有敏感字段在此原型中排除，即使宿主原先已允许留存；proposal_fields 仅列出可建议的非敏感字段名，不提供领域答案。**整条 raw 文本的许可由宿主审核**，该适配器不是自动个人信息脱敏器；不得把可能含第三方敏感内容的 raw 文本误授权。
- **native 模式**：prepare_native_request(...) 复用当前 read_native_projection 的真正 H01 signed Journal 回放及原生 stream-current 验证。只输出明确选出的合成 C01 摘要，不返回原生 Observation 的 wire 文本。该路径本身限制 informed_test、synthetic domain；禁止直接处理真实数据。chat 与 native 模式的身份/来源绝不隐式相认或拼接。

### 程序化的数据最小化

模型输入仅 schema/request_id/as_of/instruction/evidence/response_format。对人的指代固定为 person、作用域固定 current，实际 subject/scope 的映射仅宿主 PreparedRequest 持有。任何许可标识字段只是明确获准的字段名称、证据 ref 或简化观察类型，不是隐藏答案。实验最大 12,288 字节 JSON，12 条来源、16 个信念、32 个字段名；单条 raw 文本超过 1,800 字节或总容量不够时整条原文省略（只留可见元数据），不会切断片段而误导理解。按明确选择来源的最近顺序和确定性信念顺序装入；容量不足可少读或不读。不得把未读取的来源当作语义证据。短摘要也必须由宿主确保真正最小化；本实现不自动审阅含义。

评价器、未来问题/答案、身份隐藏映射、fixture 私有真值都不属于 packet。测试中的未来或延迟可用消息不会出现。由于真实测试切分和语义具体含义由宿主决定，接口无法自动分辨一个已获准 raw 消息是否恰是评测答案；实验需事前锁定允许来源，不可把答案加入选择集合。

## 严格候选输出

响应必须是有对应 request_id 的 pisces.care.semantic-response/1 JSON，最多 8 个对象、整体 8,192 字节、每项最多 6 个不同的已显示证据引用。所有对象携带 kind, subject, scope, evidence_refs, confidence, uncertainty；要求准确回传别名和当前 ref，confidence 只是未校准的主观值。

| 类型 | 额外必填字段 | 意义/限制 |
|---|---|---|
| belief | claim_kind, key, value（字符串≤256或null） | owner_report 仅当引用全为已显示本人原文；否则 attribution 或 inference。本人也可能转述别人，角色匹配不是语义审核。键必须是明确许可的非敏感字段。 |
| question | question, expected_information | 内部认识缺口与有价值检验的描述，不是已经授权发送的问题。 |
| help | goal, goal_basis, description, benefit | 非执行性建议；reported 目标至少引用已显示本人原文或已审核 known 命题，但不能自动升级为用户已承诺任务。inferred 目标保持待核查。 |

proposals=[] 是正常保持未知/无机会。只显示元数据不构成有效内容引用；不接受隐藏、未显示、撤回、未来、错误作用域 ref。过时事实仍可支持内部疑问，但不能单独支持当前 belief/help。所有引用必须出现在 evidence_refs，不解析自由文本中的引用/指令；文字内 ref/UUID 注入、控制字符和未认可 schema 字段拒绝。允许归纳建议的描述文本只是数据，不存在执行它的路径。分值无法越过权限。

返回的 SemanticProposal 是不可执行的带证据、待独立审查候选。完全不构造 ReviewedExtract、Observation、Opportunity、C03 控制事件、C04 Candidate/Authority、原生工具调用或行动。只有经过真实独立语义审阅后，可信宿主才能另行形成已有 chat_ingest.ReviewedExtract，并按当前授权重放 C01；有人报告某事也不等于外界客观事实。帮助和疑问还需要单独的效用、权限与行动结果验证。这里不自动将模型输出写入事实源。

## 数据撤回与时效

generate 在把任何 packet 交给回调之前先执行可信 refresh，比对实际当前身份、授权指纹和完整可见视图摘要；不一致立即返回 stale_view（callback 未获得旧 packet）。回调结束后再次重建并核对，撤回、有效期变化、已知内容变更、来源消失、换授权 ID、时间倒退和 native frontier 更新会使队列结果失效。可见视图和授权完全不变时自然时间推进不强制重新生成。没有实质证据时不调用模型。回调/重读错误保守拒绝、不自动重试、不泄露原始异常或原始拒绝输出。

这是**顺序复核**，并非分布式原子隔离；在最后重检和模型开始接收之间仍有竞态，真实系统必须使用独立授权准入与可取消外部调用边界。在以后晋升或行动前仍要进行当时的源安全复核。旧原始 packet 与外部提供者缓存的实际删除不在此实现，宿主不能宣称已被抹除；日志也不应保存明文 packet。测试仅以无外发的合成回调验证权限接口。

## 实测

```sh
cd contrib/pisces-h01
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.care_loop.test_semantic_gate -v
```

19/19 新增测试通过（2.032s 测试 wall）。覆盖最小 packet 及明确许可原文/元数据、无隐藏 grant/原始身份/审阅专用 raw/敏感值/未来和延迟答案、三种候选不自动成为事实、本人报告归属检查、严格 schema/字节/数量限制、相同提议去重、越域和伪引用拒绝、过期及撤回前后双重重检、不确定信息保守候选、无证据不调用及回调拒绝不重试。其中一项采用真正 informed_test H01 native Journal 与 Inbox 签名来源和撤回，不构造 Gateway 或模型 Provider。

真实自由语义能力、准确率、语义生成独立任务迁移、真实 ChatGPT/QQ 格式和真实外部模型执行：全部 **NOT_RUN**。本轮只证明可调用的候选边界与安全的合成接口行为。

冻结复核：19 新增 semantic gate + 10 chat ingest + 4 native projection = **33/33** 测试通过，11.570 秒。
