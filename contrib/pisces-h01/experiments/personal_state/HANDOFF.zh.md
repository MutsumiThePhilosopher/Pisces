# 四号审查与复验交接

## 一号整合接口

- 以 `679832b9e0d7562adccbd79e1b9cc319b36c5cd4` 为父检查点，复验包提供完整 Git 差分和 SHA-256。运行时代码集中在 `continuity/personal_state.py`。现有 Gateway、Inbox、H02、H03、CWM、Care 和 NI-5 文件均保持原有接口。
- 接入点是受信合成 Gateway 的 `care_reviews`。同一个原生工作空间执行候选选举。优先级属于候选提议，采用、模型读到、产生行动及实际效果由各自的原生回执证明。
- `PersonalState.read()` 是受信所有者的同步本地读口。更新走 `Inbox.receive`、现有 CWM producer 或 H03 `Threads.revise`。要查询冷接续的历史，当前合成所有者须绑定同身份、线程和范围的既有坐标。
- `CwmChannel` 目前只接受已配置的合成文件 `version/rule` 快照。撤销旧 latest witness 时先暂挂，新的完整签名快照出现后恢复。私有 CWM 接入及带来源的自然语言抽取需扩大适配器验证范围。

## 二号帮助接口

| 读口字段 | 验收用途 |
| --- | --- |
| `Projection.concerns[topic].state`, `refs`, `unknown` | 表示候选状态、所依据的当前 Journal 引用和待查字段。仅用获准资料判断字段是否已回答。 |
| `Projection.knowledge[label]` | 读取 `ref`、`revision`、`observed`、`occurred`、`valid_until`、`category`、`confidence` 和归属。CWM 条目的 `source_refs` 是现有签名读数。 |
| `paused`、`resolved`、`withdrawn`、`held` | 不提名该事项。已拒绝需明确重新开放；新的普通证据不足以解除。 |
| 原生 `CareReview` 和 H03 选举／呈现回执 | 在计划执行前按照现有 Care 审查和 Gateway 重核。历史 id、分数和入选卡均无派送权限。 |

正式效果记录需要候选及版本、当前来源与权限、派送前结果、实际动作终态、独立读取回执、用户反馈和成本。合成检验可用临时文件与独立观察者，实际收益须检查用户目标达成。判断静默时先从独立情境标注确定有无获准、有价值的帮助机会，再看实际行动。拒绝、已结案或无障碍对应正确静默，有机会而无效果记错失，连接不可观测记缺测。相同目标或询问键的抑制继续由二号现有执行层负责。工程记录见 `evidence/inquiry.jsonl`、`refusal-help.jsonl` 与 `late-proof.jsonl`。

## 三号隔离边界

没有 NI-5 适配变更。这里的结构化个人视图和公开工作集不作为非明文读出输入。帧历史交换与注意效用门单独保留原判定。三号已交接的 Frames 拓扑版本在 607 对中未改善新字段首选或模拟预留，继续保留负结果。
