# C01/C03 原生签名证据最小接点（隔离）

基线 `maintenance/checked-handoff@3ec8497a52c09b352f122e67949d5ef7a7fe7b59`。实验代码只在 `experiments/care_loop/native_projection.py` 和相邻测试。没有修改生产 Journal、Gateway、永久身份、权限或调度代码。

## 为什么做这个狭窄接点

C-P0 的 C01 投影和 C03 生命周期原先读取已结构化合成数据。这个实验用真正的 Pisces H01 `Journal` / `Inbox` 测试资料通路，而非直接在普通 Python 字典中伪造“签名已核验”字段。重点验证原生来源当前性是否实际约束 C 系列候选，而非提高语义预测分数。

原生实现路径：

1. `tests/continuity_fixture.AsyncCase` 建立临时 informed_test identity、真实控制/轨迹及离线 Gateway，不触发模型提供者运行。
2. 宿主明确构造 `TypedSample(subject,scope,key,value,valid_until,confidence)`，并编码 `encode_sample(sample)` 形成精确的、合成观察者协议文本；真实 `Inbox.receive(NativeObservation(...))` 经 Journal append、实际签名、附件和轨迹归约，获得真正原生事件 ref。
3. 宿主提供 `BoundSample(ref,sample)` 及当前允许读取的精确 ref 集合。适配器不从任意消息、模型输出或陌生文本解析出可信控制、事实或授权。它只对这个宿主独立给出的结构化样本与签名内容做 canonical 相等检查。
4. `read_native_projection(control, *, bindings,subject,scope,thread,now,allowed_refs,allowed_domains={'synthetic'})` 每次重新做原生 `journal.replay(control)`，其真实验证路径包括 View.consume 的 continuity HMAC、附件 digest、事件链和 domain 继承校验。原生 `grounded_motivation.observation` 只认一个当前 stream head、final、covered 的观察（不接 paired DM），而非存在于旧日志就等于仍获准读取。
5. 进一步缩小到 informed_test、精确合成 domain、精确线程/主体/作用域、已知观察者 `synthetic.care-observation`、直接根来源且没有额外 effect、主机显式授权的 ref。当前样本 `at` 取实际签名 ingested 时间而非观察者提供的声称发生时间。将实际获准的记录交给已有 C01 `project`；同时返回 `NativeProjection(snapshot,allowed_refs,frontier)`。无第二事实账本和永久缓存。
6. C03 用同一 `allowed_refs` 重放关切。 `select_with_native` 在提议前重新读取签名来源，旧的 C03 快照不能绕过这个重新验证；然后调用 C03 + 原生 H03 `cognition_attention.select`。其他原生候选的 ref 白名单由宿主另行验证；其他 lane 不能用 care kind/ID 前缀或宽白名单给关切“补授权”。只选内部候选，无 activate/attempt/action 写入。

当前只支持这个窄协议的直接合成样本，不支持任意真实语句、来源归属推理、自动抽取事实、语义因果证明、私聊、跨 domain 混合记录、间接派生来源、编辑版作为新当前观测或多个记录共用一个 native event ref 的批入。上述限制全部拒绝读取，不能用新的评分或改标签绕过。

## 实际原生集成行为

- 真实签名 final/covered native observation → C01 已知/未知信念 → 同源 C03 候选 → 原生工作空间纯函数可选。
- 原生 stream 后续签名编辑/删除 → 旧证据仍在不可变日志，但不再是当前合规值 → C01/C03 输出为空，旧快照也不能再次选中。
- 新 stream 上独立签名的 final observation 可恢复有来源的 C03 候选，但必须重新出现在宿主显式允许引用中。
- 不存在的 UUID、普通未经 continuity 签名的 native thought、正确已签名 ref 配错 typed 样本、任意控制 JSON、其他 observer source、错 subject/scope/thread、private domain 与其派生事件、无 granted ref、partial/sample/ambiguous batch 全部被拒绝。

**真实原生负结果：** 初次集成测试以为一个新的 synthetic-tagged inbox 输入会在刚出现的私有输入之后继续通过。实际 H01 Journal 会继承既有 inbox cursor 记录的 domains：后续 synthetic-tagged 独立记录仍携带 private taint，这是当前安全性保守结果。原始 3/4 测试通过，唯一失败为“后续独立 synthetic 仍应放行”的错误假设。修订后将它明确变为负对照，断言实际原生域含 private 且不能访问，未修改生产共享 cursor 或降低过滤条件。之前已有的干净、当前 synthetic 记录仍可被合法读取。在纯 synthetic 环境中，新独立签名来源恢复测试真实通过。因此不能宣称混合域生态的充分可用性。

## 边界

只证明签名数据来源和 scope/withdrawal 应用到结构化 C01/C03 研究路径。C02 自由语义、C03 自主关切生成、情境理解、真实生活帮助和生产原生 C 系列状态写入仍未验收。控制事件在第一版 C03 仍由已准入合成宿主提供，不能由本适配器的原生文本自动生成。测试中用户数据与外部模型/工具访问为零。

每次 replay 重新验证已有原生记录，但尚不是 production Gateway 的原子准入；尚未同时接管原生 Dependencies 的 pending-write fence、完整 grant/epoch 生命周期、提交前复核和审计闭环，故不可在实际执行边界把这里的一次成功选择当作授权。后续正式迁移需复用这些不可绕过的现有原生机制。性能也是全日志重放、最多 128 个输入绑定，不承诺高频运行。

## 复现

```sh
cd contrib/pisces-h01
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.care_loop.test_native_projection -v
```

离线原生证据/关切选择接点：PASS（限于上述授权合成资料与原生临时环境）。
生产权限、真实语义、真实双模型运行及执行：PARTIAL / NOT_RUN，未上线。

实际最终复核：4/4 新 native 测试、33/33 C03 测试、4/4 未改 native attention 测试，合计 41 项通过（测试 wall 10.284 秒）。测试中每个原生临时 Gateway 均没有 provider calls；签名日志重放校验一致，关键路径无行动记录。
