# 原生签名观测 → C01 → C03 选举 → C04 合成效果

**范围：** 仅是 `informed_test` 临时身份的狭窄、离线机制实验。当前基线 `maintenance/checked-handoff@3ec8497a52c09b352f122e67949d5ef7a7fe7b59`。不创建生产 Gateway/Provider，不读取真实用户资料，不操作真实账户、文件或消息，不修改正式运行时。新文件只有 `test_native_care_effect.py` 和本说明。

## 实际贯通路径

1. `support.Case` 创建临时 identity、真实 H01 控制和轨迹；测试直接构建原生 `Journal.owner`、`Inbox(Dependencies, Scheduling)`。没有构造 Gateway 或模型 Provider。真实 native `Inbox.receive` 写入签名合成样本。
2. 显式 fixture 目标和状态经 `native_projection.read_native_projection` 的真实 Journal replay、签名/来源当前性、精确 ref、domain、thread、host typed binding 与授权检查，进入 C01 `Snapshot`。这里的显式目标和待处理状态是合成测试定义，不是自主语义发现。由测试宿主提供 Opportunity、C04 独立权限、候选动作和工具验证目标。
3. `concerns.reduce` 重放 C03，`select_with_native` 真实调用原生注意力选择函数。仅选举成功后宿主记录合成 `activate`。该步骤没有外部行动能力。
4. 关键连接：效果前再次调用真实 native replay 获取最新 `allowed_refs`，与宿主显式 C04 权限取交集、重新取得 C03 当前投影；传给真实研究版 C04 `intervention.execute`。这是测试宿主桥接，不是生产调度器。若当前关切消失，测试仅在已证明确切旧证据被本次授权拒绝时故意把旧 active 关切交给 C04，验证 C04 自身安全闸门拒绝它。一般情况下不存在“缺失便执行旧对象”的回退。
5. C04 只执行 in-memory fixture 草稿或 `MockMessage`，并用独立目标验证器读回实际效果。候选 expected 刻意不可靠，不参与得分。宿主按实际新增 reservation/result 更新 C03 的尝试和反馈。真实 native Journal 无任何 action 记录。

## 两个实际测试

### N1：签名撤回恰发生于选举后、动作前

- 初始两个合规签名事实（显式目标与待处理状态）产生一个选举成功的 C03 active concern，并生成旧动作；随后真正 `Inbox.receive` 删除之前的状态 stream。在不可变 native Journal 中旧 ref 仍存在，宿主旧权限集合也仍含它。
- 效果前重读 native current allowset，精确旧状态 ref 被移除。C04 返回 `denied/evidence_not_current`：0 次 reservation、0 次 mock effect、0 次验证调用、无草稿。
- 宿主又收到新的独立 final/covered native source。仅新 ref 存在于真实签名日志不足以行动；原授权集合未包含它，C01 无当前障碍，不能生成新候选。
- 宿主明确授予该新 ref，重新形成当前 C01 证据，经 C03 interruption 后的新观测及重新原生选举，构造新的 Candidate。旧 Candidate 即使搭配新作用域权限仍被拒绝，且零行动记录。
- 新 Candidate 通过 C04，实际独立草稿 readback 为 `isolated draft`。仅 1 次效果，真实模拟账本 `accepted,succeeded`，C03 resolved。
- 再签名撤回新证据，重复查询先前成功动作也 `denied`，不返回旧成功状态或旧 ref。已有草稿未被伪称“撤回自动 undo”。

### N2：普通单次未知效果不中断其他关切

- 独立两组签名事实、两项合成目标。第一项经 native 选举后，C04 mock draft 的普通 `RuntimeError` 故障发生于效果后、核验前。实际仍有 1 次局部草稿效果，状态为 unknown，验证调用 0；C03 dormant。原动作返回既有 unknown，不再次执行；新 ID 重试也拒绝。
- 后续独立目标仍从其独立原生签名证据形成 active 关切，实际 C04 mock question 产生唯一 `synthetic_inbox` 消息与模拟答复 `Tuesday`，独立 readback 成功。原目标仍 dormant，新目标 resolved。
- 两次合法尝试总计两个 reservation、两个不同结果（unknown、succeeded）。故障没有错误地提升为成功，也没有停止整个合成循环。这里没有真实用户打扰或消息发出。

## 局限与验收

- Native signed source → C01 → C03 native election → C04 simulated effect 的上述机制集成测试 PASS。真实独立来源检查、旧证据失效及本地故障隔离有直接机制证据。
- C01 和 C03 到 C04 的角色归属、机会价值、行动语义均由独立 fixture 宿主显式构造，`utility_verified=True` 是宿主实验许可，不是可校准的自主帮助价值预测。开放语言理解、自由目标形成和真实生活收益没有被测量。
- 重新检查是为了验证**顺序的选举后-效果前失效**。检查与效果之间仍没有跨进程原子 fence；没有原生 Gateway 的 pending Dependencies、grant/epoch、执行与结算原子接入或生产签名 C03/C04 事件。当前 C03 与 C04 的临时事件列表仍是实验宿主拥有的数据，不是新增生产事实账本；正式存储/重启需要统一原生事件源。
- 不将验证后的本地草稿/模拟回答当作已实现真实自主照料。生产动作和真实权限全部 NOT_RUN。混合域原生保守 taint 的既有负结果参见 NATIVE.md，本轮纯 synthetic 不尝试放松。

## 复现

```sh
cd contrib/pisces-h01
PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 python -m unittest experiments.care_loop.test_native_care_effect -v
```

首轮 2/2 测试通过，测试 wall 5.805 秒；零模型调用、GPU 或额外费用。

冻结后复核：新增原生 effect 2、原生 provenance 4、C03 33、C04 32、既有 native attention 4，合计 **75/75** 测试通过（16.918 秒）。
