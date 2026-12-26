# 个人状态迁移与持续关切

## 复验

在项目根目录用 Linux 原生 Broker 和 Python 运行。`FIXTURE.json` 是可公开复验的 43 条合成记录。预检只输出摘要与计数。用例以不同的原生身份、来源、时钟和许可构建独立签名证据。

```sh
bash contrib/pisces-h01/experiments/personal_state/migration/verify.sh
bash contrib/pisces-h01/experiments/personal_state/impression_care/dormant/verify.sh /tmp/pisces-dormant-results 2
```

验收规则见 [预登记](PROTOCOL.zh.md)。第二条命令重跑先前冻结的休眠对照，使用新的输出目录。原始轨迹与评分会写入该目录。

## 可信宿主接入

1. 从原有获准流程取得已审阅的资料版本。已有 `personal_bootstrap.combine` 产物时，可用 `experiments.care_loop.migration_bridge.pack`。显式传入身份及 `已审阅字段 -> (主题, 状态字段)` 映射。旧产物缺原始时间时，`source_times` 由同一授权来源提供。规范格式使用 UTC 毫秒，首次证据时间与后来审阅时间分别登记。每条记录都有来源、记录句柄、原始事件句柄、修订关系、主题、类型、有效期和置信度。同一原始经历的跨资料抄录应复用同一个 `origin`。
2. 用 `python3 -m pisces_h01.continuity.personal_migration /absolute/reviewed.json` 做结构预检。结果摘要是许可核验的输入。结构合格只说明字段、顺序、时间及修订符合协议。
3. 在现有可信 Gateway 初始化后，由本地宿主核验独立许可。`Permit` 绑定身份、主题范围、线程、原生授权与 epoch、世代、到期时间、原包 SHA-256 及 `binding_digest(channels)`。`verify` 核对这份已有许可，`source_current` 对照当前获准的来源版本和规范化摘要，二者必须明确返回 `True`。任一证明缺失或撤回时，按许可或来源粒度停止使用。包值和原文留在获准资料侧。Journal 只保存挂载回执和版本栅栏。
4. 调用 `start` 后得到本地视图。后续 `read` 在读取来源后复核本地版本。`CwmField` 核对现有 CWM 观察、引用与读回。`PairedField` 将宿主已核对的自述值绑定到现有配对 Inbox 的确切当前记录。编辑或撤回使旧配对失效。认可的拒绝、完成、重开分别用 `declined`、`resolved`、`reopened`。更新批准字段时用下一世代。需要跨配对记录寿命保存的决定须由同一授权资料侧保留为审阅后的历史决定。`current_facts` 只呈现独立当前证据，历史冲突单独列出。档案缺项只记为不可用。
5. 原授权仍有效并进入新的原生所有者 epoch 时，由宿主重新核验当前许可、绑定和下一世代。`retire` 用当前事务回执撤回这个挂载，使已发布关切的依赖失效。已撤回的许可标识不能重新挂载。空白身份仍按原生启动。

```python
from pisces_h01.continuity.personal_migration import retire
from pisces_h01.continuity.personal_runtime import MountedProfile, read, start

profile = MountedProfile(permit, approved_bytes, channels, verify, source_current)
initial = start(gate, profile)
current = read(gate, profile)
# During an authorized local withdrawal:
retire(gate, permit, current.archive_ref)
```

私有模式的默认视图留在本地。宿主可传单独核验的 `ApprovedLabels` 给 `start`，只在当前同一授权的 H03 入口发布获准短标签。档案文本、来源句柄和历史证据不进入发布载体。此选项只授权该标签的呈现。行动仍经过现有权限和工作生命周期。合成环境可用现有 `care_reviews` 回调发布挂载对象。

## 生命周期

至少两个不同原始事件、不同 UTC 日及足够置信度才能形成长期关切。每个 UTC 日至多一条，只取最近八个有证据的日期，30 天半衰期，120 天移出，模型从同一时间轴按需推导。日志重读与无新消息都不会增加权重。近期且确切的当前缺口才可得到 H03 候选，复核窗口和原生新鲜度取较早者。缺失授权或相关证据进入 `held`，用户拒绝进入 `paused`，完成进入 `resolved`，过时进入 `faded`。重开后必须有发生时间严格更晚的新缺口。同一时刻按保守规则处理。

跨经历联想、主动帮助及对用户实际效果另有验收入口。本包的本地视图不自动读取 R90/R91 原文。用于正式迁移的逐项来源、版本、有效时间、原许可和当前独立授权仍由负责宿主核验。
