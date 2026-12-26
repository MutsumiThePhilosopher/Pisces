# Pisces 动态个人状态与持续关切

四号隔离候选基于 `679832b9e0d7562adccbd79e1b9cc319b36c5cd4`。这项实现从签名 Journal、CWM 当前证据和 H03 工作集生成可查询的时态投影。源码位于 `pisces_h01/continuity/personal_state.py`。接入限于现有 Care 合成研究所有者，正常启动没有新增开关。

## 复验

使用 Python 3.12、Git、Bash、jq、现有 H01 本地运行依赖和允许临时 Unix socket 的 Linux。目录必须尚未存在。复验用合成身份，保留默认工作空间容量，并单独运行使用 2400 token 原生上下文上限的通路测试。

```sh
bash contrib/pisces-h01/experiments/personal_state/verify.sh /absolute/path/to/new-evidence
```

`worlds.json` 是运行输入，`checks.json` 仅由独立评分器读取。`INPUTS.sha256` 校验冻结协议与夹具。输出包括逐检查点状态、实际选举回执、负结果、参数和资源计量。UUID、时间开销和 Journal 哈希每次生成，比较各臂评分和原生效果语义。原生文件读回及询问回执保存在单独 JSONL。

## 原生调用

由现有获准的合成 Gateway 用 `care_reviews` 回调接入 `PersonalState.reviews`，保持现有严格 Care 审查开关。实例输入是指定线程、本人和范围，以及已获准的有界来源坐标。普通 `Channel` 复用当前 Care 合成观测格式。受信宿主通过 Inbox 追加或更正来源，通过 H03 工作集记录公开思路。对于已配置的文件读数，`CwmChannel` 读取现有 CWM 观察者签名快照，用原生已有 belief 投影再次校验 current witness。

`read()` 生成一次投影。每行包含来源、版本、发生和观察时间、期限、置信度、历史终点与类别。Care 长期认识卡使用独立历史字段，当前自述可以与其有分歧。撤回遮蔽该串流的旧值，修订保留可见历史，档案无命中不否定现行自述。近期无迹象的预期归为待核验。只有结构化覆盖读数才能标记缺失。

`reviews()` 生成原生 Care 内部候选。候选有当前证据、期限、优先级和既有审查代次，再进入 H03 有限容量竞争。冷启动后显式绑定的旧合成来源可以维持认识，旧审查和旧证据的广播时效不续期。当前思考复用 H03 线程、公开工作集与正在执行的活动回执。原有工具和档案索引维持自身的读取与授权边界。四号查询不主动扩大检索范围。

[二号验收接口](HANDOFF.zh.md) · [中文研究报告](REPORT.zh.md) · [PS 需求追踪](TRACEABILITY.zh.md)
