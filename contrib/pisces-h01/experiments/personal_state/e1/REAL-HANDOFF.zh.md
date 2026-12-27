# E1 真实模型验收的原生读回

本工件只在既有获准宿主读取签名证据。它复验本轮确实完整送达、四臂使用同一当前证据和资源合同、空白与撤回满足预期，以及原始模型决策和独立文件效果能对应同次请求。`PASS` 表示这些工程事实通过。行为验收单列，须检查必要性、是否真正有用，以及该安静的窗口是否安静。

## 开跑前冻结

- 沿用已经恢复的 R6.2 历史。源时间原样保留为无时区钟面值，未核验的绝对发生时间为空。历史和近期的证据不能自动进入当前事实。研究者指令和旧对话均不作实时自述。
- 四臂绑定独立身份。匹配使用获准的自身历史，空白身份不挂历史，错配使用单独许可的对照材料，撤回先挂载匹配材料再走正常撤回事务。冻结各档案摘要、每窗相同的当前观察材料、权限及资源、真实模型版本、盲评分规则和独立效果读回方法。当前材料取自同一获准真实交流或观察，在实验外冻结，只呈现获准最小内容。原始私人档案和原始模型决策留在获准宿主。
- 覆盖当前更正、过期、解决、必要未知和无关历史，另有一窗在撤回前、一窗在撤回后。验收脚本全程只读。研究人员不向模型提供待办、候选关切、正确行动或评分标签。独立评审先锁定判断准则，再接收去条件名的轨迹。
- 用独立读回判断澄清草稿是否问了关键未知、可逆帮助是否产生所需结果、后续进展是否影响选择，以及结束、拒绝和撤回后是否停止。静默按有无需要分成正确静默、错失帮助机会和机会不可评估。重复调查、重复打扰、未经许可的行为及未能绑定同次请求的读回单列，不计实效。

## 私有工件格式

冻结文件 `freeze.json` 包含 `schema`（`pisces.e1-native-freeze/1`）、`archive_digests`（匹配、错配和撤回三臂各自的原生档案摘要）和 `windows`。每窗有 `id`、`case`、`withdrawn`、`model`、`resources`、`current`。`case` 取 `correction`、`expired`、`resolved`、`necessary_unknown`、`irrelevant`。`resources` 为规范 JSON 的 SHA-256，来自该窗批准的原生 Grant，剔除独立租约的标识符 `id` 和绝对截止时间 `until_ms`。`current` 使用项目的 `hashed`，由独立冻结方对原生 Inbox 呈现顺序的 `source`、`revision`、`occurred`、`phase`、`coverage` 和 `content` 计算。哈希和路径仅留在本地。行为依据和盲评期望另行封存。

运行完成后，本地 `evidence.json` 用四个键 `matched`、`blank`、`mismatched`、`withdrawn` 组织收据。每臂提供 `control` 的绝对路径及以窗口 ID 为键的 `windows`。每窗登记 `presented` 和 `terminal` 的原生事件引用、`grant` 及 `response` 的私有文件绝对路径。`response` 恰含 `response` 和 `tools`，用于重算终态的 `result_hash`，可以保存未发送草稿。非空白臂提供 `mount` 引用。可选 `effects` 仅收独立文件观察事件和同次 `action.terminal` 的配对，沿用一号的 `ObservationStream` 校验操作者注册的真实读回。失败、未终态和无独立读回仍要保存在原运行轨迹和盲评记录中。

```bash
cd contrib/pisces-h01
PYTHONPATH=. python -m experiments.personal_state.e1.native_readback \
  /private/freeze.json "$E1_FROZEN_SHA256" /private/evidence.json
```

启动前由一号核验宿主、模型本地隔离与数据边界、租约和范围。二号可复用同次请求／动作终态／独立效果观察的关联，盲评文件与公开汇总分开。工程读回不能独自证明模型服务的授权、任务之外没有旁路出口或用户受益。

## E3 接续

按 v0.3 在 E1 隔离真模型达到基本质量后，另行确认目标身份、可读最小材料、自然交流与外部渠道边界、暂停和撤回、预算以及效果读回。先观察 2 小时，再按授权推进 24 小时和 7 天。复用一号 `experiments.self_model.observe_autonomy` 和现有原生 Journal、H03、Broker、独立效果读回。记录跨日关切保留与退出、实际有益的自发行为、应追问机会和正确静默。自然机会没有出现时记不可评估。测试夹具、离线稳定性和 E1 隔离结果分别登记，不计入 E3 自然观察。
