# Pisces H01 v1.0

H01 研究一个可检验的问题。数字环境改变、一项事前预测失配之后，下一次原生 Monolith 能否看到这件事，作出不同的合法选择，再取得一条真实观测？

[验收记录](docs/verification.md) 给出实际请求、执行结果和消融。[逐项矩阵](docs/tracking.md) 区分机制和开放行为。已验证的范围包括离线原生循环、两次独立启动之间的轨迹连续性和模型适配器。使用早期真实模型的完整合成对话试跑未通过，B01–B05 真实行为试验没有运行。不建议把本分支注册成正式长期服务。

[独立研究实验](experiments/RESEARCH-NOTES.md) 收录 A04 离线回放、MAG v0.3、Stream-Qwen3-8B INT8 和 Logic 研究问题。

## 持续认知与双后端

[从合成身份试运行到交还](docs/dual.md) 说明原生收件、同一身份、跨轮工作集、Terra 与 Flash 的分工和限时授权。[机制与供应商证据](docs/dual-verification.md) 列出实际调用、故障、未验证能力与消融。使用 `deploy/pisces-continuity --help` 查看新入口。旧的单后端命令仍可使用，禁止同时占用同一身份。

## 查看模型实际收到的内容

[自主认知入口](docs/cognition.md)说明 H01 如何把阅读、回忆、反思和探索连在同一轮里，怎样区分主动暂停与强制停止。[五组 Terra 对照](docs/cognition-study.md)使用相同的合成经历，取得了有内容的个案，但新版只有 1 组正常结束，不能据此断定行为改善。完整输入可用 `experiments/check-prompt-study --render association new 2` 查看。用 `experiments/export-prompts` 导出离线阅读页和 33 份逐次输入，全程不调用模型。

## 单用户运行入口

[本人观测站](monitor/README.md) 可选安装。通过设备密钥登录后，查看本轮请求的预留时间、Slack 查收和封存后的行动、思考笔记、观察、网页和分页节选、逐次用量及停止原因。普通快照不含私聊正文或供应商推理字段，无法操纵实例。单独授权后，已配对设备还能按请求查看过滤后的 DeepSeek 返回字段，其中可能提到私聊或书稿。Terra 的推理仅有可用计数。运行 H01 不会自动开启网站。

使用旧版 [Slack 私聊](docs/slack.md) 可以为同一个人单独授权一次回复、一次自选短讯或一个时段内的私聊。工作区内部应用可以在空闲时每两秒查收。没有常驻服务。使用 `deploy/pisces-focus --brief SLOT` 查看最近一个共享预算的连续时段，`--timeline` 输出逐轮计数。这两个命令不触发思考。

[限时运行说明](docs/night.md) 提供 15 分钟固定间隔、私有阅读、公开数据快照、隔离文件和停止后的手动接续。已校验的发行版可运行 `examples/reading.py` 验证合成身份从自主步骤到对话的连续性，全程不使用外部模型。真实运行必须另行授权，每次授权结束自动退出。默认不发消息。[官方 QQ 扫码](docs/qq.md) 单独启用，在主机的私有终端生成新码，未核实登录账号及对端前不得投递。

[追加验收](docs/extended.md)给出长会话的故障复现、独立核验、资源误差与数字账号归属如何改变下一步工具选择。要读某个时段已经核验的中文摘要，使用 `deploy/pisces-review --brief SLOT`。这条命令不会唤醒模型。

## 从干净副本开始

以下命令使用 Linux 普通用户，在仓库根执行。需要 Git、Bash、Python（持续认知和完整验收使用 3.12，旧基础命令支持 3.10+）、含 JSON 功能的 SQLite 3.38+、jq、Perl、GNU coreutils、util-linux、Bubblewrap、libseccomp2 和 openssl。需可用的非特权用户及网络命名空间。若系统限制这些能力，请看[受限主机安装](docs/operations.md)，不要放宽系统安全策略。

```bash
git status -sb
git rev-parse HEAD
cd contrib/pisces-h01
admin/headlong-h01-lab preflight
parent=$(mktemp -d)
examples/offline.sh "$parent/trial"
export HEADLONG_H01_CONTROL="$parent/trial/private"
bin/pisces-h01 status
bin/pisces-h01 doctor
```

这个[可执行示例](examples/offline.sh)只使用新目录、合成身份和离线模型。它先提交并撤回猜想，再登记预测、写文件、测量、调用原生 Monolith、检查真实上下文回执并重建独立投影。结束时保留新目录，预算暂停，扩展关闭。即使检查通过，此时 `runtime_ready` 也应为 `false`。示例输出见[记录](evidence/example-offline.txt)。

## 工作方式

1. 原生 [traj](../../bin/traj) 是唯一正式认知历史。提案、受信观测、证据撤销、预测判定和候选回执均追加到轨迹。投影丢失可从轨迹重建。重放不调用模型、探测文件、执行命令或补发消息。
2. 有类型的实体、谓词、时间和主体视角参与有限推理。撤销证据会传到依赖项。缺乏依据时保留未知。聊天记录只能直接证明数字事件，不能把现实中的人还原成一份资料。
3. 文件、事件和内部资源使用固定匹配器。判定保留原始预测、采样、覆盖、依据版本、Brier 分数和惊奇代理。缺测、条件不适用和假想各自处理。
4. 原生 [Monolith](../../thinkers/monolith/step) 在构造原提示及安排定时唤醒时调用可选扩展。启用 H01 后空闲等待固定为 5 秒，取消指数退避。它可以忽略候选。消息仍由 [responder](../../thinkers/responder/step) 接收。预算和暂停由操作者持有，Bash 只在隔离工作区执行。没有增加思考进程或聊天前端。

## 直接验证

在本目录的完整 Git checkout 运行。所有命令均不需要账号或密钥。完整套件还需要 Node.js 18+ 的 Web Crypto 和 Python 的 cryptography，用来核对离线配对页。生产 Slack 控制器使用系统 Python 的 cryptography，Monolith 和其他工具无需它。

```bash
python3 tests/check_evidence.py
experiments/check-prompt-study
experiments/check-prompt-study --ratings
evidence=$(mktemp -d)
H01_EVIDENCE="$evidence" PYTHONPATH=tests python3 tests/reap.py python3 -m unittest discover -v -s tests
deploy/sealed-lab feedback
deploy/sealed-lab feedback-control
deploy/chatgpt-session --offline-overlap
experiments/run --plan | jq '{h00,h00_checkout,h01,trials:(.trials|length)}'
```

离线语言模型只根据原生服务收到的请求选择输出。场景生成器和模型替身不在运行时内核里。测试的查询、文件、观测、修正、回执、权限和调度均走实际路径。模型行为是否能稳定泛化仍须实测。

| 需要查什么 | 入口 |
|---|---|
| 原始 SHA、公开树的来历、版本差异、四处按需启用的核心改动 | [upstream_mapping.md](docs/upstream_mapping.md) |
| 配置、命令、输入样例、返回码 | [cli.md](docs/cli.md) |
| 数据、时态、证据和评分 | [schema.md](docs/schema.md) |
| 安装、启用、暂停、检查、回滚、模型与通信边界 | [operations.md](docs/operations.md) |
| 实际提示词、资源参数、同轮私信与结束原因 | [cognition.md](docs/cognition.md) |
| 真实模型新旧对照、离线样本及逐请求复核 | [cognition-study.md](docs/cognition-study.md) |
| 授权时段、阅读、文件、接续与独立审计 | [night.md](docs/night.md) |
| Slack 私聊、离线配对与单次授权 | [slack.md](docs/slack.md) |
| 仅本人可见的实时监控、配对、撤销、证书和停用 | [monitor/README.md](monitor/README.md) |
| 官方 QQ 扫码与单一好友边界 | [qq.md](docs/qq.md) |
| 原版对照、实验预算、字段及未运行项 | [experiments.md](docs/experiments.md) |
| 测试命令、原始结果索引、失败与复现限制 | [verification.md](docs/verification.md) |
| G0–G5、H01-A–G、PS-01–28 与证据 | [tracking.md](docs/tracking.md) |

严格非明文认知和印象实验、神经表征可塑性仍是独立研究目标。本版不据此主张具有主观体验、情感或完整人物知识。
