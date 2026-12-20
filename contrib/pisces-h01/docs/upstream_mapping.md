# 上游核验与适配记录

2026-12-18 UTC，实施合同 SHA-256 为 `1eff690e2c628d50a9a99730d7fd64100058e417c41154f697f85a1a4aef8d0c`。文档只描述设计，没有签出版本号。以下路径相对于 Headlong 根，行号指固定的 H00。

| 工作树 | git status -sb（开工时） | 提交 | 来源 |
|---|---|---|---|
| /workspace/Pisces | ## work，干净 | c3b1ca1d2367b4398d6960979b36ed2ac3ef2f89 | https://github.com/MutsumiThePhilosopher/Pisces.git ，原有 20 个提交 |
| /workspace/Pisces-H00 | ## pisces/h00，干净 | 5948e8eb9f56a50a0db58ffb427a06090552fd47 | https://github.com/laude-institute/headlong.git refs/heads/main，898 个提交 |
| /workspace/Pisces-H01 | ## pisces/h01，干净 | 从上述 H00 分出 | 同一 Git 对象库中的单独 worktree |

原 Pisces 的 README 指向 5948e8e。联网以 git ls-remote 核实当时 main，再 fetch 到新引用，以 git rev-parse 和 git ls-tree 比对。原仓库只有四个上游脚本，缺少 thinker、shellm、CI 等。四个 blob 与完整 Headlong 一致。原分支、远程、身份与实验目录未改，也未将 N 系列历史合入 H 分支。

| 脚本 | 两侧相同的 Git blob |
|---|---|
| bin/context | 2380c5afb7a38b28e957fb8d8511ace68621f042 |
| bin/llm | 7e899b0dcd74263a9e74b10d28a505cecea97653 |
| bin/thinkers | d1a4b913363462507a5f2c2be80c425c63a12e89 |
| bin/traj | c8df01d2ba2cc3a873c9ee36ba1e0395faa86d6f |

## 按源码核准的合同

| 上游入口与依据 | 行为及对 H01 的约束 |
|---|---|
| CHARTER.md、AGENTS.md、README.md、.github/workflows/ci.yml | 单一追加轨迹，Bash 3.2，模型只用 Bash。CI 的 cloc 限制是 12500（README 部分文字仍写 11.5K）。H00 在 cloc 2.06 下为 12154。Python 和 SQLite 仅在 contrib 中按需使用。 |
| docs/install.md、install.sh:42,436、tools/identity:151,319,889 | 安装会复制或链接 thinker 模板。已有身份可能保留旧副本。只给临时 HOME 执行无初始化安装和 identity new，不启动 dash、桥或正式身份。 |
| design/trajectory_spec.md、bin/traj:311,401,447,1680,1753 | new 首条 trajectory 的 step_id 是轨迹 ID。append 从 stdin 接受含 type 的对象，保留指定 step_id，写 ts，可自动加 run_id，经敏感值过滤后以 mkdir 锁追加。仅 stdout/stderr 溢出写 blob。source、run_id、step_id 均可由写者设置，不能证明权限。fork/merge 只证明结构，需要额外授权与子日志核实。 |
| design/THINKERS_spec.md、bin/thinkers:281,1016,1189,1556,2120 | start 无参数启动订阅，带名称的 start 会额外排 manual-trigger。注释和部分错误信息称 run，实际 case 仅接受 `thinkers step NAME` 同步手动入口（run 实测 rc=1）。dispatcher 读 tail -F 与 FIFO，按类型、source、active_thinkers 和忙碌状态派发。message/action 有界 FIFO，其余可合并。H01 消费日志，避免依赖每个通知必达。 |
| design/monolith_thinker.md、design/monolith_backoff.md、thinkers/monolith/{step,prompt.md,subscriptions.jsonl} | 旧文中内联回复、trigger_self:true、阻塞 sleep 已失效。实际订阅 observation/action/merge/monolith-wake，跳过同名来源。EXIT trap 只在持有 dispatcher.token 时写 wake_at。thought 与可见工作分开。H00 一次唤醒只路由一次，保留 act/share/think/learn/recall/goals/values/idle 和未决委托。 |
| design/responder_thinker.md、thinkers/responder/step:161,187,224,665,884、bin/chat:37,117,175,796,891,938 | responder 独占 message。reply_to、decision 和新鲜 reply_claim 去重，chat reply 再作保护。旧设计所说 Monolith 与 responder 竞答不符合当前订阅。chat 写根轨迹，本地消息不证明网络投递。 |
| design/context_assembly.md、design/tiered_memory.md、thinkers/_lib/common.sh:279,614,657、bin/context:304,409、bin/recap:189,667,918 | context 仍渲染角色消息数组。身份、skills、目标、近期流、recap --context 分层摘要、相关记忆、未决请求在 Monolith 拼装。recap 和近期流按类型筛选。未知类型在普通 context 可作为 user，故 H01 受信记录不携带 run_id，避免进入 --context-scope run。 |
| bin/mem:224,329,550,575、bin/skills:341,450,471 | 保留记忆卡、检索、修改、技能提示与原始轨迹读取。结构化证据保留原始引用，摘要不升级为直接观察。 |
| design/providers.md、bin/llm:1025,1061,1287、bin/shellm:2556,2772,2824,2927,3058 | shellm --traj --context-scope run --prompt-file 固定本轮 prompt。llm 是唯一提供商入口。测试使用 adapter 读 stdin 消息和系统提示文件，不请求网络。计量看实际 ledger、health 与执行结果，未返回的用量未知。 |
| design/runtime_isolation.md、thinkers/_lib/common.sh:736、bin/shellm:1100,1648、tools/shellm-docker-broker | 原生方式可能挂载整个身份，按名转交 provider 变量。本机 local 与任意 Bash 同权限，不构成受信隔离。控制文件、运行时代码和签名材料必须放在模型不可达位置。只用单用户合成身份，未提供生产密钥或启用真实发送。 |

## 基线复现

运行 `python3 contrib/pisces-h01/tests/native.py /path/to/clean-H00`。测试通过原版 `identity new`、`thinkers start`、`chat send` 注入一条本地消息，等原生退避到第一档再 `thinkers stop --force`，只操作临时身份。初始索引在 [h00-fixed.json](../evidence/h00-fixed.json)。完整原生回归使用 tests/run-all.sh，另有 tests/smoke_install.sh 和 CI 的三组 pytest。所有命令与最终差异见 [验收报告](verification.md)。

## 分支与可发布的来源

初次直接推送完整上游谱系时，GitHub 的 GH013 检测在上游旧提交 `531a18fc3516808475e84075051fc9cdd6db44c7` 中命中敏感模式。没有绕过保护、展示匹配内容、重写上游或强推。完整谱系仅保留在原本的本地工作树。公开根提交 [1bec519005db0d7c61d1dd8efb9ce545e79df8eb](https://github.com/MutsumiThePhilosopher/Pisces/commit/1bec519005db0d7c61d1dd8efb9ce545e79df8eb) 不含旧祖先，与上游 [5948e8e](https://github.com/laude-institute/headlong/commit/5948e8eb9f56a50a0db58ffb427a06090552fd47) 的 Git 树均为 `3912e83fb625f68e16b09b8b9a82ebc61504fdec`。每次导出都逐提交核验树相同，保留原许可证、上游测试和 CI。公开提交消息的 `Implementation-Commit` 记录内部 SHA，公开 GitHub 分支是 `pisces/h01`，未合入默认分支。

在公开分支根目录可复核下列不变量。不要为运行对照重新上传旧上游历史。

```bash
set -eu
base=1bec519005db0d7c61d1dd8efb9ce545e79df8eb
test "$(git rev-parse "$base^{tree}")" = 3912e83fb625f68e16b09b8b9a82ebc61504fdec
git merge-base --is-ancestor "$base" HEAD
git diff --name-only "$base" HEAD | grep -v '^contrib/pisces-h01/'
git diff "$base" HEAD -- thinkers/monolith/step bin/shellm bin/context thinkers/_lib/common.sh
git diff --exit-code "$base" HEAD -- CHARTER.md AGENTS.md .github bin tools tests thinkers \
  ':(exclude)bin/shellm' ':(exclude)thinkers/monolith/step' \
  ':(exclude)bin/context' ':(exclude)thinkers/_lib/common.sh'
```

| 比较点 | 公开 SHA | 适用范围 |
|---|---|---|
| 未改动原版 | `1bec519005db0d7c61d1dd8efb9ce545e79df8eb` | [baseline.py](../sandbox/baseline.py) 只承认两个固定 SHA 及同一棵树 |
| 收敛后的 175 次离线对照 | `f17f7b54945572d139d31c67e545961d6f8b1e89` | 修复候选引用的脱敏误伤和异步停止造成的快照竞态 |
| 私有检查点与输入筛查 | `4b812b54bb9f32eceeae5bfed367652abcc3ef6e` | 接续、拒绝外来秘密、双环境原生回归 |
| 加强真实模型本地入口 | `6bc37f1b8e721d82853f67d493c0b49c548614ca` | 先验证终止能力与隔离，再允许本地加载 |
| 本版机制验收 | `6c6f35ec4721e3e201f7faa376cbc341ee0200e5` | 对应实施提交 `887d7dc143286b1243d999c0d6892e2063645f4b`。含原生定时器回执、Bash 兼容修订和专项重放 |
| 固定空闲间隔 | `b9e13a41b76c643ce68fa1caf5752f170992df0d` | 实施提交 `747d22a9b60218e2dc26f26f9406128091637102`，运行时设置已覆盖原会话内的 30 秒参数 |

## 集成决定与合同差异

1. **四处按需启用的核心改动。** `thinkers/monolith/step` 和 `bin/shellm` 接入认知与消息。`bin/context` 和 `thinkers/_lib/common.sh` 保护传入的 UTF-8 字节。旧模式仍读上游模板，H01 由 [profile.py](../sandbox/profile.py) 选择临时 thinker 树和独立系统提示。当前 `step:186–405,662–710` 调用受信绝对路径的 `before/after`，两者有 12 秒保护和 2 秒清理时限。`bin/shellm:2127,2148,2920` 处理输出协议提示、完整系统提示和共享授权下每次请求前的 `gap`。后者在构造下一条上下文之前运行，暂停或截止能阻止下一次提交。此处可能运行受限的原生 responder，不能套用上下文拼装的 12 秒限制。CLI 直接设置环境变量不能取得受信通信、凭据或预算。没有增加订阅、后台思考进程或新回复器。cloc 2.06 在 H00 为 12154，初版 12172，`2d3f3ac` 为 12233，`94d2c67` 为 12245，均使用原 12500 上限。

   `jq 1.7` 在分块读入大段原始文本时可能把跨块的一个字符拆成替换字符。启用 `HEADLONG_H01_COGNITION=1` 时，两个入口用 `--rawfile` 从标准输入完整载入同一批数据，沿用原脱敏、角色选择、长度和签收逻辑。关闭时仍用原参数。安装器固定核对四个脚本的 SHA-256。已有身份只接受已审核版本的公共库，临时覆盖层在退出时释放，旧脚本与历史均不回写。见[真实输入和工具反馈的字节验证](../tests/test_text_transport.py)及[接续检查](../tests/test_presentation_stop.py)。
2. **事件名采用封装。** 原生类型 `h01.request` 和 `h01`，后者含 `kind=h01.*`。提案与受信的签收分开。专用控制目录不进入身份或模型挂载。授权、预算、路由和认证属于控制面，不能通过重放补发。SQLite 为本地可重建投影。[schema.md](schema.md) 说明事件、算法、时间、覆盖和修正的精确定义。
3. **模型的 Bash 保持原生。** 保留原版 `shellm` 和 Docker broker。研究配置在其本地执行边界外增加独立命名空间和受限追加通道，只有专门的实验启动器会使用。普通本地 shell 本身不受信。受限主机用预建隔离槽，模型无法决定挂载或取得控制凭据。模拟和受限实际客户端均经 `bin/llm` 的 adapter 协议。真实行为比较另用本地 GGUF，避免把个人登录当通用实验凭据。
4. **时限和资源是实验边界。** 受信采样在决策边界进行，无法保证每个短暂变化都被采到。无覆盖就保持未观测。预算按调用预留、输出上限和墙钟执行，无法替外部服务保证金额硬上限。上下文预算按 UTF-8 字节估算，实际 tokenizer 和账本另计。保留上游真实的消息优先、有界排队、合并和背压限制。
5. **默认不开正式身份。** 本版没有旧数据自动迁移，本报告的持久接续验收使用离线合成槽。普通检验使用新单用户身份，社交实验使用合成参与者。多人隐私、正式外发、长期运行和完整行为比较的限制见[部署](operations.md)与[矩阵](tracking.md)。
6. **操作者追加要求优先于原版退避约定。** [启动配置](../sandbox/profile.py) 在集成且启用时设置 `MONOLITH_BACKOFF_BASE=5`、`MONOLITH_BACKOFF_FACTOR=1`、`MONOLITH_BACKOFF_HOLD=1`、`MONOLITH_BACKOFF_CAP=5` 与 `MONOLITH_THOUGHT_CAP=5`。既有高档位在重新计算后也只等待 5 秒。单步诊断没有常驻 dispatcher。H00 与关闭 H01 时不修改上游阶梯，核心源文件未因这项需求改变。

## 有限时段和交互终端

这些变更全部在 `contrib/pisces-h01` 下，没有追加核心钩子。常规 dispatcher 的固定 5 秒延时和限时运行的 900 秒间隔分别作用在不同入口，禁止在同一身份叠加启动。

| 操作入口 | 上游行为和适配理由 | 证据 |
|---|---|---|
| [pisces-night](../deploy/pisces-night)、[pisces-wake](../deploy/pisces-wake) | 每一轮使用 `bin/thinkers step monolith` 保留原生上下文、工具和回执，进程外只持有当次授权、单调时钟、固定时刻和预留计数。原生常驻计时器会超出单次授权，因此该模式不并行启动 dispatcher | [唤醒与时钟](../tests/test_wake.py)、[实际中断测试](../tests/test_outage.py) |
| [local-run](../deploy/local-run) 的 `--offline-dialog` | 先核验原槽已关闭，再恢复原生身份，用 `thinkers start`、`bin/chat send`、responder 和 `thinkers stop --drain-timeout` 处理一条消息。新授权独立，原授权和旧检查点保持不变 | [跨启动测试](../tests/test_continuity.py)、[只读核对](../sandbox/night_review.py) |
| [资料](../pisces_h01/library.py)、[文件执行环境](../sandbox/execute.py) | 资料目录只读。笔记路径固定绑定既有工作区。可信控制器按事先确定的清单取公开快照，不把网络或控制描述符交给模型 | [近上限资料与文件](../tests/test_wake.py)、[科学阅读](../tests/test_science.py) |
| [扫码显示](../deploy/qq-scan) | 独立私有终端和官方客户端，不侵入旧桌面或让模型驱动键盘。现有数字账号不替换成机器人应用身份 | [空界面自检](../evidence/night/login.json)、[合成 PTY](../tests/test_qr.py) |
| [跨层整理](../sandbox/wake.py) 和 [私有对话](../sandbox/session.py) | 仅在有单步或单次对话硬限额时用上游 `bin/recap:59,664–669` 已有的 `ROLLUP_MAX_SEALS=1`，把额外封存留给后续。避免同次上下文跨层时挤占反馈机会 | [单步失败和复测](extended.md) |
| [只读摘要](../sandbox/night_review.py) | 对照每个检查点的原生轨迹、提示和 `usage/llm.jsonl`，按运行 ID 区分 Monolith 和其他调用，不启动第二个写者 | [逐轮计量](../evidence/extended/long-run.jsonl) |
| [登录状态](../pisces_h01/desktop_status.py) | 单独的官方客户端自检。固定窗口状态只供操作者检查，不能作为外发凭据或原生观察来源 | [真实空会话和合成按钮](../evidence/extended/screens.json) |
| [内存虚拟机](../deploy/kvm-lab) | 为上游 `tests/test_deploy_update.sh` 的真 UID 分支提供隔离 Linux root、Git 和 sudo。未给模型或测试进程新增宿主权限 | [失败和成功](../evidence/extended/guest-uid.json) |

## 共享时段、网页和 Slack

| 上游和扩展入口 | 适配与不变量 | 验收 |
|---|---|---|
| `thinkers step monolith`、`bin/shellm`、[focus.py](../sandbox/focus.py)、[one_shot.py](../sandbox/one_shot.py) | 前台运行器只发放时间与资源。整段共用提交次数，原生 FINAL 决定轮次结束，休息从封存后计算。每次 Bash 取得新的命名空间，禁止重复使用旧执行器 | [单轮 7 次、双轮间隔与硬上限](../tests/test_focus.py)，[回归结果](../evidence/private-dm/focus.txt) |
| [网页反馈](../sandbox/public_io.py)、[命令描述符](../pisces_h01/channel.py) | 搜索和打开共用每轮额度。原请求的结果回到同一轮的原生工具反馈。缺失和拒绝按原状态记录，展示块内及整轮剩余额度 | [读接口及额度](../tests/test_public_read.py) |
| [上游命名](../../../slack/src/headlong_slack/naming.py)、[原生投递](../../../slack/src/headlong_slack/outbound.py)、[受限控制器](../sandbox/slack_native.py) | 复用 `bin/chat`、responder、上游命名、游标、投递器和 delivery 轨迹。单次只开放已停止的控制器中最新的一个原生 chat 步骤。仅操作端将化名映射至已认证 DM。上游同时支持群和频道，故不直接开放全量 Slack 服务 | [独立会话链](../evidence/private-dm/receipts.json)，[测试](../tests/test_slack_native.py) |
| [外部边界](../sandbox/slack_gate.py) 和 [Slack API](../sandbox/slack_api.py) | 手动读取一页新私聊，无服务器入口、Socket Mode 或额外应用级令牌。令牌、游标、无正文的传输预留仅属于可信控制面。禁止旧历史重发 | [权限及网页加密](../tests/test_slack_pair.py)，[操作步骤](slack.md) |
