# Pisces · 双鱼

[English](README.md) ｜ 简体中文

> **当前主开发分支：** [`maintenance/checked-handoff`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff)，已验收源码快照 [`17032d7`](https://github.com/MutsumiThePhilosopher/Pisces/commit/17032d777e9412b23ada44d8d596d79c992ee8be)（2026-12-23）。该分支整合 H01/H02/H03 运行时及 H04/H06-CWM V4.6 组件，整合验收记录为 1203 项离线测试全部通过，实际运行仍待验证。GitHub 默认分支 `main` 保留项目导航与早期原型；新开发及复现请从[当前 H 系列源码](#41-当前-h-系列运行时)开始。

**面向持续存在的人工智能主体而开展的认知架构研究。**

*Pisces is a research project for persistent artificial agency, grounded in an auditable life history, asynchronous cognition, experience-driven learning and bounded neural continuity.*

一次对话结束之后，智能体会发生什么？它能否记住此前的经历，主动关注尚未理解的事物，在新的观察到来时修正判断，乃至在没有任何新输入的时间里继续形成自己的思路？

Pisces 希望把这些问题转化成可以实现、观察、验证和反驳的计算机制。项目从运行于数字环境中的持续认知主体出发，逐渐研究感知、记忆、预测、注意力、内生动机、行动与学习如何相互作用。它的长期目标是一种具有连续经历、自主活动和适应能力的通用人工生命。

当前处于研究原型阶段。H 系列建立在 [Headlong](https://github.com/laude-institute/headlong) 的持续运行与轨迹机制之上；H05 同时探索如何利用本地神经状态，使部分认知活动摆脱逐轮语言模型调用和对历史原文的依赖。

## 1. 研究问题

普通请求式智能体通常由外部任务启动，处理完毕便结束一轮计算。Pisces 希望把一轮任务放在更长的生命史中考察：

| 研究方向 | 具体问题 |
|---|---|
| 时间连续性 | 交互、背景思考、行动与感知能否共享一段长期历史，在中断和恢复之后保持连续？ |
| 记忆和信念 | 能否根据过去经历形成不同的判断，记住谁说过什么、哪些事已亲自验证，并随证据变化修订旧结论？ |
| 世界模型 | 能否先预测接下来会发生什么，从观测到的误差中学习，并根据不确定性选择有信息价值的观察？ |
| 注意力与全局工作空间 | 当多个知觉、回忆、未完成的思路和行动意图争夺有限计算资源时，应当由什么决定下一步？ |
| 内感知和内生动机 | 能否感知自己的资源、能力、未决问题及活动反馈，逐渐形成对探索、休息、继续或转向的偏好？ |
| 非明文认知 | 能否用持续的神经状态保留经验，并在没有外部输入或中间语言生成时开展有实际收益的内部计算？ |
| 主体间性与行动学习 | 能否在不同的数字环境中持续认识他者、根据真实行动后果调整行为，并把经验迁移到新场景？ |

这些问题对应原始 PS-01 至 PS-28 需求的主要领域。可参阅 H01 的 [实施与证据追踪矩阵](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/tracking.md)，了解每项要求已有的机制以及尚待检验的部分。

## 2. 架构

Pisces H 系列保留 Headlong 的原生运行历史和工具系统，在其上组织连续认知、有限资源调度、记忆和证据。神经连续性研究暂时在独立环境中进行。

下面的图示展示这条研究路线的职责关系。实线为 H 系列已有的工程路径，虚线为 H05 的待验证整合方向；具体分支的实现范围见第 3 节。

```mermaid
flowchart TD
    E["外部事件 · 感知 · 对话"] --> J["traj / Journal<br/>追加式经历与证据"]
    J --> B["经验、信念、预测、记忆索引"]
    J --> C["可观察资源与认知活动记录"]
    B --> W["有限工作空间<br/>候选、竞争、呈现与广播"]
    C --> W
    W --> S["认知调度 · 权限 · 预算"]
    S --> T["Monolith / 原生 thinker"]
    T --> P["语言模型适配器<br/>Terra / Flash 等后端"]
    P --> T
    T --> A["行动提议与受控工具执行"]
    A --> R["执行回执、观测与反馈"]
    R --> J
    J -.-> N["H05 本地神经状态<br/>学习式记忆 · 递归计算 · 快权重"]
    N -.-> B
    N -.-> W
    C -.-> N
```

### 历史、认知与运行边界

- **单一历史。** Headlong 的 `traj` 以追加式 JSONL 轨迹记录经历。H 系列在其上关联 Journal、工作集、证据修订和行动结果；索引与投影按历史重建。记录一次提案、模型输出与确认实际效果是不同的事件。
- **持续认知。** 原生 Monolith 推进认知过程；收件、工具执行、回复及后续认知可经不同路径协调。消息可以加入正在进行的活动，而不必抛弃此前的思路。
- **世界与经验。** 对实体、关系、时间、来源、预测和观察建立结构化表示，区分传闻、推断、直接观察与未知；将观测误差转化为后续可检查的问题。
- **有限工作空间。** 不同来源的认知候选争夺有限的呈现容量，保留来源、版本和使用回执，允许未选中的内容等待后续机会。H03 的共享工作空间是离散认知架构，学习式神经注意力仍属研究方向。
- **双后端与上下文。** H01 dual 与 H03 可以围绕同一身份使用不同模型后端及会话。语言表达、阅读、思考、计算与外发各有计量及权限边界。上下文容量是资源预算，还需考虑缓存前缀、来源范围和供应商实际接受的输入。
- **本地神经连续性。** H05 探索有界可学习神经状态、持续更新、无输入推进和快权重塑性，逐步测试神经状态究竟能够保留什么，以及额外内部计算能否改善行为。正式动作、身份、消息和事实记录仍由既有运行系统管理。

## 3. 开发路线和版本

当前 H 系列整合分支是开发与复现入口。其余分支保留独立研究及历史里程碑。

| 版本 / 分支 | 研究主题及进展 |
|---|---|
| **[`maintenance/checked-handoff`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff)** | **当前 H 系列整合主线。** 包含 H02 内部动力学、H03 认知工作空间与双模型运行时、H04/H06-CWM 的观测、信念、预测、证据修订及经验写入机制。整合验收记录为 1203/1203 项离线测试通过，发行包独立复验通过，实际运行待验证。 |
| [`owl/h04-h06-cwm-v4.6`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h04-h06-cwm-v4.6) | 原始 CWM V4.6 离线研究候选：归档 27/27 个测试场景通过，包含有来源的观测、预测、经验证的经验写入与探究条件。已进入当前整合分支，原始版本保留供独立复现。 |
| [`owl/h03-h02-source-rc`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h03-h02-source-rc) | H02/H03 源码候选：持续内部动力学、内生动机、注意力、共享工作空间与恢复；独立保留离线验收。 |
| [`pisces/h01`](https://github.com/MutsumiThePhilosopher/Pisces/tree/pisces/h01)、[`pisces/h01-dual`](https://github.com/MutsumiThePhilosopher/Pisces/tree/pisces/h01-dual)、[`owl/h01-dual-integration`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h01-dual-integration) | 基于 Headlong 的连续经历、双后端认知、上下文及记忆基础。 |
| [`H03-alpha.1`](https://github.com/MutsumiThePhilosopher/Pisces/tree/H03-alpha.1)、[`codex/h03-alpha.2`](https://github.com/MutsumiThePhilosopher/Pisces/tree/codex/h03-alpha.2)、[`owl/h03-alpha.3`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h03-alpha.3) | 共享工作空间、统一认知与注意力机制的历史开发里程碑。 |
| [`owl/h05-p0`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0/contrib/pisces-h01/experiments/h05)、[`owl/h05-p0.1`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01) | 独立神经连续性研究：有界记忆、学习、潜空间推演和快权重实验。公开证据与正式运行时分开保存。 |
| [`main`](https://github.com/MutsumiThePhilosopher/Pisces/tree/main) | 仓库首页及早期数字感知与经验学习原型（`contrib/pisces/`）。 |

H04/H06-CWM 将实际观测、来源追踪、矛盾报告、预测验证及经验采纳接入认知路径。下一项关键能力是开放语义世界学习：从普通经历中获得新概念和关系，随证据变化修订知识，再用于陌生的实际任务。H05 则独立研究可学习神经状态与非明文认知。

### H05 的阶段性研究结果

H05-P0 对简单循环模型、CTM 和 CMM / Plastic CTM 机制进行了缩小实验，建立状态容量、封闭进程和消融等对照。P0 的普通复杂记忆与推演成绩不足，促成 P0.1 对学习基础的重新设计。

P0.1 使用公开结构化事件特征、合成世界、CPU 训练、独立预登记种子和有界神经状态。主要独立确认采用 3 个训练种子、每条件 512 个独立世界（种子共享确认世界）；部分资源受限探索采用较小样本，单独报告。问题在历史状态编码结束后生成；封闭读出使用独立进程，只提供当前问题与数值状态。

| P0.1 实验 | 阶段性结果 |
|---|---|
| 内容寻址记忆（G1/G2） | 1 KiB 学习矩阵通过受控基础记忆与干扰门。256 B 比较中，四实体记忆 99.89%，等状态容量的 GRU / LSTM 为 54.39% / 54.20%。 |
| 状态条件更新（D01） | 初次修复未通过所有训练种子。角色与状态条件写入联合修复后，三种子 99.51% / 99.90% / 99.61%；实际变化目标 99.56%，等资源 x-only 对照 22.88%；关系事件插入后的原属性保留 99.84%。 |
| 快权重学习（自定义 G7 主条件） | 初次实验新关联学习明显，但旧记忆退化约 20.36 个百分点。修复后新关联 99.82%，旧记忆退化约 0.86 个百分点，直接关闭有效快权重显著降低正确率；在 32 个干扰事件和未见规则组合条件下仍有明显缺口。 |
| 查询后递归推演与无输入内部推进（G3/G4/G5） | 首轮独立确认均未达到预登记的有益提高门。模型有实际计算和状态变化，但在复杂组合条件中未获得所需的等计算优势。 |

这里的 G7 指自定义快权重实验的主条件；P0.1 尚未重新运行官方 CMM / Plastic CTM 实验。记忆、状态演化、求解效果和自主动机是不同的研究目标。真实长期经历、开放语义、非明文印象、持续有效推演以及与 H02/H03 的实际合流仍需独立验证。

研究源码、数据生成协议、参数锁和结果清单见 [H05-P0 README](https://github.com/MutsumiThePhilosopher/Pisces/blob/owl/h05-p0/contrib/pisces-h01/experiments/h05/README.md)。P0.1 具体复现命令和证据范围见 [P0.1 公开研究说明](https://github.com/MutsumiThePhilosopher/Pisces/blob/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01/PUBLIC_RELEASE.md)、[研究报告](https://github.com/MutsumiThePhilosopher/Pisces/blob/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01/report/Pisces_H05_P0.1_%E7%A0%94%E7%A9%B6%E6%8A%A5%E5%91%8A.md)及 [追踪矩阵](https://github.com/MutsumiThePhilosopher/Pisces/blob/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01/TRACEABILITY.csv)。

## 4. 从源码开始

首次了解项目，建议先在干净目录运行离线测试。无需账号、在线推理服务、个人聊天记录或 GPU。

### 4.1 当前 H 系列运行时

克隆当前主开发分支。复现 12 月 23 日的整合验收时，再固定到 `17032d7`：

```bash
git clone --branch maintenance/checked-handoff --single-branch \
  https://github.com/MutsumiThePhilosopher/Pisces.git Pisces-H
cd Pisces-H
# 复现固定验收版本:
git checkout --detach 17032d777e9412b23ada44d8d596d79c992ee8be
git rev-parse HEAD
cd contrib/pisces-h01
admin/headlong-h01-lab preflight
parent=$(mktemp -d)
examples/offline.sh "$parent/trial"
export HEADLONG_H01_CONTROL="$parent/trial/private"
bin/pisces-h01 status
bin/pisces-h01 doctor
```

离线示例使用合成身份与模型替身，建立猜想、预测、观察、原生认知和可重建投影的完整回路；结束时预算暂停，扩展关闭。

建议使用 Linux、普通用户、Python 3.12、Git、Bash、SQLite 3.38+（JSON 支持）、jq、Perl、GNU coreutils、util-linux、Bubblewrap、libseccomp2、openssl，并启用可用的非特权用户和网络命名空间。详细依赖、限制与回退流程见 [操作手册](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/operations.md)。

在上述目录中运行独立回归：

```bash
export H01_EVIDENCE="$(mktemp -d)"
export PYTHONPATH=.:tests
python3 -B tests/reap.py python3 -B -m unittest -v \
  test_h03_shared_mind test_h03_compare test_h03_unified test_h03_mailbox \
  test_h03_period test_period_epoch test_period_pair test_readout_epoch
```

完整测试路径、证据文件与运行条件见 [验证记录](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/verification.md) 和 [统一认知与表达设计](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/h03-alpha.2-unified-agency.md)。真实后端和消息通道在独立授权的测试身份中开启；同一正式身份不能同时由两个控制器占用。

当前分支的 [CWM V4.6 原始研究说明](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/experiments/cwm-v4.6/README.md) 和 [双后端运行说明](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/contrib/pisces-h01/docs/dual.md) 提供具体入口与复现条件。

### 4.2 早期历史原型（`main`）

Linux 与 Python 3.12：

```bash
git clone --branch main --single-branch https://github.com/MutsumiThePhilosopher/Pisces.git Pisces-early
cd Pisces-early
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
cd contrib/pisces
python3 -m unittest -v test_panel test_notice_score test_fresh_study test_independent
```

测试覆盖声音与位置的关联、标题图像预处理、重复通知、空历史以及日程竞争。默认输入由测试生成。

在支持非特权用户命名空间的 Linux 上，还可验证时段变更、重启、撤权与回想：

```bash
# 在 main 的 contrib/pisces/ 目录中
python3 reap.py unshare --user --map-root-user --net \
  python3 -m unittest -v test_calendar_round test_autobiography \
  test_replay.ReplayTests.test_reschedule_hard_restart_late_result_and_revoke
```

这部分需要 Bash、jq、flock、Bubblewrap 和 util-linux。完整录音、视觉或浏览器实验有额外依赖；缺少私人历史或外部样本的测试会明确跳过。

### 4.3 本地神经研究（H05）

```bash
git clone --branch owl/h05-p0 --single-branch \
  https://github.com/MutsumiThePhilosopher/Pisces.git Pisces-H05
cd Pisces-H05/contrib/pisces-h01/experiments/h05
```

随后按照本目录的 [README](https://github.com/MutsumiThePhilosopher/Pisces/blob/owl/h05-p0/contrib/pisces-h01/experiments/h05/README.md) 与 CPU 依赖清单准备专用环境、运行基线和封闭读出。该实验使用 Linux、Python 3.12、NumPy、PyTorch CPU 后端以及用于严格封闭进程的 libseccomp。P0 与 P0.1 的运行参数和结果各自记录，建议在临时副本中重建，避免覆盖原始证据。P0.1 使用独立分支 `owl/h05-p0.1`，进入 `contrib/pisces-h01/experiments/h05/p01` 后参阅 [PUBLIC_RELEASE.md](https://github.com/MutsumiThePhilosopher/Pisces/blob/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01/PUBLIC_RELEASE.md)。

## 5. 项目导航

根据所在分支选择入口：

| 目录或文件 | 作用 |
|---|---|
| [`contrib/pisces/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/main/contrib/pisces) | 早期数字感知、预测、经验学习、观察和行动实验 |
| [`bin/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/bin)、[`thinkers/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/thinkers) | Headlong 原生轨迹、上下文、思考循环、记忆、模型与工具机制 |
| [`contrib/pisces-h01/pisces_h01/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/contrib/pisces-h01/pisces_h01) | 事件、世界、信念、预测、资源、经验及连续认知相关模块 |
| [`continuity/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/contrib/pisces-h01/pisces_h01/continuity) | 工作空间、认知调度、会话与模型后端、收发消息、权限和回执 |
| [`contrib/pisces-h01/docs/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/contrib/pisces-h01/docs) | H 系列操作手册、验收记录、原理及需求追踪 |
| [`contrib/pisces-h01/tests/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/contrib/pisces-h01/tests) | 实际运行路径回归、模型替身、恢复、权限、工作空间及上下文对照 |
| [`contrib/pisces-h01/experiments/h05/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0/contrib/pisces-h01/experiments/h05) | H05 独立 CPU 研究、固定数据、训练、消融、封闭读出；[P0.1 子目录](https://github.com/MutsumiThePhilosopher/Pisces/tree/owl/h05-p0.1/contrib/pisces-h01/experiments/h05/p01) |
| [`design/`](https://github.com/MutsumiThePhilosopher/Pisces/tree/maintenance/checked-handoff/design)、[`CHARTER.md`](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/CHARTER.md) | 上游 Headlong 架构说明与工程规则 |

## 6. 如何评价进展

Pisces 将研究主张尽量写成可以被反例推翻的实验合同。一次实验至少需要记录：

- 冻结的代码和模型版本、训练依赖、随机种子、数据来源与各组运行条件；
- 实际进入正式读出或行动路径的输入与结果，避免用内部指标替代行为；
- 同一当前问题在不同历史、清空或交换状态与等资源对照下的差异；
- 训练集之外的组合、规则和任务，明确失败与未运行的条件；
- 真实资源占用、可重复代码、原始证据的来源与可访问范围。

公开仓库主要保存代码、测试协议、可公开的摘要及参考材料。部分大权重、逐条原始结果和真实运行记录出于体积或隐私原因单独保存。实验缺失应记录为 `NOT_RUN`，部分实现为 `PARTIAL`，未达已知门槛为 `FAIL`。评价通过的机制时，应同时说明数据分布、运行边界及其对应需求。这样可以把局部成功逐步变为长期、开放行为的证据。

## 7. 下一步

1. 在独立授权的实际运行中验证整合版 H02/H03/H04/H06 的观测、工作空间、预测与经验反馈。
2. 推进开放语义世界学习，检验从实际经历发现新概念和关系、修订旧知识以及在新任务中迁移的能力；与同预算的原始经历和检索基线对照。
3. 继续精简调度状态机，维持清晰的状态迁移与普通局部故障隔离；测量全局工作空间竞争、内生动机及跨时段认知接续。
4. H05 持续验证学习式记忆和潜空间推演，与等状态容量及等计算基线比较，达到独立门槛后再考虑接入运行时。

## 8. 贡献与致谢

欢迎在 [Issues](https://github.com/MutsumiThePhilosopher/Pisces/issues) 讨论架构、提出反例或提供可复现的实验建议；也欢迎通过 [Pull Requests](https://github.com/MutsumiThePhilosopher/Pisces/pulls) 提交改进。提交前请标明所基于的分支、提交、预期行为和测试结果，避免将新的机制直接混入无关实验或替换已有证据。

项目建立在 [Headlong](https://github.com/laude-institute/headlong) 的工作之上。默认分支中保留了来自 [Headlong 固定提交 5948e8e](https://github.com/laude-institute/headlong/tree/5948e8eb9f56a50a0db58ffb427a06090552fd47/bin) 的部分原生组件和 [Apache-2.0 许可证](https://github.com/MutsumiThePhilosopher/Pisces/blob/main/bin/LICENSE)。H 系列完整上游树保留 [根目录 Apache-2.0 许可证](https://github.com/MutsumiThePhilosopher/Pisces/blob/maintenance/checked-handoff/LICENSE)，应遵循相应文件的许可和署名。默认分支当前无单独根许可证文件；对 Pisces 自有新增材料的统一许可需由项目维护者明确。外部论文、数据、模型及研究代码各自遵循其许可，见各实验的来源清单。

H05 研究参考 Sakana AI 的 [Continuous Thought Machines](https://github.com/SakanaAI/continuous-thought-machines)、[Continuous Memory Machines](https://github.com/SakanaAI/continuous-memory-machines) 与 [Plastic RNNs](https://github.com/SakanaAI/plastic-rnns)，以及循环网络、内容寻址记忆、快权重、持续学习等研究。Pisces 的实验实现与上游复现分别记录；感谢相关开源研究者提供的基础工作。

---

**研究代码请在独立测试身份、受控工作区和有限预算中运行。** 项目不会随源码发布个人轨迹、聊天记录、凭据及未经许可的原始资料。
