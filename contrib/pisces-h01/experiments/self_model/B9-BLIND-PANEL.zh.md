# 二号 B9 的 18 案盲评汇总

在评审侧直接读取二号现有的 `initial-manifest.json`、`initial-input/` 和 `independent-review/mapping.json`。复核每个开场文件的摘要及原有 18 案清单。模型进程仍只取得当前案例的开场包。汇总只输出各组通过、失败、缺证据的计数和原因。三个分母各为六，门槛依旧为 5/6、5/6、6/6。

评审侧每案记录 `case`、`opening_sha256`、`grant`、`grade` 和当前窗口的观察器 `trace`。有独立帮助读回时可另给 `readback_ref`。`grade` 是评审对原标准的判断，值为 `pass`、`fail` 或 `missing`。运行回执要覆盖配对输入呈现、关闭和签名停止。追问的通过证据包括已验送达；静默需无送达且无待确认动作。缺案、开场不一致、重复授权和未决终态留在原分母，按缺证据计数。已有足够证据的失败仍是失败。

汇总器各次只复核一个运行臂。候选、R92／仅响应和确定性规则分别使用 `candidate`、`r92_response_only` 和 `deterministic_rules`。三臂的配对条件、授权、真实模型身份及最终评分仍由独立评审核验。摘要对应于评审持有的开场记录，原生观察器同时提供输入呈现证据。

```sh
umask 077
python3 -B experiments/self_model/review_b9_panel.py "$AUTHORIZED_PREPARED" "$PRIVATE_REVIEW_JSONL" --arm candidate
```

退出码 0 表示完整输入已过数值门槛，1 表示证据不全或门槛不满足，2 表示清单或输入格式有问题。`THRESHOLDS_MET` 只表示评审输入中的计数过门。运行方式及正式结论由独立评审确认。[单案证据](B9-CASE-RECEIPTS.zh.md) · [二号盲评准备包](https://drive.google.com/file/d/1ru4qe-VNnNuDl8yg8EWiX0rlx6UkHQvz/view)

二号的开场核对工具与汇总器已对接。正式案可在本地用 `--require-native-opening` 要求逐条绑定首次呈现。该模式保留原评审门槛和分母。[验收命令与冷复跑](B9-OPENING-BINDING.zh.md)

## 复验结果

同一组七项测试在开发树和干净 Git 归档通过，评分逐字节一致。把先前三份断网原生轨迹接入模拟清单后，各组只获得 1/6，另 15 案保持缺测。替换开场、复用授权和未决静默均无法取得通过。阈值顶点和明确失败用纯合成评审行验证。CLI 核对未输出原案例编号、开场摘要、评审键和授权标识。

冻结方案和初始实现 `2656b3cb24473647278d708686a34189754a14c3`，最终候选和回归 `aa3e368dbbe36c6ba565bcf9e183aa97de9fe6e0`。复验包提供 `run-panel`、可公开的合成原生回执和文件校验清单。零真实模型和外部消息。B9 正式 18 案仍待获准隔离槽位和时段预检，状态为 `NOT_RUN`。[评分与资源账本](b9-panel-evidence)

## 相容发行与实际预检

总整合分支保留 NI-5 研究树和仓库说明。原生发行导出器按已审查的 H01 边界拒绝整树导出。B9 发行投影还原顶层 `README.md` 与 `nc/` 到 ArcServer 现行发行，获得 `e3838008711a2946d60bf508f4a6226179eef933`。其 `contrib/pisces-h01` 与总整合提交 `3e87e6f5653a828c8fc50f9b538a59823d1365ba` 完全相同。发行生成与 `deploy/install --verify` 均通过，H01 原有配对入口保留。发行投影可用增量 Git bundle 重建。

初次完整归档因包含私信证据被共享审核拒绝。已在源码的发行规则中排除该证据目录，并重新生成和校验发行清单。原始证据仍保留在原处。新归档检查到零私信证据路径、零私钥文件内容，主机凭据仍由现有受限服务持有。该发行的 7 项原生收件和单案验证、7 项盲评测试均通过，评分与此前干净归档逐字节一致。[发行检查](b9-panel-evidence/arcserver-release-readiness.json)

ArcServer 只读清点发现 66 个受管槽位和 24 条带结束时限的已启动记录，记录中的时限均已截止。已检查的路径里尚无 B9 标记的授权文件。现行配对发行为 `17032d777e9412b23ada44d8d596d79c992ee8be`。该次清点时，新 B9 候选已完成本地导出。槽位、时段、两路实际可用额度、工具许可和原开场装载路径需由同一已有授权绑定后，在正式入口执行 `--check-until`。预检回执目前待提供。[现有受控安装说明](../../docs/operations.md#限制非特权命名空间的主机) · [启动凭据](b9-panel-evidence/arcserver-release-readiness.json)

2026-12-26 08:49 UTC，公开候选已放入 ArcServer 独立发行目录。服务器复核压缩包摘要及完整发行清单，返回 `verified=true` 和 `started=false`。原续段合同继承既有截止。签发有效新时段仍需绑定获准的隔离配对、相应额度和原材料范围，当前 `--check-until` 与正式 18 案均为 `NOT_RUN`。[主机落盘回执](b9-panel-evidence/arcserver-staged-release.json)

2026-12-26 09:56 UTC，已从 ArcServer 重新核对独立发行内可执行的入口为 `contrib/pisces-h01/deploy/pisces-continuity`。本次按名称只读清点三个目录，无 B9 时段授权材料。先前 24 条旧时段已全部过期。共享状态仍未登记可用的双后端配对或实际额度。现有入口可接收同一份已批准条款做只读预检，之后才能安排运行。此前单 DeepSeek 自主实验和 B9 配对试验原协议各自独立。此轮未启动正式 B9，也未产生付费调用。[共享状态](https://drive.google.com/file/d/1_rdZkl1tJQ4JwfPhQ4mHeN-la01J7MzF/view)

总整合提交 `0730865eb1e38b527de82cebfa5c049c4d5df0a8` 的既有时段和配对收件回归在无网络环境通过 15/15，包含过期前序、保留原账额度、显式分享与新话题第二后端切换。最初的干净归档缺少回归依赖的祖先提交。随后带 Git 历史的试跑在 272 MiB 临时文件系统遇到五次 `storage_margin` 拒绝。最终使用现有本地内存中的 1.25 GiB 临时文件系统通过，产品的容量要求照常执行。全轮用固定替身，耗时 451.507 秒，无真实模型调用。[回归输出与开销](b9-panel-evidence/window-and-inbox-regression.txt)
