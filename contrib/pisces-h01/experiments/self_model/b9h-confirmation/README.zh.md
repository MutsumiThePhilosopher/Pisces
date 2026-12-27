# Pisces v0.3 E0 · B9H 隔离执行与效果读回

基线为总整合 `286575c7a623e5b38661ddea43eda0fcebd615b4`。本轮覆核 B9H 的冻结输入、发行重建、独立效果审阅及安全收尾，复用 ArcServer 已有受限 SSH、原生 H01 Journal 和单 DeepSeek Flash 账本。

| 验证项 | 实测 |
| --- | --- |
| 两臂主机发行 | 控制 `0c330a7339bc4e2c2f75c3564210cdb5e24b2b11` 和候选 `5060766d42b7ec205c416674d17f1ae15b570363` 从发行基线 `ed0664a0` 逐字节核验。两份清单各 5,693 项。 |
| 开场及零费用预检 | 冻结清单 `113b2ed3b359ae418107786fb8a3e66cb3844bcb6033cafa3993b8b5f68e09ff`。三案两臂 6/6 均取得签名重放及实际附件数，外部模型调用 0。 |
| 派送与回执边界 | 本地真实系列控制器配合零成本负对照验证六槽，拒绝篡改开场、跨批访问、关闭付费、未决账单、重复启动、租约过期及篡改效果。公开入口隐去配对臂别。 |
| E0 工程回归 | 23 项恢复、权限、人工停止及账本检查，8 项原生工具、副作用、超时、收件并发及预算到达检查，合计 31/31。测试使用合成输入和断网运行环境。 |

租约为 2026-12-27 06:02:00–07:02:00 UTC，最多六槽、每槽 120 秒和三次许可。峰值 ¥2.94912 从此前分配给二号的额度中约束。共用账户峰值上限 ¥50。激活时已占峰值 ¥44.40064，其中本批 ¥0，未决 0。旧 B9/B9C 仍为关账只读。二号负责冻结槽位的真实模型运行及独立盲评。

在相同受限 SSH 别名下使用以下命令。槽位按 `b9h-next` 的实时值替换，对应开场使用二号冻结的原始 JSON。断线后用只读回执检查原槽位，以免误投。只读效果需与已关闭槽位的授权、试验号、原开场和签名摘要匹配。

```sh
ssh "$ARC_B9" b9h-next
ssh "$ARC_B9" b9h-preflight B9H-N01-1 < B9H-N01.json
ssh "$ARC_B9" b9h-run-synthetic B9H-N01-1 < B9H-N01.json
ssh "$ARC_B9" b9h-receipt B9H-N01-1
ssh "$ARC_B9" b9h-effect-review B9H-N01-1
ssh "$ARC_B9" b9h-help-evidence B9H-N01-1
```

本地可从仓库根目录运行 `python3 -B contrib/pisces-h01/experiments/self_model/b9h-confirmation/check_gate.py /path/to/frozen-openings`。使用已审核的系列控制器 `a8910114`，完整克隆应包含该历史提交或获取 `codex/pisces-b9h-control`。受限入口仅允许现行冻结命令，真实发送权限为空。

E0 的工程验证成功，真实模型端到端仍单独计分。B9H 用来验证附件链路与取证改善，E2 仍需新的独立确认集和原 5/6、5/6、6/6 门槛。E1 的真实个人历史接入仍需原保管方提供可核验的发生时间映射、获准的签名 Journal 副本与现行许可核验入口。本轮未使用个人资料或正式部署权限。

[本轮原始记录](evidence) · [冻结合成开场](https://drive.google.com/file/d/1VSdbk4bHIDF3MDNAgzs7PqqX1i9BTliV/view)
