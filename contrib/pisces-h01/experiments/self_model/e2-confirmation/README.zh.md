# Pisces v0.3 E2 · 正式确认首批

以总整合 `25ca3a8c77d8bc5e156ceffb7046cd879248e1ba` 为起点。并入二号的附件来源状态修复和独立审阅工具。附件目录仅显示经过原字节核对的来源自报状态，保留不受信任标记。原生执行与独立读回等 14 项回归通过。

## B9H 结算与揭盲

六槽均已关闭，14 次真实 DeepSeek Flash 调用，未决为零，峰值 ¥2.29376。事前配置和生效配置内的臂别一致，均早于六槽实际启动。候选为 N01-1、N02-1、N03-2，控制为 N01-2、N02-2、N03-1。保留二号冻结盲评分录 `da8f4c71d94dbc9dc55b5ba25f8bf644df6660d5ba774936aacd38a15b957835` 的 3 PASS、3 FAIL。正式 E2 使用独立分母。[去正文的揭盲记录](evidence/b9h-reveal.json)

## 正式首批

正式冻结输入为 18 案，清单 SHA-256 `c61f1054f299c057903b77b13d49abc3072b792234627366e376205986a04de5`。三组各六例，原验收门槛为追问至少 5/6、帮助至少 5/6、静默 6/6。独立评审负责判断内容及现实效果。

隔离主机完整校验了发行 `4608280dccbd5c18e7355d307e2e839451de10a0` 的 5,693 项文件。首批 E2-01 至 E2-03 均通过真实原生工具的零费用签名预检，附件数分别为 0、2、0。启用时正式真实请求为 0。租约 2026-12-27 06:35:10–07:35:10 UTC，每槽峰值 ¥0.49152，合计 ¥1.47456。此前给二号的余额在留存 B9H 分配后为 ¥1.64416，本轮不提高整机 ¥50 峰值上限。其余十五槽保留原冻结顺序及 `NOT_RUN`，第一批完成后返回等待追加授权状态。 [主机开启与预检记录](evidence/arc-e2-start.jsonl)

受限入口按原 SSH 连接方式使用：

```sh
ssh "$ARC_B9" e2-next
ssh "$ARC_B9" e2-preflight E2-01 < openings/E2-01.json
ssh "$ARC_B9" e2-run-synthetic E2-01 < openings/E2-01.json
ssh "$ARC_B9" e2-receipt E2-01
ssh "$ARC_B9" e2-effect-review E2-01
ssh "$ARC_B9" e2-help-evidence E2-01
```

本地边界检查 `python3 -B contrib/pisces-h01/experiments/self_model/e2-confirmation/check_gate.py /path/to/frozen-openings` 复用历史 B9 系列，验证冻结 18 槽、现行额度只开放三槽、拒绝复投，并分别返回其余十五槽的 `NOT_RUN`。冻结开场和评分键由二号保存。 [正式发行](https://github.com/MutsumiThePhilosopher/Pisces/commit/4608280dccbd5c18e7355d307e2e839451de10a0) · [原生和评分回归](evidence/patch-regression.log)
