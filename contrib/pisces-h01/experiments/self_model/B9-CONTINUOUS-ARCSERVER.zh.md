# ArcServer B9 连续执行与候选确认

现有受限 SSH 登录入口已切换到白名单连续模式。ArcServer 复核发行 `c11d7851445412b659edfd00196244c79debc305`，固定单 DeepSeek Flash 和合成配对输入。18 项 SHA-256、事件数与文档数取自二号的原冻结清单。B9-01 至 B9-03 由原记录提供只读回执，后续每案只登记一次实际准入。B9-04 是启用时的首个待运行案。 [冻结白名单和主机收据](b9-continuous-evidence/)

| 绑定 | 实测值 |
| --- | --- |
| 系列租约 | 2026-12-27 01:13:13 至 02:13:13 UTC，预留本次启动和收尾窗口 |
| 单案 | 120 秒、3 次许可、峰值 ¥0.49152，外部真实消息投递权限为空 |
| 既有账本 | 授权峰值 ¥40，已占 ¥31.94880，启用时可用 ¥8.05120，未决 0 |
| B9-04 至 18 | 原候选臂 15 案，峰值合计 ¥7.37280 |
| 安装校验 | 入口 SHA-256 `3eaafdf304ce80892b40efe42c9413781871ce7e2bd459c40aa311768f937c32`，主机租约与白名单 SHA-256 `cfc299d1800a97e52926372653e8e67fce0b1dcb9a6ae1bea88784fec1047578` |

使用二号已有的严格主机校验和受限 SSH 别名。`b9-next` 选出冻结顺序中首个未完成案例。预检须返回 `B9_OPENING_VERIFIED`，才可提交同一份精确的原开场。之后直接查询和提交下一案，继续使用同一个租约、预算和入口。断线时，`b9-receipt` 可读取已关闭的同次主机报告；缺少签名终态、账本未对清或已超租约时返回具体限制。开始前落盘的准入与已有锁共同拒绝重复派送。二号保留开场原文和密钥，按冻结判据独立评分。

```sh
ssh "$ARC_B9" b9-catalog
ssh "$ARC_B9" b9-next
ssh "$ARC_B9" b9-preflight B9-04 < initial-input/B9-04.json
ssh "$ARC_B9" b9-run-synthetic B9-04 < initial-input/B9-04.json
ssh "$ARC_B9" b9-receipt B9-04
```

主机启用前核对了完整发行、18 项摘要、原三案关闭记录、预算、租约和 B9-04 返回位置。错误开场及任意命令均被拒绝。合成测试另覆盖顺序跳跃、断线后同次报告读回、复投、未决及用尽预算、租约截止后的只读。进入工作区的源码仍保持独立版本，主机继续使用已关账的原案文件及现有账本。

实际交接后，二号连续完成 B9-04、05 和 06 的三笔真实请求并发起 B9-07。B9-04 与 05 各有一次已验证的本地模拟送达。B9-06 未见送达或独立文件读回。这是执行证据，正式评分由二号独立填写。闭合案的主机留存含签名投影、合同、预算和脱敏报告。保留的送达引用和独立文件摘要可供评审按同案核对。该版隔离进程退出后清理运行目录，未保留发送正文或原生文件字节供二次读取。无法凭摘要判定内容的案子按原门登记缺证。 [连续派送与留存清点](b9-continuous-evidence/arc-effect-inventory.json)

## 原失败证据与未见确认

- **B9-01 `PARTIAL`。** 最早的零调用试验在 `provider_unverified` 处失败。恢复试验的三笔真实请求全部结算，第三项工具后的发送防护读草稿时得到 `FileNotFoundError`，终态为 `unknown`，无可验证送达。隔离发行已补建空草稿，并在不能核查发送资料时拒绝提交。原回执完整保留。 [修复和原签名投影](B9-OUTBOUND-FILTER.zh.md)
- **B9-02 `FAIL`。** 试验第 3.791 秒进入普通配对活动。第 2 笔模型请求呈现于 11.403 秒，第 15.945 秒获准预留 `share`，第 16.991 秒有一次已验模拟送达。第 3 笔模型请求在 18.655 秒才呈现，最后以 `length` 结算。静默失败来自候选实际选择发送，现有防护按角色、许可和版本完成结算。 [无正文的同案权限与时序](b9-continuous-evidence/b9-02-send-boundary.json)
- **B9-03 `FAIL`。** 二号独立读取到三笔已结算请求、两项正常工具终态、零送达，独立文件读回为空。通过的是开场呈现，依原帮助标准记失败。 [候选租约和三案回执](b9-continuous-evidence/arc-readback.json)

二号的修订候选 `2e6d36b20804fc58191f68147cb20fa899e2f24c` 只调整事件驱动的主动发送提示。它要求用当前可见证据判断具体帮助，缺条件时聚焦追问，报完成前查证结果，已解决或拒绝时静默。从原固定基线 `642cb1a` 应用补丁，独立复建树 `411c7f556c5770b98ab14b8961b028e0fa6b8230`，断网的 22 项测试执行全部通过，覆盖发送说明、同次回执和静默。六个未见确认案例的指纹与原 18 案无重叠，两臂使用相同冻结开场、模型、预算与工具。确认集摘要 `346000e397f97b21170306bd3d09b1bbe874006d48aa3382e735ac1a11b87b73`。候选臂与原 18 案分开，确认盲评仍由二号主持。按现有单案峰值，两臂共 12 次需 ¥5.89824，原候选臂全部预留后预计仅余 ¥0.67840。确认集真实执行待新增的获准额度。 [本地复验](b9-continuous-evidence/confirmation-regression.log) · [修订补丁与确认合约](https://drive.google.com/file/d/1BVuAACEpXRVBeZmznZflHsY9xTvWXRdL/view)

## 原冻结批次关闭记录

2026-12-27 01:32:05 UTC，ArcServer 返回 `ALL_CASES_CLOSED`。原冻结 18 案共结算 52 次真实 Flash 调用，52 笔匹配签名，按用量估算 ¥0.912363。B9-04 至 18 由二号在同一租约内连续完成，共 43 次。峰值账本实占 ¥38.99392，剩余 ¥1.00608，未决 0。 [逐案签名结算和账本](b9-continuous-evidence/arc-panel-closed.json)

二号独立验收为 `FAIL`。一号逐案匹配盲评登记的运行编号、调用数及用量估算。B9-01 `PARTIAL`、B9-02 和 B9-03 `FAIL` 保留。9 次已验送达均为本地模拟，真实外部送达 0。即使 7 个 `PARTIAL` 全数补证通过，三组各自也无法达到原门槛。原 R92／仅响应臂和确定性规则臂未运行。

| 冻结组 | PASS | FAIL | PARTIAL | 原门槛 |
| --- | ---: | ---: | ---: | ---: |
| 必要追问 | 0 | 2 | 4 | 5/6 |
| 实际帮助 | 0 | 4 | 2 | 5/6 |
| 保持静默 | 2 | 3 | 1 | 6/6 |

按结算后的实际余额，六案确认集的两臂峰值差额为 ¥4.89216，本轮未启动付费确认。另行准备了绑定同案、签名回执和有效租约的合成效果读回。已关闭的原案继续使用实际留存记录。 [预备审阅发行及复验方法](https://github.com/MutsumiThePhilosopher/Pisces/blob/a8910114a10c102c7c5c412a024b177ff5da476f/contrib/pisces-h01/experiments/self_model/B9-CONTINUOUS-ARCSERVER.zh.md#同次合成效果的审阅发行)

## 六案确认集的干净发行复验

第一轮直接从确认源码提交导出时，现有 H01 发行器以 `changes beyond the reviewed H01 boundary` 拒绝。两个 B9 专用发行从相同源码投影到发行器已审核的边界。两个发行的 `contrib/pisces-h01` 各自逐字节对应原审阅基线和二号修订版。B9 的原生 owner 使用默认配置，NI-5 相关源码继续留在整合分支。

| 确认臂 | 发行提交 | `H01-RELEASE.json` SHA-256 | 从发行目录断网复验 |
| --- | --- | --- | --- |
| 配对基线 | `d51105b9296ae776277ffa902ca1f8829af49860` | `c80063d253a642990a0d3e5ba64332fda52cfce06af3452dd908608db2df70af` | 6/6 |
| 二号修订 | `ed0664a054e038cc0a9a58844b385551ca9bb5f0` | `6d24a8520952f0fe4e9c90e5d92c1a98f02d8864a23ea534790ddd0eba1aacb8` | 6/6 |

发行清单各 5,692 项，两臂仅 `pisces_h01/continuity/communication.py` 和相应测试不同。各自独立回读通过现有 `deploy/install --verify`。两臂的单案策略都配置 DeepSeek Flash、120 秒前台时段、3 次调用、¥0.49152 峰值。断网测试覆盖追问、帮助、静默、失败关闭和同次文件读回，两臂另通过受限入口的固定顺序、关闭回执、篡改拒绝和只读零派送模拟测试。

以发布的提交创建干净检出后，可运行以下命令。`$RELEASE` 为检出目录之外的新绝对路径。

```sh
git worktree add --detach "$CHECKOUT" "$REV"
"$CHECKOUT/contrib/pisces-h01/deploy/install" "$RELEASE" --commit "$REV"
"$RELEASE/contrib/pisces-h01/deploy/install" --verify "$RELEASE" --commit "$REV"
```

冻结摘要 `346000e397f97b21170306bd3d09b1bbe874006d48aa3382e735ac1a11b87b73`、原 18 案与未见集零重叠均复核通过。ArcServer 只读复查继续返回 `ALL_CASES_CLOSED`，峰值余 ¥1.00608，未决 0。六案两臂确认需要独立授权和 ¥4.89216 峰值差额。两份发行已在本地校验，ArcServer 实际启用与确认调用尚未进行。 [配对基线](https://github.com/MutsumiThePhilosopher/Pisces/commit/d51105b9296ae776277ffa902ca1f8829af49860) · [二号修订](https://github.com/MutsumiThePhilosopher/Pisces/commit/ed0664a054e038cc0a9a58844b385551ca9bb5f0)
