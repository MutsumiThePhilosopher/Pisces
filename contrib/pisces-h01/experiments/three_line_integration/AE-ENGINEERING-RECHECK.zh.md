# 总整合分支的 A–E 原生工程复验

冻结候选 `126572791047eb90c188c9da6943f9af5859ada1`。B 沿用第二路线原验收夹具的 Care R6 参考 `b662ffc6fabc1e1a752ede30cb1047f38c16968c`。两个本地检出均从空目录构建。参考基线、候选差分与冻结果来自第二路线 v2 交接包内的 `native/evidence/ae-desktop-sensing-integration`，其 `summary.json` SHA-256 为 `1a336db91ef555bb0bf9a9565ba93dda702584b9c1b96ce8d350a3ba502d14a0`。该参考固定 15 组、97 项测试和 68 条原始效果记录。 [第二路线与兼容材料](SUSTAINED.zh.md)

复算器沿用原效果投影，按组比较测试清单及活动、发布、回滚、撤权和独立读回。时间和签名坐标随独立运行生成。原名单中的每一项均需核对，继承得到的附加测试单列。主候选的 A、C、D、E 全部使用同一源码提交。测试只使用合成输入、固定本地响应器、原生 Broker 和 Chromium 回环服务。涉及真实服务、用户权限和独立正式盲评的状态见 [逐项正式验收台账](SUSTAINED.zh.md#正式验收)。

15 组均通过。原 97 项全部运行并保持通过，A 的继承测试多出两项当前来源相关检查，均通过。68 条原始效果记录在原效果投影上匹配，其中 §10.1 的 A 六臂及 C 两臂保持原结果。

| 工程范围 | 通过 | 效果记录 |
| --- | ---: | ---: |
| A 来源、修订及召回笔记 | 43 | 21 |
| B 固定 Care R6 的帮助、回执及权限 | 21 | 17 |
| C 目标进展、Inbox 修订及最近呈现窗口 | 13 | 8 |
| D 两跳召回与来源复核 | 6 | 6 |
| E Chromium 工作流、目标变化、感知与停止 | 14 | 14 |
| 来源反馈跨步骤复用 | 2 | 2 |

各组墙钟合计 1,175.901 秒，用户 CPU 903.523 秒，内核 CPU 275.974 秒。部分组在不同隔离进程中并行。外部模型调用 0。复算器的负对照修改了一条 A 旧派送布尔值，判为效果不符。两项继承测试在原有 97 项分母之外单列。 [完整逐组评分与原始记录](ae-engineering-evidence)

## 复建

按照 `ae-engineering-evidence/environment.json` 固定 Python、Chromium 与桌面依赖。`MAIN`、`CARE` 分别指向以上两个完整检出的 `contrib/pisces-h01`。每个入口在仅有回环网络并有私有 `/tmp` 的 Linux 命名空间内运行。`OUT` 是空证据目录，`REFERENCE` 指向原交接中的参考目录。

```sh
cd "$MAIN"
for group in a-core a-board a-recall b c d e-workflows e-drift; do
  python3 -B -m experiments.cd.run_ae_joint "$group" "$OUT" \
    --care-root "$CARE" --desktop-deps "$DESKTOP_DEPS" --chromium "$CHROMIUM"
done
for group in a-edit b-late-proof d-recertification source-feedback; do
  python3 -B -m experiments.cd.run_ae_followups "$group" "$OUT" \
    --care-root "$CARE" --desktop-deps "$DESKTOP_DEPS" --chromium "$CHROMIUM"
done
for group in c-window e-stop; do
  python3 -B -m experiments.cd.run_ae_updated_candidate "$group" "$OUT" \
    --care-root "$CARE" --desktop-deps "$DESKTOP_DEPS" --chromium "$CHROMIUM"
done
python3 -B -m experiments.cd.run_ae_sensing e-sensing "$OUT" \
  --care-root "$CARE" --desktop-deps "$DESKTOP_DEPS" --chromium "$CHROMIUM"
git -C "$MAIN" rev-parse HEAD > "$OUT/candidate.commit"
git -C "$CARE" rev-parse HEAD > "$OUT/care.commit"
(cd "$SCORER" && python3 -B -m experiments.cd.verify_ae_integrated_checkout "$REFERENCE" "$OUT")
```

`SCORER` 指向含本报告的证据提交中的 `contrib/pisces-h01`。
