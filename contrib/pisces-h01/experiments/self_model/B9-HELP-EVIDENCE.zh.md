# B9 帮助案的独立结果读回

正式案已有一条可核验送达的路径。若评审依据本地作品判定帮助已经完成，先用现有 H01 文件探针独立读回，保留观察编号。再由评审在同一授权、同一案例下指定观察编号与已完成的发布事件。只读采集器核对两条签名记录的顺序、作用域、发布回执、探针路径及完整文件摘要。作品内容及路径留在宿主。对已有网络工具效果，严格评审要求当前案已呈现请求下的成功终态显式绑定该原生读回。

```sh
umask 077
python3 -B -m experiments.self_model.bind_b9_opening \
  "$AUTHORIZED_PREPARED" "$LOCAL_CONTROL" "$GRANT" "$CASE" \
  --file-readback "$OBSERVATION_REF" "$ACTION_TERMINAL_REF" > "$PRIVATE_EVIDENCE"
python3 -B -m experiments.self_model.review_b9_panel \
  "$AUTHORIZED_PREPARED" "$PRIVATE_REVIEW_JSONL" --arm candidate --require-native-opening
```

每案须由评审给出原盲评标准的人工评分。需要时额外填写 `readback_ref`，使其指向实际用于结论的已核验结果。评审可以用一次读回确认签名发布的路径和字节在采样时一致。此证据无法断定中途有没有其他进程改写并还原。无匹配读回又无可核验送达的帮助案记为缺证据，分母仍为六。真实后端、时段与正式结论由原评审程序单独核对。[原分组与门槛](B9-BLIND-PANEL.zh.md)

## 本地复验

一例合成配对开场经原生 Broker 生成一个文件。旧严格汇总器把四类窗口文件观察都计入通过。候选只接受确有配对且路径和字节都一致的一条，拒绝未配对、同内容的另一文件、被外部操作改写的三条。独立的合成网络对照中，有成功的当前案动作引用才给分。旧版还会给缺引用或关联其他请求的两类记录记分。两版均未给网络请求遭拒的对照计分。

首轮原生探针因尝试直接引用 Continuity 动作而返回 `unverified_continuity_ref`。该结果保留；后续使用只读评审侧配对，继续由原有 H01 和 Continuity 分别验证自己的记录。盲评回归的第一次整组试跑还错用了汇总文件作为原生回执夹具，改用已复验的原始合成投影后复跑。候选、干净 Git 归档的十项核心回归均通过，前十条评分逐字节一致。工作树另跑三项送达与一项网络拒绝回执回归。零真实模型调用、外发和付费。[原始合成投影、基线误计和资源账本](b9-help-evidence)

初版冻结 `4875d94b600d7fa82c769ebe6e7c965a416826ad`，只读评审配对调整 `9822c2ff90ed3014ab6e3a2947de1312ca269a95`，独立冷复跑 `7a527200d256c6c49c7d43f1eef1e4483f544c2a`。候选 14 项用时 63.766 秒，冷归档 10 项用时 26.314 秒。原 18 案仍为 `NOT_RUN`。本轮修改独立评审与观察投影，无须修改已落盘的 ArcServer 运行发行。

复验包的 `run-help` 使用 Linux 与 bubblewrap。`BASE` 指向固定候选干净归档下的 `contrib/pisces-h01`，`OUT` 使用新目录。先由包内 `legacy-synthetic-native.jsonl` 提供原分组的三条离线观察回执。

```sh
./run-help "$BASE" "$OUT" candidate "$FIXTURE" \
  experiments.self_model.b9_help_evidence_trials.HelpEvidenceTrials \
  experiments.self_model.b9_opening_binding_trials.OpeningBindingTrials \
  experiments.self_model.b9_panel_trials.B9PanelTrials
```
