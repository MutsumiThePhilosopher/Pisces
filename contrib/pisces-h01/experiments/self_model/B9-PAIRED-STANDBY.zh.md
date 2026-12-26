# 二号 B9 配对收件启动交接

总整合使用现有配对事件入口。已持久化、属于当前配对且尚未呈现的普通消息，即使没有准备好的线程，也可以进入下一次正常工作轮次。已有线程继续使用原候选队列，活动中的作者不因收件被取消。删除和缺页的记录只保留证据。接收回执从传输待确认状态退出后再次唤醒所有者，防止控制器在收件尚未结算时检查一次便继续长时间等待。原暂停、硬截止、有效工具许可及额度闸门继续裁定实际派送。

## 已跑的无费用预检

配对轮询使用纯合成邮箱，模型响应为固定替身。真实本机 Host、Broker、Journal 和工具结果读回保留。空闲臂使用一笔原生许可，忙时臂使用两笔，分别用于先前任务和下轮读取收到的观察。删除和先暂停的对照均为零调用、零效果。每条配对输入的呈现回执关联同一签名记录。每臂使用一个包含八个许可的隔离授权，无真实外部服务和费用。

原基线在空闲及忙时两臂均未派送配对输入。中间候选补上普通工作轮次后，忙时通过而空闲仍卡住。最终候选在邮箱轮询清除待确认状态后再唤醒一次，四臂均通过，干净归档的独立评分逐字节一致。配对收件和调度回归 12/12，受管双后端接续和跨轮来源回归 5/5。[评分与资源账本](paired-standby-evidence)

```sh
./run-money "$BASE" "$OUT" experiments.self_model.paired_standby_trials.PairedStandby
python3 -B "$BASE/experiments/self_model/score_paired_standby.py" "$OUT/views.jsonl"
```

`BASE` 为固定产品提交的干净归档中 `contrib/pisces-h01`。脚本由复验包提供。冻结原协议 `5d75cfb6bd7c2d4d07cf9f5b9884c7f8704f1b70`，产品 `7d7f0853321a70c479296c12eca924636270c90f`。合成邮箱的时间夹具 `385b438954b4e1b9639db35add1f72be91a7f59d` 对本轮基线和候选相同。原先仅在收件持久化后唤醒的中间结果保留。

## 原 18 案的启动凭据

原开场包留在二号已经获准的本机档案。评审种子、评分键、备选澄清及后续投影由独立评审控制。一次只让运行身份看到当前案例的原开场和允许资料，其余机器容量、授权、提供方、工具和评审准则按冻结协议匹配。必要追问、可核验帮助、静默的原分母各六案，门槛分别为 5/6、5/6、6/6。保持合成预检、首次真实模型运行和正式评分分列。[二号的盲评编排包](https://drive.google.com/file/d/1ru4qe-VNnNuDl8yg8EWiX0rlx6UkHQvz/view)

操作者在明确获准的隔离槽位上，用既有 `--check-until` 复核同一份时段授权。保留发行提交、预检退出码、配对事件和共同工作空间模式、许可到期、两条后端剩余预算、显式分享额度、经批准的工具及独立效果读回路径。授权文件、配对原始标识、案例和账单留在获准宿主。此预检只核对现有条件，输出的 `started=false`、`new_calls=0` 和 `new_effects=0` 保留在启动凭据内。[原有启动入口](../../docs/dual.md#h02h03-合并版的运行范围)

```sh
umask 077
"$RELEASE/deploy/pisces-continuity" --check-until "$AUTHORIZED_SLOT" \
  < "$AUTHORIZED_TERMS" > "$LOCAL_PRIVATE_PREFLIGHT"
```

只读核对确认 ArcServer 有既有配对入口，现行发行记录为 `17032d777e9412b23ada44d8d596d79c992ee8be`。B9 候选 `e3838008711a2946d60bf508f4a6226179eef933` 已独立落盘，脚本位于发行目录的 `contrib/pisces-h01/deploy/pisces-continuity`。上例 `RELEASE` 指向该发行的 `contrib/pisces-h01`。具体获准的 B9 配对槽位、双后端余额与时段回执待提供。两小时单 DeepSeek 与 B9 配对的授权各自核验。正式 B9 仍为 `NOT_RUN`。[启动凭据](paired-standby-evidence/launch-readiness.json) · [独立发行核对](B9-BLIND-PANEL.zh.md)
