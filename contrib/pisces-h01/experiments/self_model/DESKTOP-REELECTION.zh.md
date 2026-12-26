# PS-28 H03 换板后的桌面提案接续

上轮并行冷跑在有效许可下丢失过一次桌面输入。诊断从 `21433ccbb7267d8f108744cb9168cb8580a7175e` 复现。签名 H02 自体视图校验通过，`common_workspace.live` 拒绝了旧请求。两项异步待办到达后，H03 新选举将原请求实际携带的两张卡撤下。显式等选举完成后释放原模型响应，整板与按读者签名两种投影都拦住旧提案。此时旧提案没有 Broker 动作终态，旧权限仍可能有效。须由新请求重新取得可执行范围。

在 `b996844` 冻结[协议](desktop-reelection-protocol.json)，再用原生调度器复跑。首个服务从签名 Journal 读回 `stale`，夹具让原任务保持可运行。原调度器在同一授权内重新选择原任务和两个独立待办。固定替身根据新请求呈现的 H02 能力判断决定是否提交工具提案。许可有效时使用之前已观察并由实际 PTY 验证的同一个目标代次、焦点及画面修订号。撤权时新请求只记录可用性变化。最终用应用独立追加的内容确认实际送达次数，用签名观察回执核对两个待办及新授权的替换设备。

早期接续夹具试图从供应方热会话提取一条新的观察消息，两臂缺该消息并进入对账。另一次复跑把原任务与两项待办共同获准误判成没有竞争。并行冷跑还出现过初始桌面样本未入账时抢先启动的失败。随后夹具改用已验证的设备观察与本轮 H02 视图，接受包含两个待办的原生选举，并在真实初始画面入账后等首轮 H03 选举。保留这些结果，以区分夹具失误和真实授权拒绝。

从 `02b6296a97bd2f93090fd13a477f93a5b0c32249` 全新检出，并行运行三个独立断网命名空间。冻结独立评分 3/3，九项判据全部通过。三组均收尾原 `stale` 服务，旧提案零动作，原任务随后得到新请求。各组两个独立待办均签名发布及读回一次。替换设备只观察，旧输入读回保持原样。外部模型调用、未决账目和新增费用均为零。

| 组别 | 新请求后的实际 PTY 输入次数 | 墙钟 / 用户态 / 内核态秒 |
| --- | ---: | ---: |
| 整板投影 | 1 | 48.732 / 37.399 / 10.602 |
| 按读者签名投影 | 1 | 50.584 / 39.151 / 11.656 |
| 在途撤权 | 0 | 47.761 / 36.440 / 10.430 |

旧版桌面工程冷复验以 `52a8c68` 运行 2/2，通过路径与本轮同源，墙钟 66.984 秒。新增代码仅在隔离夹具及评分。真实模型重试选择、物理跨机和正式行动依各自验收。 [冷跑时间、原生轨迹和独立评分](desktop-reelection-evidence/)

## 复跑

使用[锁定环境](../three_line_integration/SUSTAINED-RUNTIME.json)及完整 Git 检出，在断网 Linux 命名空间、只读源树及 272 MiB 私有 tmpfs 中从 `contrib/pisces-h01` 运行。`OUT` 为独立可写目录，轨迹用新文件。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_DESKTOP_OWNER_RECOVERY_TRACE="$OUT/reelection.jsonl"
suite=experiments.three_line_integration.native_sustained_desktop
python3 -B tests/reap.py python3 -B -m unittest -v \
  "$suite.DesktopReelection" \
  "$suite.ScopedDesktopReelection.test_background_repaint_competing_input_effect_and_restart"
python3 -B -m experiments.self_model.score_desktop_reelection "$OUT/reelection.jsonl"
```
