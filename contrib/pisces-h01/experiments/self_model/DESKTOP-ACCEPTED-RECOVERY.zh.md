# PS-28 桌面动作受理后的撤回与接续

以 `d985f5753bcf72d35d1faaa48469ddb8cc67ed1d` 为起点，在 `1d0f590` 冻结[实验和门槛](desktop-accepted-recovery-protocol.json)及[独立评分器](score_desktop_accepted_recovery.py)。先前[换板实验](DESKTOP-REELECTION.zh.md)在旧模型响应返回前改选，旧提案没有行动行。本轮观察下一道边界。动作已经领取原生许可并写入签名 `running` 行，放行两项异步 Inbox 输入后由现有 H03 改选。在原设备预检前重新核对证据。撤权组也在这个窗口撤回桌面许可。

对原夹具的无干预并行复查保留四条诊断轨迹。一次正常组在等待模型到达释放点时超时。另一次正常组和一次撤权组均取得 `cancelled/action_stale`，两个待办有本地文件。另一条撤权轨迹通过。先前独立诊断中还出现过桌面实际输入送达而一个待办缺少行动回执。各类失败保留，原并行夹具的整体稳定性仍待验证。

新夹具首版 `bedf0a2` 的两组都到达了签名 `running`，随后因夹具要求原动作未结算时 H02 必须返回新样本而停止。H02 的既有协调检查会暂缓采样。固定候选 `067e2997372e9caeacb09447036d13618d1c367f` 在旧服务签名结束后采样，再由既有调度器选出下一请求。各组的动作校验、桌面权限、预算和生产代码沿用原实现。

本地初跑两组冻结判据均通过。授权组与撤权组的旧动作均以同一行动坐标从 `running` 到 `cancelled/action_stale`，旧应用都没有输入。原任务收到新请求，H02 分别呈现当前线程许可和无许可。授权组应用独立读回一次 `paired-input`，撤权组为零。每组两个待办均发布一次并由独立签名观察者读回。显式新授权下，替换 PTY 只读观察，原 Journal 与终态可重放。

从同一源码 bundle 的两个独立完整检出分别断网冷复跑。两组仍为 2/2，独立评分与初跑逐字节一致。冷跑墙钟分别为 46.515 秒和 44.998 秒。Python 3.12.14 及九项现场安装记录与锁定依赖相符。 [原始轨迹、负对照和资源账本](desktop-accepted-recovery-evidence/)

旧桌面回归实际通过 8 项。浏览器用例最初因缺显式二进制路径跳过，随后在独立断网命名空间用已记录摘要的 Chromium 156 重跑通过，浏览器沙箱开启。公开固定 NI-5 联合复跑 3/3，三个条件的动作与归一化证据匹配上一轮，影子输出始终无行动权限。

实验使用真实本地 PTY、文件读回和已入账的权限状态。固定 HTTP 替身生成候选，夹具指定在途换板与采样时点。实验未单独驱动 CWM 的任务干预。真实模型收益、物理跨机、正式 CWM、A–E 及正式部署依原台账。外部模型调用、额外费用均为零。

## 复验

从完整 Git 检出 `067e2997372e9caeacb09447036d13618d1c367f`，装配[依赖锁](../three_line_integration/SUSTAINED-RUNTIME.json)，在断网 Linux 命名空间、只读源码和 272 MiB 私有 tmpfs 下，从 `contrib/pisces-h01` 执行。两个条件各自使用新检出和独立输出。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
suite=experiments.three_line_integration.native_sustained_desktop.AcceptedDesktopReelection
PISCES_DESKTOP_OWNER_RECOVERY_TRACE="$OUT/authorized.jsonl" \
  python3 -B tests/reap.py python3 -B -m unittest -v \
  "$suite.test_background_repaint_competing_input_effect_and_restart"
PISCES_DESKTOP_OWNER_RECOVERY_TRACE="$OUT/revoked.jsonl" \
  python3 -B tests/reap.py python3 -B -m unittest -v \
  "$suite.test_desktop_revocation_blocks_effect_and_preserves_other_work"
cat "$OUT/authorized.jsonl" "$OUT/revoked.jsonl" > "$OUT/trace.jsonl"
python3 -B -m experiments.self_model.score_desktop_accepted_recovery "$OUT/trace.jsonl"
```
