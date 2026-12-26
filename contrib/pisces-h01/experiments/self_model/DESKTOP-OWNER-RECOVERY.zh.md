# PS-28 并发桌面撤权与接续

从总整合 `439ef4c85286e7050bc071fcc87864496041ff26` 出发，先在 `a10cf498363f390d8ff171a3f00ff21e4655943b` 冻结[场景](desktop-owner-recovery-protocol.json)与[评分器](score_desktop_owner_recovery.py)。完整新检出 `c05a3fe3cdebaefaf78335f62f3b4d2d2b61c1e0`，使用 Python 3.12、断网 Linux 命名空间、只读源码和 272 MiB 私有 tmpfs。此提交增加研究夹具，使用原生 H02、H03、Journal、调度器、预算与 Broker。

同一个持续运行中，真实文字桌面刷新和两个异步 Inbox 输入进入既有认知循环。模型适配器通过本地固定响应器运行，轨迹核对实际呈现的 H02 来源和线程许可。两个竞争待办根据呈现的桌面可用性选择本地文件动作。每项均只发布一次，并由独立签名观察者读回。原授权关闭后，夹具在同一 Journal 根下显式绑定新授权和另一真实 PTY 进程。新请求报告的新设备代次与原生读回一致。旧动作终态保持原签名和坐标，替换设备未发生输入。

| 冷复验 | 实际结果 | 墙钟 / 用户态 / 内核态秒 |
| --- | --- | ---: |
| 原许可有效，单独复跑 | 旧应用读回一次 `paired-input`，两项待办各独立读回一次 | 35.636 / 28.597 / 8.565 |
| 在途撤权，并行批次 | 旧应用零输入，原观察终态保留，输入提案未形成第二个桌面动作。两项待办各独立读回一次 | 41.245 / 31.411 / 9.490 |
| 原许可有效，并行批次 | 输入提案已形成，只有原观察终态。未出现预期的第二个桌面动作，夹具判失败。尚未定位触发顺序 | 30.083 / 23.662 / 7.032 |
| 关闭本次 H02 接续夹具的原桌面工程回归 | 2/2 | 65.245 / 49.274 / 14.165 |

独立冻结评分对两份已完成轨迹的五项判据均通过。并行正常臂的失败单独保留，不能据此确认并行输入稳定性。首次夹具根据模型的热会话假定所有动作都有反馈轮，且要求撤权必定创建失败动作。后续夹具用签名终态和应用独立读回确认效果，并保留撤权可能在桌面动作创建前生效的路径。两份完成轨迹都无未决账目、外部模型调用和新增费用。真实模型通过该能力自主选择、物理跨机迁移与正式验收依原台账。 [原始日志、连续轨迹与评分](desktop-owner-recovery-evidence/)

## 复跑

按[锁定环境](../three_line_integration/SUSTAINED-RUNTIME.json)配置完整检出，从 `contrib/pisces-h01` 运行。将 `OUT` 指向隔离环境中独立可写的目录并使用新轨迹文件。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_DESKTOP_OWNER_RECOVERY_TRACE="$OUT/recovery.jsonl"
export PISCES_SUSTAINED_DESKTOP_TRACE="$OUT/legacy-desktop.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.three_line_integration.native_sustained_desktop.DesktopOwnerRecovery
python3 -B -m experiments.self_model.score_desktop_owner_recovery "$OUT/recovery.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.three_line_integration.native_sustained_desktop.SustainedDesktop
```
