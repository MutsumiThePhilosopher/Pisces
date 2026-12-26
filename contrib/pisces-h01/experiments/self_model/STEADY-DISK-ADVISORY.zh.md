# PS-26／27 磁盘压力持续时保留首次派送

在基线 `d490fba42235b0c2711b1e2771f1906a84829c26` 中，即使磁盘压力未消失，仅用新的签名采样编号替换旧采样，也会撤回已预留的原请求。冻结[真实压力协议](steady-disk-advisory-protocol.json)和[独立评分](score_steady_disk_advisory.py)，在同一个 H03 选举中控制实际采样落在预留之后、首次呈现之前。

候选用只读投影核对最新签名采样。原采样仍须在原有效期，最新值须为当前所有者的实际 `statvfs` 读数。两次读数都须高于现有磁盘最低线、在预警线内，才允许首次呈现沿用原签名建议及预留。原建议仍携带原采样引用。投影不写入新状态，不产生新授权。H03 更换选举、时钟回拨、原采样超期、cgroup 建议和原控制检查继续使用各自既有约束。

| 冻结场景 | 真实采样 | 原版首次派送 | 候选首次派送 |
| --- | --- | --- | --- |
| 同归属，压力持续 | 可用空间从 250,691,584 B 至 250,576,896 B，仍低于原告警线 | 原请求零发送撤回，随后无旧建议写入 | 原请求带原建议呈现一次，保留一个预留 |
| 同归属，压力解除 | 释放 32 MiB 私有文件，余量超过原告警线 | 原请求零发送撤回 | 原请求零发送撤回，普通续写 |
| 压力持续，归属标记变化 | 新签名低余量属于另一启动标记 | 原请求零发送撤回 | 原请求零发送撤回，普通续写 |
| 同归属，跌破最低线 | 真实独立分配后余量 33,554,432 B，低于最低线 67,108,864 B | 原请求零发送撤回 | 原请求零发送撤回，普通续写 |

四组均有一次真实发布，由独立 H01 探针签名读回。固定响应器根据实际收到的建议选择写入内容，只有持续预警且归属相同的候选组读回 `low`，其余三组读回 `ordinary`。人工停止后没有新派送。授权与签名重放一致，零外部模型调用和新增费用。

最终运行候选 `f291b7a5fa3dd82a14f660bda4e3da2745d11e84`，四组评分 4/4。基线测试提交 `d1073743f278d5b01888f63dde2091ec66e857a5` 的运行源码与原基线相同，评分 3/4。两批原生测试均退出 0，墙钟分别 74.194 和 85.880 秒。原三组评分把固定替身成功回执的 `calls: null` 当作未达到一次呈现。补正 `1c095eb` 用实际派送及签名动作核对成功呈现，零发送撤回门槛保留。首次评分与后来补入的真实最低线对照分别记录。 [逐组证据与资源账本](steady-disk-advisory-evidence/)

## 复验

从完整检出的 `contrib/pisces-h01` 在断网、只读源树及 272 MiB 私有 tmpfs 中执行。令 `OUT` 指向独立的可写输出目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/steady-disk-advisory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.storage_advisory_presentation_trials.SteadyDiskAdvisory
python3 -B -m experiments.self_model.score_steady_disk_advisory "$PISCES_SELF_TRACE"
```
