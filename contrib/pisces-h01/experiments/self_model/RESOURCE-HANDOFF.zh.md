# PS-26／27 磁盘恢复与内存压力接续

本实验覆盖 PS-26、PS-27 与 EX-14。在基线 `7526f835a123a29b31451dba34107c7bd5f12160` 上，先冻结[四组对照](resource-handoff-protocol.json)和[独立评分](score_resource_handoff.py)。用 272 MiB 私有 tmpfs 实际分配并释放 32 MiB，独立 `df` 核对签名 `statvfs`。只有 cgroup 内存计数通过现有实验采样入口注入。零、正值和未知保持各自来源与置信度。整个试验使用同一原生 Journal、H02、H03、调度器、权限和预算。 [Pisces 需求规格 v0.2](https://drive.google.com/file/d/1mAixBpPq1H89amNogTXB-Gyc1gb8K280/view)

基线 `5465d264a192470792bdded8445d2be6e3e218fe` 中，双压力时先选中磁盘建议。新的签名样本确认磁盘恢复且内存余量仍为零，旧建议立即退出。空闲入口在刷新 H02 和 H03 后已选出内存建议，但本次机会没记录该建议，并设置了下一次空闲检查的等待。普通待办照常完成，内存随后恢复时，可选活动在本轮观察窗内没有恢复。基线冻结评分 3/4，失败为完整组。

候选 `8d37a5cef10552c37f38bd0d70b055efb0937f98` 在已有的空闲投影刷新后重新读取同一 H03 选举结果。本轮用内存建议签名记录暂缓，未消耗可选请求额度。压力解除后，下一次允许的原生机会回到原可选活动。关闭内感知、关闭广播、内存读数未知的三组均执行一次可选活动。未知值没有变为零值。四组的明确待办都实际发布一个文件，通过独立 H01 签名读回。人工停止后零新增派送，重放与原 Journal 一致。

从干净完整检出分别断网冷跑，四组冻结评分 4/4。完整、关闭内感知、关闭广播、未知内存组的墙钟为 33.713、32.565、32.707、32.927 秒。固定模型替身只驱动试验路径，文件系统与写入效果是真实本机执行。生产 cgroup 实际耗尽、真实模型收益和正式验收依原记录。零外部模型调用及新增费用。 [基线、候选轨迹与资源账本](resource-handoff-evidence/)

原有单资源试验 6/6，墙钟 152.062 秒。后台接续与作用域停止回归 12/12，墙钟 58.566 秒，保留来源变化后失效、独立 responder 和全局终止的原处理。

## 复验

按[锁定环境](../three_line_integration/SUSTAINED-RUNTIME.json)准备完整 Git 检出，在断网 Linux 命名空间、只读源树及 272 MiB 私有 tmpfs 下，从 `contrib/pisces-h01` 执行。`OUT` 指向独立新目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/resource-handoff.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.resource_handoff_trials.ResourceHandoff
python3 -B -m experiments.self_model.score_resource_handoff "$OUT/resource-handoff.jsonl"
```
