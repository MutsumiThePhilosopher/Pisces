# PS-26／27／28 交错任务的存储反馈

基线 `b0a63463ad05556ed04bfd8fe54bb0b5b8cc2ac7` 有每任务的存储拒绝回执。成功发布的空间预测，原来只随全局最新动作进入 H02。冻结三组[协议](publication-feedback-scope-protocol.json)和[独立评分](score_publication_feedback_scope.py)后，在同一个原生 Host、Broker、授权、预算及 Journal 下交错执行两个明确任务。两个任务各发布真实普通文件，第一项发布期间另有一次 8 MiB 的实际分配。

候选由既有 Journal 最近 64 条事件选取每任务的最新终态。带空间比较的终态及其签名发布意图都是当前 H02 样本的父引用。原有合成域、任务、主认知角色和授权栅栏依旧生效。第一次呈现之前若同任务已有更新终态，旧带反馈的清单退回；新编译可不带这项反馈继续。模型侧没有额外资源或写入授权。当前数值观察和既有一般性的最近动作沿用原接口。

| 冻结组 | 第一个任务后续实占 | 第二个任务后续实占 |
| --- | ---: | ---: |
| 基线交错组 | 69,632 B | 69,632 B |
| 候选交错组 | 4,096 B | 69,632 B |
| 候选关闭反馈 | 69,632 B | 69,632 B |
| 候选同任务新动作覆盖旧比较 | 69,632 B | 69,632 B |

第一次实际分配导致整卷余量偏差，第一个任务收到自己的反馈后由固定响应器选较小的后续写入。第二个任务的回执与分配独立。每个后续文件由独立 H01 探针签名读回，并核对占用的文件块。无关任务、响应者和混合域均不接收此比较。停止后没有新增请求。实际文件效果由 Linux 私有 tmpfs 执行，行为选择来自本地固定响应器。

运行改动为 `44cd62af66d455e98cfafb2f981e529b24691a0f`，候选及最终夹具为 `4fbe7dd7a0339fa5747c08b2cb3f6d30cfa3b424`。同夹具的基线测试提交为 `a208a320a53a9ec8fdc31854c91e5b68dd87dec1`，运行文件与初始基线一致。候选独立评分 3/3，基线只有关闭反馈组通过。候选和基线批次分别用时 135.782 和 135.962 秒。

首次基线日志已保留。夹具最初将大输出嵌入命令，后续轮没有产生工具作业。改为在工作器内生成相同输出，并在读取更新的 H02 视图前补一次原签名采样。冻结评分保持不变。 [原始轨迹、逐组评分与资源账本](publication-feedback-scope-evidence/)

## 复验命令

使用完整 Git 检出、断网 Linux 名称空间、只读代码和 272 MiB 私有 tmpfs。将 `OUT` 指向独立可写目录。从 `contrib/pisces-h01` 执行。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/publication-feedback-scope.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
  experiments.self_model.publication_feedback_scope_trials.PublicationFeedbackScope
python3 -B -m experiments.self_model.score_publication_feedback_scope "$PISCES_SELF_TRACE"
```
