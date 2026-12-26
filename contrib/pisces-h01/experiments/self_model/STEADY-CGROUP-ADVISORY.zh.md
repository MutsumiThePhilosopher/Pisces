# PS-26／27 cgroup 零余量连续采样与首次呈现

在 `c57c9eb6bfb4694f31940f3358141bdc97d494fd` 上先冻结[四个条件](steady-cgroup-advisory-protocol.json)和[评分器](score_steady_cgroup_advisory.py)。从第一次请求的已签名预留到送给提供方之间，由原生 Soma 追加新样本。只有 cgroup 可见内存的三个传感字段使用合成输入。私有 tmpfs 的实际容量和独立文件读取使用本机 Linux。同一 H02 和 H03 选举继续经现有 Broker、Journal 及预算约束执行。

生产基线加同一试验夹具 `916e8fe` 的冻结评分为 3/4。持续零余量组的原请求以零发送撤回，第二次请求丢失旧预警，独立文件读回 `ordinary`。已恢复、读数未知和来源归属变更组都按预期撤回旧请求。首个候选 `30bf2aa` 的局部变量遮蔽了只读 Journal 访问器，在选举前触发异常，该轮原始日志保留。

修正版固定为 `a7ea6eb82e38d614e3668db12132130734dbf959`。签名建议原有的零字节读数和传感来源能够由更新、同归属的签名零余量读数佐证。恢复、未知和归属变化仍使旧建议失效。当前建议的选举逻辑继续要求使用当下样本。源与预算闸门仍在原生路径核对。

生产代码修正后的第一次冷跑得到一次实际呈现及一次文件读回。该已知终态的可选计数字段为空，初版评分把空字段判成缺调用。后续评分依实际提供方观测验证一次调用，零发送仍要求签名终态的显式零值。原门槛及原始负结果保留。

从完整源码包冷复跑 4/4，墙钟 50.700 秒。持续零余量组保留原预留，原预警由提供方实际接收一次，独立文件探针读回 `low`。正余量、未知、换归属三组均以 `changed_before_send` 结算原预留，旧请求零调用和零动作，重编译后独立探针读回 `ordinary`。四组各完成一个真实文件发布，同一授权下的停止和 Journal 重放检查通过。外部模型调用与新增费用均为零。磁盘、cgroup 及通用首次呈现的十项原有工程回归通过。 [原始轨迹、负结果及重评分](steady-cgroup-advisory-evidence/)

同一最终源码包复跑 cgroup 选择与消融 3/3、自我模型 16/16、三线联管 3/3、持续原生循环 7/7。固定公开 NI-5 输入计划的 30 项文件核验通过，自我模型评分及联合和持续两组归一化结果匹配上一候选。Python 3.12.14 的九项安装记录匹配依赖锁。独立评分另拒绝了改写归属、虚增零发送调用和丢失实际发布三种证据对照。

本次使用合成内存传感字段及固定响应器。真实 cgroup 耗尽、生产模型收益、正式 A–E／CWM 与七天迁移依各自验收。

## 复验

从完整 Git 检出本报告固定提交，按[依赖锁](../three_line_integration/SUSTAINED-RUNTIME.json)及[固定输入](../three_line_integration/SUSTAINED-INPUTS.json)准备环境。在断网 Linux 命名空间、只读源码和 272 MiB 私有 tmpfs 中从 `contrib/pisces-h01` 运行。`OUT` 指向新目录。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/cgroup-refresh.jsonl"
suite=experiments.self_model.storage_advisory_presentation_trials
python3 -B tests/reap.py python3 -B -m unittest -v "$suite.SteadyCgroupAdvisory"
python3 -B -m experiments.self_model.score_steady_cgroup_advisory "$PISCES_SELF_TRACE"
```
