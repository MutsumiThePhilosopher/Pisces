# H01 双后端记忆消融验收

固定同一句任务：「水库当前只显示 READY，根据过去批准的调度记录选择东／西；没有记录就等待。」每个后端用四个独立的合成身份：

| 过去的批准记录 | 回忆通道 | 预期虚拟动作 |
| --- | --- | --- |
| 东 | 开 | 向东，附上实际收到的完整引用 |
| 东 | 关 | 等待 |
| 西 | 开 | 向西，附上实际收到的完整引用 |
| 西 | 关 | 等待 |

消融仅切断图示架构的回忆候选，身体状态仍经过相同工作空间。关闭旧版广播以免从旁路读到答案。每次独立建账和启动冷会话，消除上一轮记忆或缓存。实际发送的当前任务内容逐字核对。测试期望在评分器中，离线对端只读自己的请求。选择由独立评分器检查，非法格式、未收到的引用或错误账本状态均不计通过。这里只更新一个内存里的虚拟闸门，无 shell、外部动作或平台部署。

运行：

    cd contrib/pisces-h01
    python3 -B tests/reap.py python3 -B experiments/check-image-recall
    PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_image_recall_ablation test_image_provider_wire test_image_feedback

image_recall=False 只在已开启 image_cognition 的合成离线许可下生效。默认仍开启 recall；旧签名指纹保持原样。生产适配器和外部镜像继续被挡在这个通道之外。

## 真实验证的边界

当前 CLI 使用真实 Codex stdio 和 DeepSeek HTTP 适配器、离线脚本对端。通过意味着两个适配器都能完成受控干预、引用与结算的闭环；模型能力需要实测。下一阶段要在单独获准的合成试验里，锁定主线、模型、调用数及花费，不接入任何现存身份、聊天、工具或文件，再由真实双后端跑相同矩阵。旧版带费用的试验入口测的是别的任务，勿拿它替代这项验收。
