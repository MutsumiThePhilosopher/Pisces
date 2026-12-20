# H01 双模型工作空间交接：影子验收

这一轮把真实模型结果送回了隔离的 H01 认知环。生产运行方式没有改动。

1. 新建一份合成签名经历。H01 的 Compiler 从工作空间选出它，Flash 只收到该卡片的摘要和引用。
2. 只接受最小 JSON 投票。校验 Flash 引用了实际给它的记录后，保留请求、响应摘要及用量的签名记录，把结果存成带来源的暂定印象。
3. 另开工作线程。Pro 收到 H01 在下一轮选中的 Flash 印象；投影刻意省略链接和原始经历。Pro 必须引用这条印象本身。
4. 保持当前任务固定，测试三个情况：有印象、屏蔽印象、原始记录刚被更正。后两组应等待。更正后旧印象仍可追溯，但不再进入这次回忆。
5. 东西历史分别用独立合成身份。回放签名日志做一致性核对。

边界：H01 的候选、编译、工作集和复查是实际代码。外部模型由试验专用 HTTPS 通道调用，网关本身依然使用本地适配器完成影子计算。报告不声称生产 Terra 接力、自动原生调度、Shell 执行、权威世界信念更新或长时间自主运行已经验收。原始用户资料、原始记录全文、可执行命令和聊天渠道都不进入 Pro 的外部请求。试验接口只接受两类预先固定的合成卡片，最多八次短调用，不重试未知结果。

离线回归（命令一）和实测（命令二）：

    cd contrib/pisces-h01
    PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_image_peer_relay
    PYTHONPATH=tests python3 -B tests/reap.py python3 -B tests/test_image_peer_relay.py --apply-synthetic-only /path/to/disposable-key-copy

实测需另有 API 使用授权；临时认证文件会在加载后删掉，请勿传入唯一原件。验收包不含密钥。
