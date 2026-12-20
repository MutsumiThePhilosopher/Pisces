# H01 后台反思：中断、恢复与过期

本轮在公开 h01-dual 5f71728 的窗口和 transport 改动上，增加了合成 image 模式的后台反思恢复回归。没有启动正式 Pisces、调用真实模型或改变网络与隔离许可。

旧故障是在写了「本轮服务结束」之后、写「后台反思结算」之前重开，旧提议仍留在 active。新一轮普通调度可能把它重新带给模型。现在签名游标记录启动时的 grant、epoch、工作集、时效和连续性事件序号。重开时：

- 没有已尝试的计算／行动／服务、来源仍是当前版本、思路仍由本提议负责时，续上既有线程。
- 已有结算服务、失效来源、超过时效，或无法确认时，不重播旧提议。未结算外部效果仍按原有账本挡住。
- 用进入背景卡片的确切游标及来源版本挡住中途失效的结果。普通工作不以过期背景提议冒充新行动。
- 同线程的新观察会打断正在进行的后台计算，只发一次取消。未呈现的新观察可进入下一次前台处理，不能被背景睡眠状态吞掉。
- 后台中断不是思考已完成，也不是语义有用的证据。已更正的来源不可挂起待续。

复跑：

    cd contrib/pisces-h01
    PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_background_recovery test_image_attention_debt test_scheduler_peer_relay test_wide_context_local

测试使用真正签名日志、Cognition 和 Gateway，部分 Host/提供商替换为离线夹具。新授权期重开不等同实机断电或原生 shell 完整验收。
