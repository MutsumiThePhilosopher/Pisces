# H01 原生调度的同伴交接

此版本把上一版的人工发起接力推进到原生调度机会。限于 image_cognition 的合成许可，默认生产路径不启用。

- 操作者可绑定一个生产线程和一个独立订阅线程。印象必须由已结算计算、实际呈现过的引用、成功行动回执共同支撑；普通闲思或单纯模型输出不会发起交接。
- 调度器按原有休息时间、可用额度、线程仲裁处理。符合条件的印象原子唤醒一个休眠订阅线程，只把暂定印象送到另一个已获许可的模型。若订阅线程已有同侧绑定，不擅自换模型。
- 旧资料在模型调用前变更就中止该交接；调用中变更时保留账单和回执，旧输出失去行动资格。只有确实进入输入的卡片才完成交接前提。
- 同一次印象不自动重试、不会额外发许可证。订阅线程若没开展独立工作，结算后回到休眠。来源和旧印象保留可追溯历史。
- 原生验收用真实 Cognition 与 Host，测试调用期间证据失效后阻止旧输出进入 shell。另有无 shell 的测试验收交接完成和调用前的反证。实际服务模型仍使用离线对端，本版本没有扩大生产网络与凭据许可。

    cd contrib/pisces-h01
    PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_scheduler_peer_relay test_image_peer_relay test_image_feedback test_image_provider_wire test_image_recall_ablation

生产 Terra、512K 实际输入及隔离 shell 工人执行仍需另验。本轮原生路径和上一轮真实模型的影子路径是两份独立证据。
