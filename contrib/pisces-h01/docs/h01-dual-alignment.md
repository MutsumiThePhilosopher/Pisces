# H01 双后端对齐

结合公开 H01 主线与 Codex 推送的 h01-dual a9adc19。以 Codex 的签名上下文窗口、原生历史版本、撤回检查、计量字段和两家适配器为准。旧的本地宽字节模式被新版窗口取代。

保留合成实验的认知工作空间、可引用回忆、同伴接力、观测出处和覆盖缺口。回忆的线索检索组合上游分页与版本哈希。原生视图测量与外部实际 token 账单独立。候选不部署，不访问用户对话或外部模型。

独立复检：

    cd contrib/pisces-h01
    PYTHONPATH=tests python3 -B tests/reap.py python3 -B -m unittest -v test_wide_context_local test_scope_window test_scheduler_peer_relay test_image_world_feedback test_image_feedback test_image_provider_wire

大字节合成输入与认知卡片同进一个签名请求是本地对齐证据，不是提供商已收满 512K token，也不说明真实缓存命中。需要重启、撤回和隔离 shell 的全部生产条件另验。
