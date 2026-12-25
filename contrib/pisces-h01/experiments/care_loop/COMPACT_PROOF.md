# 恢复后的 compact proof 候选（非字节级恢复）

此前第一版 compact proof 已通过17+69项测试；云环境更换后 R2 backup
未包含源码。此版本按公开的已记录 API 和机制重建，并非原字节。
之前测得 65/101/150 条完整 refs 选择的 native 4KiB 问题：65条可容纳，
101/150超容量；压缩版保留全部 refs 和 host-only map 后全部可选。
旧结果不冒充此次重建的复跑结果。

接口 compact_select(candidates, allowed_by_scope=..., generation=...,
wait_age=..., lane_age=..., slots=4,bytes_budget=4096,presented=...) 返回
CompactSelection。public_cards(selection) 仅给出实际 native 筛选的卡片，
不提供 full refs/映射/host authority。resolve_selected(selection,compact_card,
current_scope=...,allowed_by_scope=fresh,current_generation=fresh,
current_card=host reconstructed card) 返回 Resolution.state 和 host-only
原卡片；源撤回、scope或当前卡改变、映射被改、非选中卡均拒绝。

native cognition_attention.select 仍是唯一排序；每条完整ref映射到一条
确定短 alias，不截断/不发新独立证据票；同ref跨card alias一致，不改变
去重与原生 lane debt。实际卡片 bytes=原生 charge 算法，4KiB不提升。
原始 refs、scope和generation完整保留在 host-owned immutable handle，
checksum 只检测传输/程序误改，不是允许外部参与者提交假 handle 的签名。
原生C04不能以 alias 作为权限；宿主必须先用最新权威和完整card重解析。

数据/证据来自人工 fixture；不宣称真正 native Journal/prod atomic fence，
任意自然语言检测和真实用户生产授权亦未验证。严格避免把原始 refs
以 dynamic body key/value 暴露给模型。固定schema键如 goal 不等同于
短 ref goal，实际 value 或长ref子串仍拒绝。需在恢复原生源码后实跑
test_compact_proof.py 并记录新的结果。测试不使用GPU、API或真实用户数据。

重建复跑：compact proof 15 + concern 33 + C04 32 + native attention 4
项实际原生源码回归，共84项。详细结果见 results/compact_recovery_tests.txt；
留存旧 86/86 只作为旧版本历史记录，不直接合并。
