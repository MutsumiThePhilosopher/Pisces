# 实施追踪

基线、变更、原生回归、强制机制、开放行为分开判定。状态以证据为准，运行输出在 ../evidence/，命令在 verification.md。

| 合同 | 实施入口 | 验证目标 | 建档状态 |
|---|---|---|---|
| G0 §2,12 | upstream_mapping.md、tests/native.py、tests/regress.sh | T01 | PARTIAL |
| G1 §3,4 | adapter、events、store | T02,T07,T11,T12 | DEFERRED |
| G2 §5,6 | world、belief | T03,T04 | DEFERRED |
| G3 §7 | predict、观测器 | T05,T06,T07 | DEFERRED |
| G4 §8,9,10,11 | attention、soma、relations、cli、Monolith | T08,T09,T10,T11,T12 | DEFERRED |
| G5 §13–16 | tests、experiments、docs | T01–12、B01–05 | DEFERRED |
