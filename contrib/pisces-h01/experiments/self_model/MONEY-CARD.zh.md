# PS-26／27 签名结算后的金额建议

签名账本发生变动后，旧 H03 金额建议会在普通输入编译时退出。实测发现，金额压力仍存在时，旧候选同时漏掉了仍有依据的新建议。修复复用现有工作空间更新，在当前租约已有金额建议、账本已有变动且无待结算请求时刷新同一 H02 投影。H03 随原选举判断新建议是否成立。 [五组冻结对照](money-card-protocol.json) · [独立评分器](score_money_card.py)

| 结算对照 | 峰值预留 | 当前估计支出后余量 | 新请求实际看到的建议 |
| --- | ---: | ---: | --- |
| 无新增结算，两种呈现 | 139,264 | 139,041 | 保留原签名建议 |
| 低额结算，两种呈现 | 139,264 | 139,396 | 金额压力解除，建议退出 |
| 仍偏紧的结算 | 139,264 | 138,994 | 新 H02 核对压力后，以新签名来源递送建议 |

数值为冻结合成费率下的账本微单位。各项金额和配额保持同一正式准入路径。基线 `38e9f9bc1fe25441b9358be8e3a244ee9048b6f4` 通过 4/5，候选 `c54ef99384d382b66b56fc24d6f17bfc7506b907` 通过 5/5。新增结算后的三组都核对了新 H02 来源和 Journal 次序。五组均完成一次实际本地文件发布及独立签名读回，人工停止后零额外调用。既有金额和高用量提示的独立评分通过，DeepSeek 本地协议等兼容批次共 21/21。基线和候选的隔离墙钟分别为 104.286 和 108.720 秒。五项改写对照均被评分器拒绝。 [原始收据、评分与资源账](money-card-evidence/)

复验从完整检出的 `contrib/pisces-h01` 运行。使用 Python 3.12.14、SQLite 3.53.1、断网 Linux 命名空间及 272 MiB 私有 tmpfs。实验复用离线提供方替身与真实本机工具。此次外部模型调用、费用和部署均为零。正式模型收益、正式 A–E／CWM、跨机、四号真实私有恢复和七天继续按原台账。

```sh
export SHELLM_ENV=local PYTHONPATH=.:tests PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/trajectory.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v experiments.self_model.money_card_trials
python3 -B -m experiments.self_model.score_money_card "$PISCES_SELF_TRACE"
```
