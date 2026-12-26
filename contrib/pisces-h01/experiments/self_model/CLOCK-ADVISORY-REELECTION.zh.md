# PS-26／27 在途请求中的 H03 重选

H03 首次呈现一条经 H01 签名的低磁盘余量建议。替身模型暂停回应时，夹具释放真实文件、将隔离进程的注入墙钟回拨 120 秒，常规 Soma 读取确认恢复，并让同一个 H02 和 H03 更新。旧建议确实离开当选集合，下一步才释放原请求的替身回应。实际发布经原生 Broker，另用签名探针读回。宿主时钟未被修改。

| 冻结条件 | 基线实际发布 | 候选实际发布 |
| --- | ---: | ---: |
| 整板投影重选，只移除已呈现的旧建议 | 0 | 1，独立读回 `low` |
| 按读者签名的投影重选，只移除已呈现的旧建议 | 0 | 1，独立读回 `low` |
| 按读者投影重选，回应释放前停止 monolith | 0 | 0，探针确认未写入 |

旧版把采样建议离开当选集合当成结果失效，两组已签名的原请求均结算完毕却没有文件效果。候选把已呈现的过时采样建议作为该请求的历史输入核验，仍要求相同的行坐标、内容、有效期、当前权限和精确发布证明。整板投影另核对旧签名看板与新看板，只有原请求使用过且本轮已退场的采样建议可从当选序列移除。其他在途证据仍经过原来的版本、范围和撤回检查。已退场建议继续离开当前投票及新请求。

两个正常候选组各呈现一次并发布一次，停止组呈现一次且零动作。所有组未决结算为零，停止后新增请求为零，Journal 冷重放匹配，外部模型调用和新增费用为零。基线独立评分 `FAIL`，候选三组通过冻结判据。 [冻结协议](clock-advisory-reelection-protocol.json) · [原始轨迹、资源及评分](clock-advisory-reelection-evidence)

冻结协议 `607d72f`。基线构建由 `732990350cf4b92b2711991f5d0554e5fc028817` 应用 `abeb2524c6e3ce05d29b485ff39e7862c4ddcf2f` 的夹具改动得到 `e296dab0b519c04a245105194f5c95bb6d33a867`，运行代码和 `d6c0b93` 相同。候选完整检出 `abeb2524c6e3ce05d29b485ff39e7862c4ddcf2f`，运行修复 `2572a9d1ea9097f2fc87a9948ef871767270bb1e`。基线及候选墙钟分别 30.934 秒与 35.017 秒。早期撤权夹具在透过原生调用提前返回时读取了未完成的结算。最终复跑改为由独立操作方在回应屏障前停止并等到已签名结算，两侧使用同一夹具。

另有 15/15 项兼容回归通过，覆盖首次呈现前后的回拨、来源撤回、撤回后的模型派送拒绝、不同读者的签名可见范围、角色停止及混合来源权限。原回拨冻结评分 3/3。兼容批次墙钟 90.321 秒，原始日志及评分随本次提交归档。

本轮只覆盖首次呈现后的重选和撤权。真实模型收益、生产用时及正式验收依其独立记录。

## 复跑

从完整检出进入 `contrib/pisces-h01`，沿用 [原墙钟回拨实验](CLOCK-ADVISORY-PRESENTATION.zh.md) 的断网 Linux 命名空间、只读源树和独占 272 MiB `tmpfs`。将 `OUT` 设为隔离环境的可写结果目录。

```sh
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$OUT/recovery.jsonl"
python3 -B tests/reap.py python3 -B -m unittest -v \
    experiments.self_model.storage_advisory_presentation_trials.ClockRollbackAdvisoryReelection
python3 -B -m experiments.self_model.score_clock_advisory_reelection "$PISCES_SELF_TRACE"
```
