# NI-5 双情景回填字节保护独立复验

三号交接包 SHA-256 `81c953f6d15a72a0b1fb32a42d53c38c89e959e3dee5a0cd8cc52c947569ed25`，268 项清单全部匹配。用原 `64 B` 状态、`32 KiB` 缓存、冻结的公共 Python 依赖，在断网命名空间重建两套预先锁定的菜单。实际首请求释放一个分支位。下一请求的分支已知，第三次请求的两个候选端点都必须覆盖预期回填成本及 10% 字节预留。 [三号交接包](https://drive.google.com/file/d/1oDBP8K2Vd6Z78WuPXHJJOpB94mnxAid8/view)

| 冷复验的实测结果 | 第三方包 | 标准库 |
| --- | ---: | ---: |
| 正确历史的两套冻结菜单不同 | 4/60 | 0/60 |
| 正确历史实际回填或改变前景读取 | 2/60 | 0/60 |
| 正确历史比静态多读总字节 | 0/60 | 0/60 |
| 对未加保护的同历史臂，含回填总字节节省 | +0.03 点 | +2.12 点 |
| 对未加保护的同历史臂，含回填总读次数节省 | −3.29 点 | −1.86 点 |
| 对同信号读次数零态，前景读次数节省 | −20.97 点 | −14.29 点 |

基于同一空缓存的实际读量归一化。回填保护使正确历史在标准库完全沿用初始菜单，在第三方包仅两个窗口产生实际差异。工程门和严格门在两个环境均为 `FAIL`。同信号零态确实收到相同的首分支位，两套零态菜单内容相同。独立审计复算 33 份非平凡第三方候选的两个预测端点，最小边际为 0 B，最大预期一次性回填为 21,553 B。标准库没有达到门槛的非平凡候选。平均端点获得正值但单端点为负的构造保持拒绝，删除实际回填回执也会失败。 [独立成本和边际](ni5-refill-guard-evidence/cold-independent.json)

120 个逻辑窗口实际重跑 625 波／1,875 个隔离子进程，另冷跑 31 波／93 个子进程。五份稳定文件逐字节匹配，包括完整原生轨迹。排除完整评分中单列的两项实测 CPU 峰值后，第六项稳定签名匹配，字节峰值和全部统计判据保留。原生结算墙钟 79.802 秒，子进程累计 CPU 311.473 秒，RSS 峰值 66,032 KiB。完整复验墙钟 140.913 秒。外部模型调用及新增费用均为零。正式 H03 行动、PS-06、真实七天保持 `NOT_RUN`。现有运行代码沿用原只读影子试验。 [原始回执与资源账](ni5-refill-guard-evidence/full/)

## 复建

把原 ZIP 解到 `handoff/`。同级放置 `verify-offline` 后运行 `bash verify-offline`。`ROOT` 为解包目录的上级。`EVIDENCE` 指本仓库的 `ni5-refill-guard-evidence`。 [复跑脚本](ni5-refill-guard-evidence/verify-offline)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$ROOT/handoff/nc/ni:$EVIDENCE/../ni5-branch-switch-evidence:$EVIDENCE/../ni5-conditional-demand-evidence:$EVIDENCE/../ni5-cache-hybrid-evidence"
python3 -B "$EVIDENCE/independent_refill.py" "$ROOT/rebuild/full" "$ROOT/handoff/cond" "$ROOT/handoff/parent" "$ROOT/handoff/archive" "$ROOT/handoff/evidence"
```
