# NI-5 单次分支反馈缓存的独立冷复验

三号交接包 SHA-256 `3fe02d480b10a5fce0a0b9ba20183a99cf00d0b906e51f6317779be438301daa`，257 项清单全部通过。使用冻结的 Python 3.12.14 和断网 Linux 命名空间。两个候选切换菜单在首次实际执行前封存。第一份真实返回决定选用哪套已封存菜单，第二段重新装入的源码计入总成本。第三次请求的实际路线在切换时仍未知。 [交接包与原始冻结](https://drive.google.com/file/d/13Aj-O6Fw12UZ6qtfrs1jwrLZxPcmQ8e0/view)

| 同历史下，相对静态菜单的读量节省 | 第三方包 | 标准库 |
| --- | ---: | ---: |
| 前景读字节 | −0.05 点 | −1.18 点 |
| 前景读次数 | +8.42 点 | +10.60 点 |
| 含预热和回填的总读字节 | −0.51 点 | −2.90 点 |
| 含预热和回填的总读次数 | +2.99 点 | +3.43 点 |
| 相对同信号最强次数零态的前景读次数 | −18.63 点 | −13.22 点 |
| 工程门／严格门 | PASS／FAIL | FAIL／FAIL |

正值表示少读，按同一空缓存实际读量归一化。逐波重计有序有效源码访问、32 KiB 缓存边界、前景未命中、事前预热和反馈回填。实际可选菜单不同的正确历史窗口为 38／36 个。两环境的常规零态收到同一反馈位，两个候选菜单内容相同。每波正确历史平均回填 9.70／3.83 次、15,339／15,603 B。每个对照的程序输出及有序逻辑读取一致。以三操作组重采样，两种工程对照在第三方包通过，在标准库失败，严格联合及跨环境工程联合均保留 `FAIL`。独立复算额外拒绝删除一次真实回填的改写记录，同样拒绝篡改反馈位和命中记录。 [独立核算与反例](ni5-branch-switch-evidence/cold-independent.json)

120 个窗口冷复跑 740 波、2,220 个隔离子进程，固定冷子集另复跑 28 波、84 个子进程。五份稳定工件逐字节一致，包含完整原生读取轨迹。原整文件签名检查报告 `verified.json` 有差异。逐项比对确定仅压缩和解压两个 CPU 峰值不同，原始评分完整保留。剔除这两个实测时间字段后，结果、其余资源峰值和冻结判据完全一致。结算耗时 120.534 秒、子进程 CPU 461.435 秒、峰值 RSS 65,964 KiB。正式 H03 行动、PS-06 和七天迁移均为 `NOT_RUN`。无外部模型调用或新增费用。 [签名比较](ni5-branch-switch-evidence/strict-signature-analysis.json) · [结算资源账](ni5-branch-switch-evidence/full/settlement-resources.json)

## 复建

将原 ZIP 解到 `handoff/`。同级放置 `verify-offline` 与 `compare_stable.py`，执行 `bash verify-offline`。原整文件比较的退出码单独写入。`ROOT` 为解包目录的上级，`EVIDENCE` 为仓库内 `ni5-branch-switch-evidence` 的绝对路径。 [断网复跑入口](ni5-branch-switch-evidence/verify-offline)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$ROOT/handoff/nc/ni:$EVIDENCE/../ni5-conditional-demand-evidence:$EVIDENCE/../ni5-cache-hybrid-evidence"
python3 -B "$EVIDENCE/independent_switch.py" "$ROOT/rebuild/full" "$ROOT/handoff/cond" "$ROOT/handoff/parent" "$ROOT/handoff/archive"
```
