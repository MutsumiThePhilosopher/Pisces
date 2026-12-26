# NI-5：实际返回值参与的源码需求独立复验

三号交接包 SHA-256 `dc9772d28490cc2d08f4045cbc234627991dbe92b118bf7f1ecda407023c0eeb`，246 项清单逐项通过。用冻结的 Python 3.12.14、原 64 B 历史和 32 KiB 缓存预算在断网 Linux 命名空间复建。冻结、数值读出及计划在原生结算前锁定。两个首请求使用同一操作和参数，实际返回值序列化的奇偶值与方向位共同决定下游路线。成对控制翻转方向位，首操作的实际返回一致。固定方向位改变首返回的反事实留待另验。 [原交接包](https://drive.google.com/file/d/1u2t7nKtf1XU-ovz9TiOft12H1GdmZ1L6/view)

| 独立复算 | 第三方包 | 标准库 |
| --- | ---: | ---: |
| 去重后实际分歧的成对请求 | 20/20 | 20/20 |
| 平均源码读集对称差 | 76.80 项 | 20.75 项 |
| 同一后验下相对只看缺省路径的前景字节节省 | +2.86 点 | +3.84 点 |
| 相对只看缺省路径的前景读次数节省 | −11.73 点 | −15.26 点 |
| 相对最强零态的两轴联合事后上界 | −0.72 点 | +2.37 点 |

用回执逐条复算路线位、实际缓存命中和前景／含预热读量。同一请求的各缓存臂产生相同程序输出和有序逻辑读集。以同一空缓存成本归一化，分别在 41 个权重下用独立整数动态规划复算冻结的事后上界。第三方包和标准库的工程门、严格验收门均保留 `FAIL`。正式 H03 行动、真实七天及 PS-06 为 `NOT_RUN`。 [独立核对、原生结算及资源账](ni5-conditional-demand-evidence/)

完整冷跑复建 120 个窗口，实际执行 560 波及 1,680 个隔离子进程。另复放 32 波、96 个子进程。11 项稳定签名匹配，原生结果、分支审计和冻结评分逐字节一致。原生结算耗时 89.938 秒，子进程 CPU 352.294 秒，峰值 RSS 66,092 KiB，全部复建和复验墙钟 134.268 秒。外部模型调用、GPU 和新增费用为零。 [结算资源账](ni5-conditional-demand-evidence/cold/settlement-resources.json)

## 复建

解压交接 ZIP 到 `handoff/`，将 `verify-offline` 放在同级目录并执行 `bash verify-offline`。`PISCES_PYTHON` 可指定原冻结的软件环境。`ROOT` 指该解包目录的上级，`EVIDENCE` 指本仓库的 `ni5-conditional-demand-evidence` 路径。 [断网复建脚本](ni5-conditional-demand-evidence/verify-offline)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$ROOT/handoff/nc/ni:$EVIDENCE/../ni5-cache-hybrid-evidence"
python3 -B "$EVIDENCE/independent_routes.py" "$ROOT/rebuild/cold"
```
