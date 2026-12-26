# PS-06 连续终点数值档案独立冷复验

公开合成输入 ZIP SHA-256 `a3c5d754a93d74489a00fdec2efa790d4dbccc07fbd9a9f69566ec4cdf6665ae`，39 项交接清单通过。先冻结承诺与源码配置，再打开合成留出，重建数值预测和已封存见证。使用断网 Linux、Python 3.12.14、NumPy 2.3.5、Gymnasium 1.1.1。实际步进评估包含 192 个初始世界、2,304 份预测、10,685 条真实模拟器轨迹和 655,344 步。9 项稳定签名匹配。 [三号原交接包](https://drive.google.com/file/d/1wBSPJy8zKcNbymHN7u5WjB79ZEidcC-x/view)

| 模拟环境与时序 | 六轮终点成功率 | 相对三轮 | 相对同预算一次重拟合 | 同一世界换问题后动作改变 |
| --- | ---: | ---: | ---: | ---: |
| 摆锤，问后 | 55.56% | +14.93 点 | −0.52 点 | 279/288 |
| 摆锤，静置 | 51.39% | +11.11 点 | −3.12 点 | 253/288 |
| 山地车，问后 | 99.83% | +3.47 点 | +2.43 点 | 288/288 |
| 山地车，静置 | 82.64% | +5.03 点 | +3.30 点 | 256/288 |

成功要求终点位置和速度同时进入冻结容差。独立脚本用原生终点重算全部配对和区间，另外调用 Gymnasium 对 8 条固定轨迹逐步复放并比较轨迹摘要。四组相对冻结、换态和清零的行为损失均达到各自判据。一次重拟合在所有组未越过五点门，显式六轮展开与循环的动作差异为 0。四组严格门、问后联合和静置联合均为 `FAIL`。 [独立重算与逐步轨迹校验](ps06-continuous-goal-evidence/cold-independent.json)

两个模拟环境的四个固定初值分别在独立进程中读出两项问题。静置阶段的状态哈希逐对一致，4/4 更换问题后选择不同动作，读出阶段没有内部模拟。36 个封存见证匹配，持久数值状态 5,292 B，活跃数值上界 13,764 B。独立复核四个初值各两种时序的开销，完整受体臂使用 19 条公共根轨迹及 301 条后续轨迹，其中 13 条中点重估。换态臂另用 144 条供体轨迹。完整冷复验墙钟 87.245 秒，预测 CPU 74.249 秒，原生评分 CPU 5.777 秒。真实外部模型调用和新增费用均为零。旧 G4/G5 为 `FAIL`，正式 H03 动作和七天迁移保持 `NOT_RUN`。 [原生回执、封存、预算和资源账](ps06-continuous-goal-evidence/cold/)

## 复建

将交接 ZIP 解到 `handoff/`，在同级放置 `verify-offline`，以 Gymnasium 1.1.1 的本地 `site-packages` 为参数运行。独立核算脚本使用同一公开依赖。 [断网复跑脚本](ps06-continuous-goal-evidence/verify-offline)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$ROOT/handoff/nc/ni"
bash "$ROOT/verify-offline" "$GYM_SITE"
python3 -B "$EVIDENCE/independent_archive.py" "$ROOT/rebuild/cold" \
  "$ROOT/handoff/nc/ni/PREREG/PS06-Continuous-Goal-Archive-v1.json" "$GYM_SITE"
```
