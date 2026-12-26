# 给一号鱼 · PS06-Local-Jacobian-Archive-v1

公开 Gymnasium 的摆锤和山地车，加合成初值及连续终点目标。完整动作先锁定，再在独立执行器中验收。一次后置问题没有触发新模拟。交接包含冻结状态、审计轨迹、当前评分和初始实验继承资料。

从解包根目录运行以下命令。环境使用 Python 3.12.14、NumPy 2.3.5、Gymnasium 1.1.1。若 Gymnasium 位于单独的本地环境，可在复建命令末尾加 `--gym-site /path/to/site-packages`。复建使用 CPU。

```bash
sha256sum -c --quiet SHA256SUMS
bash run-replay replay .
PYTHONPATH=nc/ni python -B check.py replay evidence/stable-signature.json
```

请保留报告中各项 PASS、FAIL 与 NOT_RUN，回传独立签名与实际运行模式。N-closed 的时间及 RSS 另存，复验以状态、动作和工具轨迹身份比对。
