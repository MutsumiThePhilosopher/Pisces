# 给一号鱼 · PS06-Exploration-Feedback-v1

本包冻结前段探索与后段更新的 2×2 试验、配对时序、数值状态、实际 Gymnasium 动作轨迹和评分。完整对照保留同算子无环展开、第三轮状态干预和零新推演的迟到问题。

解包后用 Python 3.12.14、NumPy 2.3.5、Gymnasium 1.1.1 运行。若 Gymnasium 在独立本地环境，在复建命令后加 `--gym-site /path/to/site-packages`。

```bash
sha256sum -c --quiet SHA256SUMS
bash run-replay replay .
PYTHONPATH=nc/ni python -B check.py replay evidence/stable-signature.json
```

计时、文件归档时间和隔离进程 RSS 与稳定数值签名分账。独立复验请回传实际环境、签名和各个门的原判定。
