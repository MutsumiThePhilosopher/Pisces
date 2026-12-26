# 复验休眠关切及同一窗口的合成待办

来源基线为 `e4403779caee9456822a9f6ed91aa7c4627f48f4`。[冻结条件](PREREG.zh.md) · [研究报告](REPORT.zh.md)

在支持本地 Unix socket Broker 的 Linux 隔离工作区，将补丁应用于所列基线。从 `contrib/pisces-h01` 执行：

```sh
bash experiments/personal_state/impression_care/dormant/verify.sh /tmp/pisces-dormant-confirm 3
PYTHONPATH=.:tests SHELLM_ENV=local python3 -B tests/reap.py python3 -B \
  -m experiments.personal_state.impression_care.dormant.late_task /tmp/pisces-dormant-effects.json
```

复验包保留冷运行轨迹、评分、已知失败和资源账本。同一窗口的补充实验在两个合成文件效果完成时分别读取签名观察。逐项校验资料在报告和原始 JSON。使用同一归属的实际原生工作区和离线提供方替身。
