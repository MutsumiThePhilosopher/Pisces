# B9 观察器读回归因冷复验

候选 `02c7a2f74a8357575a8a58aeaedbb9d927d91083`。二号公开合成复验包 SHA-256 `9305215a2ec09abaf0465714c67650f0963b8a3f966da0427a5b2caecc7f4f92`。随附测试脚本 SHA-256 `5d6b3ed08b034b5992450fcaed44c8e35e5091dca53362ae62f7f9fe1e03e5d8`。

安装仓库的测试依赖后，从 `contrib/pisces-h01` 运行。测试依赖本地 Unix 套接字。网络和模型均使用合成夹具。

```sh
SHELLM_ENV=local PYTHONHASHSEED=0 PYTHONPATH=.:tests \
PISCES_AUTONOMY_ATTRIBUTION_RESULTS=/tmp/pisces-observer-attribution.json \
python tests/reap.py python -B \
  experiments/self_model/observer-links-evidence/test_readback_attribution.py
```

`resources.txt` 依次记录冷复跑的实际、用户态和内核态秒数。当前树与冷检出产出的 JSON 字节相同，与二号证据逐字段一致。
