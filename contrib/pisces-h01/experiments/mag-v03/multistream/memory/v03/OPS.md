# MAG v0.3 运行说明

Linux 依赖版本见 [requirements-linux.lock](requirements-linux.lock)。该锁文件面向 Python 3.12 和 CUDA 12.6 版 PyTorch。CPU 验证使用对应平台的 CPU PyTorch。

运行包根目录需要 `assets/baseline.json`、基座及 T0 文件，以及冻结合成清单或源码检出中的合成排除索引。切换设备、精度、种子或评测组时启用新的输出目录。

先运行 `prepare` 检查数据摘要，再运行 `smoke`。使用 `replay` 从分段记录重新核算回执、行动和评分。保留每组的配置、检查点 ID 和结果范围。完整 GPU 训练和云算力验收需要按目标环境单独核对。
