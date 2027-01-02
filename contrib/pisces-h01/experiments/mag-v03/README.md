# Pisces MAG v0.3

MAG v0.3 用合成 SQLite 桌面测试三流模型的承诺回忆、查证、写入与撤回。命令从本目录运行。依赖版本见 [Linux 锁文件](multistream/memory/v03/requirements-linux.lock)，合成测试可在 CPU 上运行。

```sh
python -B -m unittest discover -s tests -p 'test_mag03_*.py'
```

测试覆盖合成世界、因果回执、跨段重放、恢复、微型 Qwen3 和运行包校验。它们使用随测试生成的样本与微型模型，完整模型实验需另行准备冻结检查点。

## 冻结数据与模型运行

将 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 固定修订的文件放在 `assets/base/`。准备数据集只需 [校验清单](assets/baseline.json) 中的非权重文件。运行时还需基座权重，以及 `assets/t0/` 下由清单指定的原始三流通道参数和 T0-v3 LoRA。完整检查点由复现实验者提供。加载前会校验文件摘要，数据集由固定的合成种子及排除索引重建。

```sh
python -B -m multistream.memory.v03 prepare --output .pisces/run
python -B -m multistream.memory.v03 smoke --device cpu --output .pisces/run --batch 8 --microbatch 4 --workers 0
python -B -m multistream.memory.v03 replay --output .pisces/run/paired
```

对应结果保存在 `manifest.json`、`smoke.json`、`audit.json` 与 `paired/replay.json`。生产规模实验条件和复现边界见 [操作说明](multistream/memory/v03/OPS.md)。

## 已记录的探索结果

两世界的初步对照包含 8 个分支。显式承诺注入基线 B2 通过 8/8，自主 M0、M1 和清零对照均通过 4/8。独立绑定集有 12 个世界、48 个分支，B2 通过 48/48，M1 和交换组各通过 24/48，M1 的 12 个应写分支均失败。两项先导支持继续定位证据读取失败，样本规模和单种子设计限制外推。原 G1 保留 **FAIL**，旧 B2 应写 93/100，300 个负例无误写。
