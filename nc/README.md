# Pisces H05-NC 独立 CPU 研究源码

公开基线为 0a581fb。此分支只包含独立研究代码和运行说明。没有部署入口，也没有接入主实例。未发布权重、样本、密封读集、运行日志、原始交付或实验分支历史。部分历史核查脚本依赖本地证据，无法单凭此快照重新核查历史成绩。

## 目录

- frozen、decay、drift、keyfit、early、bank、revoke 涵盖冻结 CMM、保持、读出和撤回实验。此组依赖另行获准的 checkpoint，REC 指向本地恢复目录。
- next 和 cycle 包含共享投影、递归推演、空闲演化和对照模型。
- behavior 和 output 分别检验跨库定位和真实数值输出。output 的输入来自已安装发行包，使用受限函数集合，不执行上游示例文本。

## 离线运行

使用 Python 3.12 和 ENV.lock 对应的 CPU 依赖，保留仓库相对路径。生成模型会消耗本地 CPU 并写入当前目录，请使用新副本。以下先生成公开任务需要的冻结编码器，再运行数值输出实验。前两步的 SymPy 投影训练还需要 Click 8.4.2、attrs 26.1.0 的本地发行包供来源抽取。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd nc/next
python sources.py
python fit.py 11 23 47
cd ../output
python data.py
python train.py
python predict.py
python truth.py
python score.py
python cross.py
python paired.py
```

跨进程密封检查另需 Linux 和 libseccomp，可在 output 运行 python sealed.py。预测与真值分步生成。该实验只评估有限数组和指定操作，未通过通用程序理解、主记忆、递归优势或独立空闲收益验收。N10 至 N13 未运行。
