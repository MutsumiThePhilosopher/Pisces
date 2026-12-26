# 无指定任务的离线启动预检

冻结提交 `72b52fa009393d65acd12b6bdd2b168f535a7520`，Python 3.12.14。`result.json` 为冷检出记录，与工作区结果逐字一致。末次签名终态用于核对 1 次或 0 次本地计算用量和空待结算表。资源文件按实际时间、用户态、内核态秒数排列。已失败的探索、配置和 90 秒超时路径见正文。签名测试身份目录保留在隔离工作区，公开记录仅包含事件类型、计数和控制结果。 [启动预检与失败记录](../REAL-AUTONOMY.zh.md)

使用仓库的原生测试依赖，从 `contrib/pisces-h01` 运行。运行需要可用的本机 Unix 套接字和临时隔离目录。

```sh
SHELLM_ENV=local PYTHONHASHSEED=0 PYTHONPATH=.:tests \
python tests/reap.py python -B -m experiments.self_model.autonomy_preflight \
  --out /tmp/pisces-autonomy-preflight-new.json
```

模型替身仅提供固定 DeepSeek 协议响应，真实模型请求为零。动作成功由实际本机文件内容独立读回确认。
