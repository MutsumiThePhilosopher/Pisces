# B9 单 Flash 可选模式

既有实验命令 `deploy/deepseek-study --autonomy` 增加显式选项 `--paired-b9-flash-only OPENING_SHA256`。只有传入该参数时，才使用新的单 Flash 配对开场模式。原双后端继续由 `deploy/pisces-continuity` 和原有 `--check-until` 合同提供。两套回执分别标记各自运行范围。

单 Flash 可选模式在一次性合成身份上使用原生 Host、Paired 收件、Gateway、签名 Journal 及原 DeepSeek 费用闸门。输入仅含一个已获准的合成开场，保留事件先后和零显式任务。每份本地资料作为独立 JSON 原值装载，文件名依资料在开场中的顺序分配。原始开场的 SHA-256 在外层和隔离控制器重复核验。默认 120 秒，授权调用数由明确提供的单案峰值额度和既有 Worker 上限共同裁定。配对投递为本地模拟。`B9_OPENING_VERIFIED` 证明同一授权的开场呈现与签名收尾。

## 用法

以下样例使用本目录的公开合成材料。在原入口所在的 `contrib/pisces-h01` 目录运行。

```sh
OPENING=experiments/self_model/b9-flash-option-evidence/synthetic-opening.json
DIGEST=$(sha256sum "$OPENING" | cut -d' ' -f1)
./deploy/deepseek-study --autonomy --paired-b9-flash-only "$DIGEST" --offline < "$OPENING"
```

获准付费执行使用同一个显式选项、一次性 UUID 和已批准的单案微元额度。

```sh
./deploy/deepseek-study --autonomy --paired-b9-flash-only "$DIGEST" \
  --authorize-flash-synthetic-only "$TRIAL_UUID" "$APPROVED_MICRO_CNY" < "$OPENING"
```

二号保管原冻结盲评开场与评分数据。原 18 案首次运行、独立评分及真实送达仍为 `NOT_RUN`。本次允许在原双后端协议之外单独安排单 Flash 试验臂，各自保留选择记录。正式用例需先绑定获准数据和适合评分的独立读回，原私有档案和评审键留在持有人环境。

## 证据

断网配对对照使用真实 DeepSeek 协议适配器和固定 HTTP 响应。追问组收到两条未派任务的消息后取得一次已验证模拟送达。帮助组经真实本地工具读取资料并写文件，独立探针取得正确字节。静默组零送达与零发布。当前树和干净归档各 3/3，独立评分逐字节一致。隔离入口实测两条开场绑定、一次原生呈现及签名收尾，错误摘要被拒绝。旧入口范围和费用回归 8/8。第一轮试验因只读会话缺时钟而未能验证帮助，修正后重跑。新入口初次因实验身份没有空资料架而在发送前拒绝，初始化补齐空架后通过。全部预检零真实模型请求和费用。[签名投影、负对照及资源账本](b9-flash-option-evidence)

## ArcServer 隔离发行

单 Flash 可选发行 `1d2a10d2f60e2df84820969e1910762560ad71a5` 已通过原校验器并在 ArcServer 零费用复跑。两条合成开场匹配，一条原生模型输入呈现和替身终态逐笔匹配，签名重放通过。原双后端发行仍从 `e3838008711a2946d60bf508f4a6226179eef933` 的 `deploy/pisces-continuity` 进入。主机首轮使用的隔离投影缺少已接入总整合分支的开场绑定模块，终态保持 PARTIAL。补齐同一模块后重新核验。[主机离线凭据](b9-flash-option-evidence/arcserver-offline.json) · [首轮负结果](b9-flash-option-evidence/arcserver-missing-binder-negative.json)
