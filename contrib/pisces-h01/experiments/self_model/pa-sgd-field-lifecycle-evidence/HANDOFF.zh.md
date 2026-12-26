# Pisces｜PA-01 公开对话的字段生命周期

本包只共享算法源码、公共协议、复建输入种子、摘要和合计分数。所有原始对话、逐条记录和已拟合权重由复验者本地重建。

准备原公开 SGD Git 工作树，固定提交 e852981ae34990f4358979625854259302feaa78，以及已经交接的 PA01-SGD-Paired-Residual-v1 种子与配对代码包。前包 SHA-256 为 d7a71b5115e457f9d2e00a3baf153d349678b81b7155d9a6621fe866b3582b77，本包不重复附带前包的排除名单。使用 Linux、CPython 3.12.14、NumPy 2.3.5、SciPy 1.17.0 和 libseccomp2。 [原配对复建包](https://drive.google.com/file/d/1fW7k3xiYxkOW5_x-wjUKR-25CnX6A4CM/view)

从当前解压目录执行下列命令，最后一个路径应当尚不存在。

~~~bash
bash rebuild.sh /本地/SGD /本地/旧PA配对包.zip /本地/复验新目录
~~~

请先读报告里的计分范围。原双侧新对话队列没有合格配对。单侧补验只给未见受体评分，旧对话只提供同输入的历史捐赠。两套门分别登记。单名额效用使用真实公开标签的离线模拟。

[状态合同](nc/ni/PA01-SGD-Field-Lifecycle-v1-CONTRACT.zh.md) · [实验报告](nc/ni/REPORT-PA01-SGD-Field-Lifecycle-v1.zh.md)
