# 后端并发、摘要故障与真实Token基准（2026-12-01）

本次补齐真实HTTP/SSE、JWT、Redis限流/会话租约和SQLite原文归档的受控基准，以及单独的真实摘要/回答Token小样本。并发基准使用可控模型替身，不把它写成千问API或完整工具Agent的100并发能力。

## 1. 为什么测，比较什么

用户提出的“100并发下摘要超时导致请求失败15%→0%、上下文Token下降30%”是举例，本次不将这些数值作为必须达到的目标。

找到2026-11-26强化前的真实源码快照，其119个受保护文件与当时保存的SHA256全部一致。与2026-12-01当前代码在相同Python运行时、相同硬件、相同数据及参数下比较；历史依赖声明保留。旧代码已经具备双层租约及摘要失败降级，因此不能声称这些功能从无到有使失败率下降。

- before：已有分批摘要，全部批次成功后才提交摘要/水位；失败保留原文及旧摘要。
- current：完成连续完整问答前缀即提交；后段失败返回PARTIAL，下一轮从已提交水位继续，并保留有界历史证据兜底。
- 两个代码快照还包含历史检索等其他差异，因此整条请求延迟不能全部归因于某个函数改动。租约正确性另作定向故障检查，不伪造“去掉SQL保护”的生产版本。

旧源码归档：`evals/freezes/chat-backend-before-20261126.zip`，其中frozen-manifest.json可核对原119文件；不含.env、API密钥或用户数据库。

## 2. HTTP并发负载

- 并发分别10、30、100，实际记录完整请求生命周期峰值在途数；每个用户使用自己的会话。
- 每个会话预置相同20轮已完成巡检问答；准备数据的写入不计入HTTP请求耗时。每组执行3波新请求，每波结束后才进行下一波，同一会话不故意并发写。
- 正常组与摘要超时组分别运行；每种条件3轮，旧/新代码顺序交替。失败、HTTP拒绝及SSE error保留，不从分母移除。HTTP200但收到error不能算成功。
- 使用真实生产/chat路由及Pydantic、JWT鉴权、Redis滑动窗口限流。每用户3个请求低于默认10次/分钟，不关闭正常限流。
- HTTP服务器有独立事件循环线程，客户端使用另一事件循环，通过127.0.0.1真实TCP连接；不是ASGITransport内存调用。单机共享CPU与磁盘，不等于跨机器部署。
- SQLite使用每组新建独立文件；Redis只连接127.0.0.1:6391/15，并仅清理本次随机用户前缀的锁及限流键，不触碰业务6379或任何业务SQL库。

为让小历史多次进入压缩，测试参数显式设置为：history_window=20、keep_after_compress=10、context_budget=8192、summary_budget=256、summary_input_budget=1600、max_summary_batches=16、summary_timeout=1秒、compression_timeout=8秒、turn_timeout=30秒、lease_seconds=40秒、retry_cooldown=0。它们不是生产默认参数，全部记录在protocol.json。

摘要模型替身正常等待5ms并返回固定摘要；回答替身等待20ms并通过标准answer事件返回包含本人标识的固定文字。测试不运行产品工具、图检查点或真实模型供应商排队，也没有Embedding调用。

超时组预先每5个用户选1个，仅在首波第2次摘要调用中注入3秒可取消等待，触发1秒单批超时。此20%是故障用户的设置比例，不是测出的线上/供应商超时率；后续波次恢复正常，观察重试。摘要调用、原文标签重复和输入UTF-8估算单位另列，不能把这些估算单位称为API Token。

## 3. 结果

<!-- RESULTS_START -->
正式36组共5040个真实HTTP请求，逐轮SQL归档核对通过；代码与评测器指纹核验通过。

下表P95是三轮各自P95的中位数，秒；失败率含SSE错误，不把HTTP200直接当成功。

| 负载 | 并发 | 版本 | 完成/请求 | 失败率 | 三轮P95中位数 | 峰值在途请求 |
|---|---:|---|---:|---:|---:|---:|
| normal | 10 | before | 90/90 | 0.00% | 1.400 | 10 |
| normal | 10 | current | 90/90 | 0.00% | 1.990 | 10 |
| normal | 30 | before | 270/270 | 0.00% | 2.324 | 30 |
| normal | 30 | current | 270/270 | 0.00% | 3.636 | 30 |
| normal | 100 | before | 900/900 | 0.00% | 5.970 | 100 |
| normal | 100 | current | 900/900 | 0.00% | 9.002 | 100 |
| summary_timeout | 10 | before | 90/90 | 0.00% | 1.949 | 10 |
| summary_timeout | 10 | current | 90/90 | 0.00% | 1.962 | 10 |
| summary_timeout | 30 | before | 270/270 | 0.00% | 2.434 | 30 |
| summary_timeout | 30 | current | 270/270 | 0.00% | 3.688 | 30 |
| summary_timeout | 100 | before | 900/900 | 0.00% | 6.247 | 100 |
| summary_timeout | 100 | current | 900/900 | 0.00% | 9.042 | 100 |

normal为正常负载；summary_timeout为首波固定用户第2批摘要注入超时。两个版本观察到的请求失败率均为0，不能声称15%降到0%。新版在本SQLite负载下P95更高，未测出端到端提速。

100并发故障负载共三轮，每版900个请求、其中60个发生预设摘要超时：旧版每次未提交新进度，新版每次已提交8条消息（4轮完整问答）；这60个请求两版均完成。旧版重试再次出现此前成功模型调用中的原文消息标签共540个，新版为0。标签统计用于定位重复处理，不等于Token或整轮事实质量。

100并发时正常/故障负载的摘要替身调用：旧版1200/1380，新版1500/1560。故障增加的额外调用由180降为60，但新版故障组总调用1560仍高于旧版1380。不能只摘额外调用降低而隐去正常开销和总调用增加。

程序回归19通过、10因未配置MySQL跳过。额外的真实HTTP/Redis/SQLite租约定向10项检查全部通过；没有将跳过项当作MySQL压测结果。
<!-- RESULTS_END -->

## 4. 双层租约定向故障验证

`scripts/benchmark_chat_leases.py`使用真实JWT、HTTP、独立SQLite和6391 Redis，10项断言通过：

1. 100请求同时竞争一个会话，1个成功、99个409，数据库只保存一轮。
2. 模拟删除本次Redis锁后，未过期SQL租约仍拒绝另一执行者，HTTP409。
3. 仅在独立测试库模拟SQL租约过期，再由新owner接管；旧owner不能保存助手回答。
4. 旧owner不能释放新owner的SQL或Redis租约。
5. 完成请求再次提交相同request_id返回409，原文没有重复追加。
6. 不同认证用户使用相同session_id和request_id，回答仍保持本人身份。
7. 检查结束没有残留有效SQL租约。

竞争试验为了单独观察互斥，将该试验进程内限流放宽至120次/分钟；生产配置未变。99个409是主动保护，不能算成99个成功，也不能拿它们声称容量故障率99%。每项实际输出另存lease结果。

## 5. 真实Token小样本

`scripts/benchmark_chat_tokens.py`顺序运行两版，各2个用户、每用户2次请求，共4次请求/版；历史内容与并发负载相同。每版显式使用qwen3-omni-flash、temperature=0、max_tokens=128、SDK max_retries=0，摘要和回答使用同一模型，过程中不切模型。

本地给固定用户首波第二批摘要注入一次等待超时；这次等待没有发送模型HTTP请求，也不伪造usage。真实模型调用采用生产默认的20秒单批和40秒总摘要等待，turn_timeout=90、lease_seconds=120；因此这组顺序样本不与并发组的1秒故障阈值混为同一次实验。

两版各14次真实API调用（10次摘要、4次回答），28次均取得usage，4次回答/版全部完成。输入Token：

| 阶段 | before | current | 解释 |
|---|---:|---:|---|
| 摘要输入 | 3482 | 3270 | 本次样本减少约6.09% |
| 回答输入 | 1805 | 1824 | 本次样本增加约1.05% |
| 摘要＋回答输入 | 5287 | 5094 | 本次样本减少约3.65% |

输出Token另保留在usage报告：摘要269/282，回答366/336。没有Embedding、产品工具或事实模型抽取调用，不称全系统成本。usage账本中的价格是以前记录的参考原价，实际账单未知；此处只采用实际Token，不宣传费用下降。

只有4次请求/版，且最终生成受模型行为影响，不足以证明稳定、普遍的3.65%收益，更不能改写为30%。这组问题无独立答案质量评分，不用少Token替代回答正确性。

## 6. 预检、首次失败与测量限制

- 10并发pilot-v1和100并发pilot-100-v2用于流程检查，单独保留，不计入正式3轮结果。
- pilot-100-v1在种子准备时发现基准工具将用户编号和轮次直接拼接导致ID冲突（用户1第10轮与用户11第0轮）；修正为带结构的JSON编码，并新增真实SQLite回归。该次未进入HTTP负载，不当作业务请求失败。
- formal-v1是完整三轮先行记录，但期间独立租约验证与测试准备发生过资源重叠，另补Redis租约残留观测。为了正式延迟口径统一，全部条件从头在formal-clean-v2重跑，不从两次中挑更好的一次。两次原始结果都保留。
- 真实Token首次预检继承了与显式.env不一致的终端同名变量，首个请求鉴权失败后立即停止，未继续批量调用。修正--env-file优先级后两版完整重跑，首个失败记录保留，不伪填失败请求usage为0。
- 正式运行前后检查两版源码和评测器指纹；聚合报告明确验证结果。并发负载的同一语料和参数不会据成绩修改。
- P95汇总取各轮P95的中位数，不是合并样本P95。首个answer事件耗时不是逐Token TTFT。
- 0次观察到失败不能当作任意负载下失败概率为0或生产SLA。默认SQLite有写入串行化，其他部署/数据库/真实模型容量需独立验证。

## 7. 复现

本次逐请求结果、摘要调用记录及独立测试数据库保存在工作区：`C:\Users\25240\Documents\Codex\2026-11-17\d-rag-agent\work\chat-benchmark-20261201`。正式并发结果为`formal-clean-v2`，租约检查为`leases-v1`，真实Token为`live-token-v2`，逐轮SQL核对为`archival-audit.json`；此前失败和预检目录一并保留。项目内`evals/baselines/chat-backend-benchmark-20261201.json`保存汇总结果、来源指纹与测试范围。

在项目根目录先安装requirements.txt和requirements-dev.txt，启动独立6391控制Redis。第一次使用新目录解压历史源码，再运行：

```powershell
Expand-Archive evals/freezes/chat-backend-before-20261126.zip evals/runs/chat-before-replication
.\.venv\Scripts\python.exe scripts/benchmark_chat_backend.py run --before-root evals/runs/chat-before-replication --source-root . --output evals/runs/chat-benchmark-replication --concurrency 10 30 100 --trials 3
.\.venv\Scripts\python.exe scripts/benchmark_chat_leases.py --source-root . --output evals/runs/chat-leases-replication
.\.venv\Scripts\python.exe scripts/benchmark_chat_tokens.py --before-root evals/runs/chat-before-replication --source-root . --output evals/runs/chat-tokens-replication --env-file .env --model qwen3-omni-flash
```

性能对照应单独顺序运行，避免与OCR、其他压测或模型补测并行。输出目录禁止覆盖；不要只保留多次结果中最好的一次。真实Token补测每版默认最多24次API调用，首次接口错误后停止，默认应用模型配置不修改。

本次只补基准工具、可复现冻结资料和报告，没有为追求数字修改聊天业务、摘要策略、租约或数据库配置。简历应根据测出的可用性与恢复能力描述，延迟与Token结果也保留。
