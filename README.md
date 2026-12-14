# 智能客服 Agent（RAG + ReAct，前后端分离）

基于 **LangChain 1.0 + LangGraph** 的企业级智能客服系统，当前以扫地/扫拖机器人场景为例。
后端为 **FastAPI 微服务**（SSE 异步流式），前端为 **Streamlit**（纯客户端），两者通过 HTTP 完全解耦。

> 知识库与业务数据均为示例，可替换为任意行业的知识文档与数据库。

## 技术栈

| 层 | 技术 |
|---|---|
| 智能体框架 | LangChain 1.0 `create_agent`（ReAct）+ LangGraph 运行时 |
| RAG | Chroma 向量库 + DashScope `text-embedding-v3`（向量空间/分块版本隔离）+ FAQ完整问答与普通资料递归分块 |
| 大模型 | Qwen（OpenAI 兼容协议接入） |
| 后端 | FastAPI + SSE 流式输出（异步链路） |
| 前端 | Streamlit（纯客户端，通过 HTTP 调后端 API） |
| 数据 | SQLite（用户 / 记录）+ SQLite 或 MySQL（原文 / 长期记忆）+ Chroma（知识向量） |
| 认证 | JWT（登录签发 / 接口鉴权 / 用户身份注入 Agent） |
| 限流 | 控制Redis ZSET滑动窗口（Lua原子）；开发模式可使用单进程内存兜底 |
| 可观测性 | Langfuse（链路追踪 / token 成本 / 按用户筛选） |
| 外部工具 | MCP 协议接入（天气服务） |
| 会话记忆 | SQL 原文档案 + 分批摘要水位 + 有界上下文 + 跨会话事实检索；Redis 事实缓存与 Redis / 内存快速租约 |
| 配置 / 日志 | YAML 配置 + 分级日志 |

## 核心特性

最近更新及验证范围见[项目更新与验收](docs/项目更新与验收_20261214.md)。当前默认应用数据库仍为SQLite，已验证的MySQL适配和专用测试库单独说明。

- **RAG 知识问答**：PDF/OCR或TXT解析 → FAQ完整问答/普通资料递归分块 → 向量化 → 混合召回与重排 → 带来源原文 → Agent回答
- **多工具 ReAct**：内置工具 + MCP 外部工具（RAG 检索、天气、定位、用户 ID、月份、外部数据、报告上下文注入）
- **中间件体系**：工具调用监控（异步）、动态提示词切换、完整请求预算与按阈值压缩旧轨迹；复用LangChain摘要组件，原始消息/近期完整工具批次保留，摘要失败且仍超限才停止，见[Agent模型请求预算](docs/Agent模型请求预算说明.md)。
- **工具参数校验**：原生调用在执行前按工具Schema检查；非法JSON/参数整批不执行，每个执行最多纠正一次，预算随检查点保存。恢复时尚未校验的调用通过校验后展示一次action，历史调用继续去重，见[工具参数校验与一次纠正](docs/工具参数校验与一次纠正.md)。
- **工具调用轨迹可见化**：结构化流式输出（`action` / `answer` 分离），前端展示 Agent 每一步调用了什么工具
- **MCP 外部工具接入**：天气服务通过 MCP 协议接入，客户端零改动即可切换服务商
- **JWT 认证**：登录字段校验与按IP限流；验签后查询账号是否存在/停用，用户身份经runtime context注入工具。旧用户库只增量增加状态列，见[登录与账号校验说明](docs/登录与账号校验说明_20261203.md)。
- **接口限流**：按用户每分钟限流，Redis ZSET 滑动窗口 + Lua 脚本原子化（消除并发竞态），超限返回 429
- **链路可观测**：Langfuse 自动追踪模型调用、工具调用、RAG 内部链路的耗时与 token 成本
- **原文档案与工作上下文分离**：SQL 保存原文和请求状态，模型只接收预算内摘要、相关记忆和近期问答；摘要成功也不删除原文。
- **分批摘要**：动态扣除指令和阶段摘要预算，长消息可拆分；按完整问答前缀逐段事务提交摘要/水位，后段失败保留已提交进度，半轮半成品不提交。
- **跨会话长期记忆**：统一读写分析，规则优先、模型至多一次补充；支持对象/冲突、更正/遗忘屏障与来源追溯；SQL字段/关键词与独立Chroma语义召回结合。
- **固定事实旁路缓存（可选）**：每用户一份固定事实，命中读取、未命中查SQL并回填，写后失效与Outbox补偿；保留遗忘及来源检查。默认关闭，按实测收益启用，无目录或双读取模式。
- **历史问答混合检索**：先按用户、会话和时间过滤，再用BM25Plus＋独立Chroma语义召回、RRF融合，SQL复核后补齐双方原文；支持冷原文恢复和预算内问答节选。
- **会话并发保护**：控制Redis/开发模式内存快速租约配合SQL权威租约；同会话互斥，可选request_id持久去重。Docker设置REDIS_CONTROL_REQUIRED=1，控制服务不可用返回503。
- **前后端分离**：FastAPI 后端 + Streamlit 前端，通过 REST / SSE 通信
- **真实数据**：用户与使用记录存于 SQLite，替换原 mock 数据
- **知识库增量入库**：文件 MD5 去重，避免重复向量化
- **混合检索**：Chroma 语义召回 + BM25 关键词召回（jieba 中文分词），通过 RRF 融合排名；空库安全返回，当前实例成功入库后自动清除 BM25 缓存，下次查询重建。

### 混合检索验证与边界

执行 `.venv\Scripts\python.exe -m pytest tests/test_hybrid_retriever.py -q` 可验证空库、空白文档、查询参数、融合去重、中文关键词召回、自定义返回数量，以及入库后的索引刷新。

其中效果对比采用受控场景：模拟向量召回漏掉“滤网”资料，检查混合召回是否补回该资料。它验证关键词分支能补漏，不代表真实知识库上的整体质量提升；正式评估还需固定问题集与相关文档标注，比较 Recall@k、MRR 和延迟。

BM25 在当前进程内懒加载并缓存。缓存刷新覆盖当前实例的 `load_document()` 入库；其他进程或脚本直接修改 Chroma 后，已有服务实例需要重启才能重建 BM25。当前实现每路召回相同数量的候选，再融合返回指定数量。

### PDF扫描件与图文混合入库

PDF入库按页提取文字，扫描页由本地RapidOCR识别，混合页补充图片区域文字；保留文件、页码及提取方式。FAQ按编号问句保留完整问答，可在同文件内跨页；普通说明继续递归字符切分。预览不调用Embedding，显式`--apply`才入库；失败重试使用稳定ID。

2026-12-09默认接入按内容结构分块。新库位于`data/knowledge_faq_v1`，集合与MD5清单同时按Embedding空间和解析/分块版本隔离；原`chroma_db`与旧清单保留。删除已替代的检索后相邻块补齐，未启用自动子问题分解。重建、切换、回退及测量边界见[按资料结构分块说明](docs/FAQ结构切分接入说明.md)。运行中的后端需重启才能装载新配置，不能仅凭文件已更新认定旧进程已切换。

流程、配置、资源边界与复现命令见[PDF与OCR入库说明](docs/PDF与OCR入库说明.md)。OCR质量、关键词召回与真实Embedding混合检索分别报告，不把程序替身测试作为识别效果。

### 当前记忆主链路

2026-11-25升级增加统一记忆读写分析、按需检索和持久遗忘屏障，删除同时约束近期消息、摘要、历史回查、缓存与旧检查点。逐文件前后对照见[记忆路由与遗忘改造说明](docs/记忆路由与遗忘改造说明.md)。Embedding配置已生效，切换模型使用独立集合重建，旧向量不混查。 最终回归209项通过、107项MySQL未配置跳过；40题定向冻结首测旧记忆16/40、新记忆36/40，最终已知题回归仍36/40，另48例抽取F1为98.46%。评测器修正、剩余4题问题和费用口径见[记忆路由与遗忘验收报告](docs/记忆路由与遗忘验收报告.md)，均不是线上准确率。

阅读 [记忆模块说明](docs/记忆模块说明.md) 了解当前代码；[代码清理说明](docs/代码清理说明.md) 对照合并和删除内容。聊天业务只保留 services/chat_service.py 的 ChatService，原文/摘要/事实/检查点统一由关系库保存，Redis额外缓存结构化事实查询，Redis/内存租约组件负责快速互斥。

历史缓存隔离与续期实验（已由当前旁路缓存替代）见[Redis缓存隔离与续期改造说明](docs/Redis缓存隔离与续期改造说明.md)。2026-11-26补上命中位置节选、摘要前缀续跑、全量历史倒排候选和统一会话删除，见[本轮实现与验证](docs/memory-hardening-20261126.md)。归档默认90天、不活跃会话清理默认180天，维护命令默认预览；普通事实独立过期仍未全面接入。

本轮本机验证233项通过、114项专用MySQL未配置跳过；另20条新增定向边界题全程固定同一聊天/Embedding模型，关键证据进入上下文从0/16到16/16，固定规则通过4/20到16/20，参与开发的助手逐条语义复核为4/20到20/20。后者含日期格式等价判断，人工复核仍为空；这些是针对本次缺陷的内部验收，不与旧40题/80题分数混算，也不代表线上准确率。

默认记忆数据库为data/memory.db，可用MEMORY_DATABASE_URL选择MySQL。消息归档、分批摘要、统一读写分析、对象/冲突处理、独立Chroma语义检索和持久图恢复均由这一套服务组织，不再保留旧版Redis消息/摘要流程。

2026-11-28将事实缓存精简为单用户旁路缓存，移除双模式、目录登记、滑动续期与运行时扫描恢复；保留Outbox、更正/遗忘和最小条件回填。当前默认关闭，流程、配置与迁移见[当前事实旁路缓存说明](docs/事实旁路缓存说明.md)。此前[三模式MySQL测试](docs/memory-cache-mysql-20261128.md)作为历史实验保留，不代表当前实现。

上下文由摘要、近期完整问答和相关记忆按预算组成；摘要按完整问答前缀逐段提交，后段失败保留进度并尝试相关原文补取。暂未选中的原文不会全部进入本轮输入。进入Agent前的预算是UTF-8字节加固定开销的估算；每次图内模型请求还会对系统提示、消息、工具Schema/调用/结果做完整文本估算并预留输出与余量。两者都不是千问精确Token数。接近图内预算时压缩旧轨迹的请求视图，保留初始上下文与近期完整工具批次，摘要随检查点保存；摘要失败但原请求仍安全时继续，本执行不反复重试失败摘要，仍超限才停止。入口参数、两层租约与原文入库可从[open_turn逐步讲解](docs/memory-entry-walkthrough.md)开始阅读。

接口均按JWT认证身份隔离：

- GET /conversations/{session_id}/messages：原文分页，冷档案按索引恢复。
- DELETE /conversations/{session_id}：删除本人会话及来源记忆；200清理完成，202表示SQL已删除、其他存储待重试，409表示当前会话仍在处理。
- GET /memories、DELETE /memories/{memory_id}：查看和软删除本人事实。
- GET /memories/cache-stats：查看本人当前后端进程的事实缓存命中、未命中、旁路和错误计数；重启后重置，多worker不聚合。
- GET /history/search：搜索本人历史问答，参数query、可选session_id、after、before；支持JWT、按用户限流和时间范围，返回双方原文与来源。
- GET /history/index-stats：本人已完成/可检索轮次、关键词索引覆盖及向量待办数。旧历史用 scripts/maintain_history_index.py 分页补建；尚未回填的旧向量不承诺语义覆盖。
- GET /conversations/{session_id}/requests/{request_id}/checkpoints：查看本人请求执行概况。
- POST /conversations/{session_id}/requests/{request_id}/resume：继续最后一条失败请求，不重复归档用户输入。

软删除事实不等于抹除原始档案；检查点恢复也不会自动撤销业务数据库写入或代码变化。维护脚本默认只预览，--apply才执行归档/保留策略，本地冷文件需独立备份。

程序回归使用python -m pytest tests/ -q；CI强制真实MySQL/Redis可用。记忆开发集30例、Agent/接口开发集60例均已迁移至当前模块；另有60例合成历史标注（12例校准、48例验收），支持真实模型的四种上下文对照。运行和统计范围见 [评测说明](evals/README.md)。模型替身用于可控错误路径，合成集通过不代表生产质量。

质量评测另覆盖候选抽取Precision/Recall/F1、历史检索Precision及拒答、摘要关键事实保留，并提供方案盲评网页和人工结果导入。具体结果与未覆盖范围见[记忆质量补充评测](docs/记忆质量补充评测.md)；人工评审结果需真人填写，不能以规则分数替代。

记忆更正现使用有限预算属性键，明确日期的未来事实到期后才激活，并同步推进缓存版本；摘要补保编号、日期和时刻原文。实现前后对照见[记忆修复实现说明](docs/记忆修复实现说明.md)，真实模型补测、Embedding用量与完整冷启动参考费用见[记忆优化实测报告](docs/记忆优化实测报告.md)。评测可通过`--chat-model`单独选择有额度的模型，不改项目默认模型；不同模型结果分别记录。

后续另编80题，冻结实现后使用同一qwen3-omni-flash完成四方案首轮对照和320条AI语义复核：当前记忆严格任务通过率82.50%，仅近期33.75%，摘要加近期46.25%，完整历史83.75%；当前正文内容正确率另为88.75%。当时新题暴露遗忘表达、旧值回查、陈述式检索路由和拒答字段问题，原始失败与首测分数保留；不是线上准确率或外部盲测。最新口径与失败详情见[记忆问答新题验收](docs/记忆问答新题验收报告.md)，可提交聚合与原文引用位于evals/baselines/memory-qa-holdout*v1-20261125.json。

## 目录结构

```
agent/
├── main.py              # FastAPI 入口（装配 + 挂载路由）
├── app.py               # Streamlit 前端（登录 + 调用后端 API）
├── api/                 # 接口层
│   ├── auth.py          #   登录接口 /login
│   ├── chat.py          #   对话接口 /chat、/health
│   ├── memory.py        #   原文分页 / 本人记忆查看与软删除
│   └── deps.py          #   依赖组装 + 鉴权 + 限流
├── services/            # 业务层
│   ├── chat_service.py  # 唯一聊天主链路：归档、压缩、召回、执行与恢复
│   └── chat_types.py    # ChatTurn、压缩状态与异常
├── agent/               # 智能体核心
│   ├── react_agent.py   #   ReAct 智能体封装
│   └── tools/           #   工具 + 中间件
├── mcp_servers/         # MCP 服务（自建天气服务的示例）
│   └── weather_server.py
├── rag/                 # RAG 服务（检索 + 向量库）
├── model/               # 模型工厂（LLM / Embedding）
├── memory/              # 分批摘要、上下文选择、长期记忆策略、Redis/内存租约
├── db/                  # 数据访问层
│   ├── repository.py    #   演示用户/记录 SQLite 读写
│   └── memory_*.py      #   SQLAlchemy 历史/记忆模型、仓库与数据库组装
├── scripts/             # 一次性脚本
│   └── init_db.py       #   建库 + 导入示例数据
├── config/              # YAML 配置
├── prompts/             # 提示词模板
├── utils/               # 工具函数（安全 / 限流 / Redis / 可观测性 / 配置 / 日志等）
└── data/                # 知识库、SQLite 库、外部数据
```

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
# Windows 激活虚拟环境
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置密钥

复制 `.env.example` 并重命名为 `.env`，填入：

```
DASHSCOPE_API_KEY=你的模型key
DASHSCOPE_BASE_URL=你的模型服务地址
SECRET_KEY=你的JWT签名密钥            # python -c "import secrets; print(secrets.token_hex(32))"
LANGFUSE_PUBLIC_KEY=pk-lf-...         # 可选：留空则关闭链路追踪
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
WEATHER_MCP_URL=你的天气MCP服务地址    # 可选：留空则天气工具不可用
REDIS_URL=redis://127.0.0.1:6379/0    # 控制实例：租约、限流、缓存键目录
FACT_CACHE_REDIS_URL=redis://127.0.0.1:6380/0  # 另一物理实例：事实缓存
REDIS_CONTROL_REQUIRED=0            # 单进程开发可为0，多进程部署用1
MEMORY_DATABASE_URL=                # 留空用 data/memory.db，可填 MySQL 专用库 URL
```

### 3. 初始化（首次运行，在项目根目录执行）

```bash
# 建 SQLite 库，导入示例数据（含预设登录账号）
python -m scripts.init_db

# 加载知识库到 Chroma 向量库
python -m rag.vector_store

# 增建独立历史/记忆表，不清空现有数据；服务首次使用时也会初始化
python scripts/init_memory_db.py --env-file .env
```

记忆库可使用 MySQL：先创建专用数据库和账号，设置
`MEMORY_DATABASE_URL=mysql+pymysql://agent:URL_ENCODED_PASSWORD@127.0.0.1:3306/agent_memory?charset=utf8mb4`。
可选 Docker 叠加文件为 `docker-compose.mysql.yml`，密码和容器内 URL 见 `.env.example`。
切换 URL 不会自动迁移旧 SQLite/Redis 数据，也不改变原演示业务库。

### 4. 启动独立的控制Redis与缓存Redis

```bash
docker compose up -d redis redis-cache
```

控制实例默认128MiB、noeviction；缓存实例默认256MiB、allkeys-lfu，预算可在.env覆盖。同一实例换DB编号无法隔离淘汰，程序会检查实例run_id及内存策略，不满足条件时仅旁路事实缓存。已有6379服务请先核对其配置/容器归属，再执行切换；不能直接清空旧实例。

不启动Redis时，REDIS_CONTROL_REQUIRED=0的单进程开发模式可用内存快速租约/限流，事实查询直接走SQL。生产或多worker应设1；启动时控制连接不可用或限流命令失败明确返回503。启动时未连接到控制实例的进程需在服务恢复后重启，以重新组装租约和限流组件。

事实缓存策略位于config/memory.yml的fact_cache，默认关闭；MEMORY_FACT_CACHE_ENABLED=true开启同一旁路路径。命中不查SQL事实版本，遗忘核验仍执行。测试使用专用6391/6392实例，详见当前旁路缓存说明。

### 5. 启动后端

```bash
uvicorn main:app --reload
```

### 6. 启动前端（另开一个终端）

```bash
streamlit run app.py
```

浏览器打开 Streamlit 页面（默认 http://localhost:8501），**用测试账号 `1001` / 密码 `123456` 登录**后即可对话。

## 架构

```
Streamlit 前端 (app.py)  ── 登录 → 持有 token
      │  HTTP / SSE（带 Authorization: Bearer <token>）
      ▼
FastAPI 后端 (main.py + api/)
      ├─ 鉴权（JWT 验签 → user_id）
      ├─ 限流（Redis ZSET 滑动窗口 + Lua，按用户）
      ▼
ChatService (services/)
      ├─ SQL 原文/摘要水位/长期记忆 → SQLite 或 MySQL
      ├─ 预算内上下文选择 ← 相关事实、历史片段与近期问答
      └─ Redis/内存快速租约 + SQL 权威租约
      ▼
ReactAgent (agent/)  ── 工具 (agent/tools/)
      │                    ├─ RAG 检索 (rag/) → Chroma
      │                    ├─ 业务数据 (db/) → SQLite
      │                    └─ 天气 (MCP 协议) → 外部 MCP 服务
      ├─ 中间件：工具监控（异步）/ 动态提示词切换 / 每次模型请求预算
      └─ Langfuse：链路追踪（耗时 / token / 成本，按用户筛选）
```

## 客服诉求 JSON 输出实验

运行 `python scripts/extract_request.py "我的 X10 扫地机器人无法充电"`，使用现有模型配置提取
`intent`、`product_model`、`summary`。未提供型号时返回 `null`，不猜测型号。

该实验独立于现有聊天链路：模型端使用 `response_format={"type":"json_object"}`（JSON Mode），
提示词提供 JSON Schema，应用端使用 Pydantic 严格校验类型、必填字段及枚举，并禁止额外字段。
校验失败最多纠错一次，仍失败则抛出明确异常；接口调用错误直接向上传播。
这不是原生 Structured Outputs，JSON Mode 不保证符合 Schema；当前配置模型的接口兼容性需实测。
结构校验也不能证明型号、意图等语义正确，更不能代替身份认证及工具授权。

离线回归：`python -m pytest tests/test_structured_output.py -q`。
测试使用模拟模型，覆盖合法输出、非法 JSON、错误类型、枚举、缺失及额外字段、重试上限和空输入，
不代表线上模型准确率或接口可用性。真实调用会使用 `.env` 中的模型 API 并产生调用费用。

## License

仅供学习参考。

## 后端并发与摘要故障基准

[基准报告与复现方法](docs/后端并发与摘要Benchmark.md)记录10/30/100并发的真实HTTP、Redis与SQLite测试，以及双层租约故障验证。并发组采用可控模型替身；真实千问Token小样本单列，不将两者混称为真实模型100并发或全系统成本收益。汇总见[结果基线](evals/baselines/chat-backend-benchmark-20261201.json)。

## 产品知识库RAG检索评测

[评测报告与复现](docs/产品知识库RAG检索评测.md)记录100题内部标注集、真实Embedding的BM25/向量/RRF对照，以及额外10题跨片段诊断；首轮与标签勘误分别保留，未修改生产检索参数。

## RAG候选与重排

当前每路候选10段，经RRF合并去重后最多20段交给qwen3-rerank，最终返回3段；排序失败仍回退原窗口RRF。[默认候选调整与实测取舍](docs/RAG默认候选调整_20261208.md)记录相对20档重排输入减少49.44%、旧80题回答少通过1题的取舍；这不是整轮费用减半。原20档实现、评分与勘误继续保留在[历史验收](docs/RAG候选与重排验收_20261201.md)。

当前FAQ按完整问答分块，普通资料递归切分；已替代旧的末尾问句邻居补齐补丁。历史[问答边界排查](docs/RAG问答边界修复与排查方法.md)保留用于解释bad case，不代表当前仍运行该补丁。

知识库工具直接返回原文与来源，不再内部调用聊天模型总结；公开工具名`rag_summarize`保留以兼容已有检查点。[直返原文的对照与边界](docs/RAG原始证据直返验收_20261210.md)记录31题阶段实验：7道已知难例4→6通过，24题20→20通过，生成阶段输入Token减少14.65%；非整体准确率或总费用承诺。

## 资料不足与按需联网搜索

内部RAG、外层客服和报告提示统一按项回答：有依据的部分照常输出，缺少或冲突部分明确说明，接口失败不冒充“无资料”。可选在`.env`配置`TAVILY_API_KEY`并重启后端，启用`web_search`补充公开资料；本人密码、订单、账单等仍走业务工具，不发送给搜索服务。每轮最多2次、每次最多3条摘要、8秒超时，不自动重试。

联网成功时，最终回答附“联网查询结果参考”、真实来源链接和查询时间；恢复请求时保留搜索计数与来源。搜索失败/无结果不会伪装成功。详情、改前改后、文件入口和实际验收范围见[回答证据与联网搜索](docs/回答证据与联网搜索_20261208.md)。提示词与出处标记不能保证语义正确，联网结果也需要核对对象和来源。

## 工具异常与聊天断线恢复

[改前、改后、文件入口与验收说明](docs/工具调用与断线恢复补强_20261205.md)：明确模型HTTP超时及SDK重试边界，区分查询无数据与查询失败；增加本人请求状态/结果查询。页面断线或收到409后保留同一个request_id，先查状态，再决定等待、取已保存回答或恢复检查点；不重复插入用户问题。
