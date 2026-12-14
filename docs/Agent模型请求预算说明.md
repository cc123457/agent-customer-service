# Agent完整请求预算与同轮轨迹压缩

## 原来、改后与原因

2026-12-10已加入每次模型请求前的完整文本预算检查，超限只能停止。跨轮聊天历史的BatchSummarizer早已存在，处理的是另一个范围。

2026-12-11在同一个预算中间件补自动压缩：达到配置预算80%时，尝试压缩本轮较早的完整工具轨迹，保留最初交给Agent的全部上下文和最近完整工具批次。之后再做硬预算检查。不另建Agent，不删SQL原文，不替换原始图消息。

这与“每次RAG检索后固定总结一次”不同。短请求不调用摘要；只有达到阈值且存在旧前缀时，才增加摘要请求。

## 按执行顺序定位

1. `agent/react_agent.py:ReactAgent.__init__()`在动态提示词之后注册唯一预算入口。
2. `agent/tools/context_budget.py:_aprepare()`调用`AgentContextCompressor.restore()`，根据检查点里的本轮摘要和覆盖消息ID重建当前模型视图。
3. `_inspect()`计算系统提示、消息、工具Schema、调用参数、结果及附加参数，预留输出和安全余量。
4. 达到阈值且本执行没有失败标记时，调用`agent/tools/context_compression.py:compress()`。首次工具调用之前的初始输入始终保留。
5. 在临时消息副本运行已锁定LangChain的公共`SummarizationMiddleware.abefore_model()`，复用完整工具批次切点。钩子产生的RemoveMessage不写回State，只提取摘要和近期消息用于本次请求。
6. 摘要自身先查完整输入预算，再在超时内调用模型。空白、截断、工具调用或过长输出均视为失败，不接受半成品。
7. `_prepare()`重算最终视图，硬预算通过才调用原回答模型。
8. 回答模型步骤成功后，通过官方ExtendedModelResponse＋Command把摘要文本、覆盖ID或失败标记保存到现有检查点，不改messages字段。后续复用摘要，已完成工具不重放。

如果摘要成功，但同一次回答模型请求失败，新摘要尚未随成功步骤提交，恢复时可能再总结该段；完整原文和已执行工具轨迹仍保留。

## 失败与边界

- 摘要失败但原请求仍在硬预算内：原视图继续；保存本执行失败标记，之后不每步重试。新一轮请求不继承这个标记。
- 摘要失败/效果不足且请求已超硬预算：ContextBudgetError，SSE明确提示，原文保留。
- 最新单条工具结果、系统提示/Schema或初始输入本身过大：旧轨迹摘要无法解决，仍停止；本轮没有新增分页、外存读取或任意裁剪。
- 回答模型明确报告finish_reason=length：不归档为完整回答，不执行残缺工具调用。

## 配置与日志

`config/agent.yml:model_context`：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| budget_units | 32768 | 本地估算总额度，不是千问精确Token窗口 |
| output_tokens | 4096 | 实际回答Token上限，同时预留同数预算单位 |
| safety_units | 1024 | 额外估算余量 |
| compression_enabled | true | 是否尝试同轮轨迹摘要 |
| compression_trigger_ratio | 0.8 | 总量达到预算80%时尝试 |
| compression_keep_messages | 4 | 至少保留近期4条轨迹消息，多工具批次自动扩展以保配对 |
| compression_input_units | 24000 | 摘要请求自身的完整输入估算上限 |
| compression_summary_units | 2048 | 摘要正文及必要原句的估算上限 |
| compression_timeout | 8 | 一次摘要总等待秒数 |

公式仍为`input_units + output_tokens + safety_units <= budget_units`。完整文本结构按UTF-8 JSON字节估算，不冒充精确Token。摘要最多输出768Token，返回后仍检查本地正文预算。非文本或未适配结构化输出策略不假装计量通过。

`[model_budget]`记录最终请求各部分大小及工具结果占用；`[context_compression]`记录压缩前后估算总量或失败类别。日志不写正文/用户身份/凭据。摘要有额外成本，不能只看最终回答输入减少就声称总费用下降。

## 真实小样本与保护边界

固定qwen3.5-omni-flash测试两条合成长轨迹，没有中途换模型。最初发现“不可重复创建工单”被扩大为“不再核查”，后续又出现具体否定句省略。已加强提示并补`preserve_constraints()`：常见否定/动作限制原句若遗漏，作为带来源的历史数据补回；全部放不下就失败，不静默截断。

它只覆盖列出的常见否定词，不是完整语义正确性验证。最终小样本保留了3000Pa/4000Pa场景区别及WX-2105与不可重复创建约束。工单题未压缩基线返回工具调用、没有最终正文，原始结果保留，不能将两题宣称为完整问答准确率A/B实验。摘要不能承诺永不丢事实。

## MySQL与复现

应用仍按原配置使用SQLite，不迁移正式数据。MySQL回归只连接`127.0.0.1:3308/agent_memory_test_cache`；测试URL是TEST_MEMORY_DATABASE_URL，与正式MEMORY_DATABASE_URL不同。REQUIRE_MYSQL=1时，缺连接必须失败，不再悄悄跳过。

本轮覆盖真实图、工具批次、失败/超时/截断、检查点重建及原消息保留，并在SQLite和MySQL执行同一批SQL断言。脚本模型仅验证控制流程，真实模型小样本单列。通过数、容器指纹见本轮验收报告。

复现：`python -m pytest tests/test_agent_context_budget.py tests/test_agent_context_compression.py -q`。MySQL测试需专用URL，会清理指定测试表，禁止连正式数据库。

参考：[LangChain短期记忆](https://docs.langchain.com/oss/python/langchain/short-term-memory)、[Deep Agents上下文管理](https://docs.langchain.com/oss/python/deepagents/context-engineering)。
