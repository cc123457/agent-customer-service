"""聊天业务唯一入口：租约、原文归档、摘要/召回、Agent执行及回答保存与恢复。"""
import asyncio
import logging
import time
import re
from uuid import uuid4
from urllib.parse import quote

from memory.batch_summary import BatchSummarizer
from memory.budget import estimate_tokens, message_tokens
from memory.context_builder import compose_context
from memory.long_term import extract_memories, recall_memories
from memory.history_retrieval import HistoryArchiveError, HistoryRetriever, history_query
from memory.history_retrieval import parse_history_scope
from memory.request_analyzer import MemoryRequestAnalyzer
from services.chat_types import ChatTurn, CompressionStatus, ContextBudgetError, SessionBusyError

logger = logging.getLogger(__name__)


class ChatService:
    """组织当前聊天生命周期；HTTP、SQL、租约、摘要和检索分别留在对应模块。

    阅读顺序：api/chat.py调用open_turn准备上下文，再调用reply_turn执行并保存回答。
    同一进程复用此对象；用户身份、会话及消息由每次调用的参数传入，不存成共享的当前用户。
    """

    def __init__(self, agent, leases, repository, summarizer=None, history_window=20,
                 keep_after_compress=None, context_budget=8192, summary_budget=1024,
                 summary_input_budget=16000, summary_timeout=20, retry_cooldown=30,
                 turn_timeout=90, lease_seconds=120, clock=time.monotonic,
                 max_summary_batches=8, compression_timeout=40, long_term_budget=1200,
                 archive_budget=1600, request_analyzer=None, semantic_index=None, history_retriever=None):
        """由api/deps.py的get_chat_service创建服务，组装组件并检查配置。

        这里设置服务的工作方式；本轮user_id、session_id、原话另由open_turn接收。
        以下数字是函数签名默认值；正式装配时，memory.yml的service配置可覆盖同名参数。

        组件参数（传入对象，不是用户数据）：
            agent：回答Agent，接收有限上下文，执行模型/工具流程并输出事件。
            leases：快速会话处理权组件；Redis/内存先拦截并发，SQL租约另行复核。
            repository：MemoryRepository数据库对象，负责原文、摘要、事实及请求状态读写。
            summarizer：摘要模型；None时首次需要摘要再取得默认chat_model。
            request_analyzer：统一记忆读写分析器；None时创建无模型的默认规则分析器。
                api/deps.py通常显式注入带模型/超时配置的分析器，不在这里发起分析调用。
            semantic_index：个人长期记忆向量索引；None时不走该向量通道，SQL读取仍可用。
            history_retriever：历史问答检索器；None时创建基础HistoryRetriever(repository)，
                不会因此关闭历史查询，也不会自动给基础检索器补上历史向量索引。

        消息窗口（单位是消息条数，一问一答通常有2条）：
            history_window=20：近期候选窗口，也是未摘要消息数触发压缩的水位。
            keep_after_compress=None：默认取history_window的一半，即10条作为近期保留边界。
                实际选择还会按整轮问答修正；已摘要原文仍保存在SQL，不是只存剩余10条。

        文本预算（UTF-8字节数估算，加消息包装开销，不是供应商精确Token）：
            context_budget=8192：本轮回答准备上下文的总预算；不含图内新增系统提示/工具结果。
            summary_budget=1024：每批生成的阶段摘要正文上限；并非固定预留1024个输入Token。
            summary_input_budget=16000：每批摘要的指令+阶段摘要+本批原文的整体输入上限。
            long_term_budget=1200：本轮注入的事实/笔记参考块额度，不是长期记忆存储容量。
            archive_budget=1600：本轮注入的历史问答参考块额度，不是冷档案文件大小。
                长期记忆和历史额度包含在context_budget之内；设0限制注入，不等于关闭查询。

        批次与时间边界（时间单位均为秒）：
            max_summary_batches=8：一次所选原文最多处理8批，不是失败重试8次。
                完整问答前缀逐段提交；后段失败返回PARTIAL，已提交水位保留。
            summary_timeout=20：每一批摘要模型调用的等待上限。
            compression_timeout=40：本次所有摘要批次合计的等待上限。
            retry_cooldown=30：摘要失败后本会话完整冷却30秒；聊天可继续，摘要暂时跳过。
                冷却后由后续满足水位的请求再尝试，不是后台定时自动重试。
            turn_timeout=90：从open_turn设置截止点起，准备上下文与回答共用的时间额度。
            lease_seconds=120：本轮处理权有效期，必须比turn_timeout多出5秒以上。
                正常收尾会主动释放；这不是聊天原文或长期记忆的保留期限。
            clock=time.monotonic：注入单调时钟函数，供摘要冷却计时；测试可替换时钟。
                请求截止点另用asyncio循环时钟，消息创建日期另用repository.clock。

        本方法初始化实例，没有业务返回值；非法配置抛ValueError，后续请求才执行摘要/回答。
        """
        # 至少容纳一轮通常的user/assistant消息；窗口数量不是数据库最多保存的消息数。
        if history_window < 2:
            raise ValueError("近期窗口必须至少保留两条消息")
        # 摘要正文须小于总上下文预算，为当前问题和近期问答留空间。
        if not 0 < summary_budget < context_budget:
            raise ValueError("摘要预算必须大于 0 且小于会话上下文预算")
        # 摘要输入包含指令和原文，额度需大于摘要正文；单批超时须为正，冷却允许为0。
        if summary_input_budget <= summary_budget or summary_timeout <= 0 or retry_cooldown < 0:
            raise ValueError("摘要输入预算、超时或重试间隔无效")
        # 请求到期后还需标记失败、SQL收尾和释放锁，因此租约须多出5秒以上。
        if turn_timeout <= 0 or lease_seconds <= turn_timeout + 5:
            raise ValueError("会话租约必须大于请求时间上限并留出存储操作余量")
        self.agent = agent
        self.leases = leases
        self._summarizer = summarizer
        # 默认20//2=10；自定义值再限制到1..history_window-1，整轮边界稍后选择原文时保护。
        keep = history_window // 2 if keep_after_compress is None else keep_after_compress
        self.keep_after_compress = max(1, min(keep, history_window - 1))
        self.context_budget = context_budget
        self.summary_budget = summary_budget
        self.summary_input_budget = summary_input_budget
        self.summary_timeout = summary_timeout
        self.retry_cooldown = retry_cooldown
        self.turn_timeout = turn_timeout
        self.lease_seconds = lease_seconds
        # 保存clock函数而非调用它；摘要失败/检查冷却时再取值，SQL日期另用repository.clock。
        self._clock = clock
        # 按scope（用户+会话）记录可再次摘要的时间点，一个会话失败不会冷却所有用户。
        self._retry_after = {}
        # 至少1批、总等待须为正；两种参考块额度可设0，只限制注入，不自动关闭检索。
        if max_summary_batches < 1 or compression_timeout <= 0 or long_term_budget < 0 or archive_budget < 0:
            raise ValueError("分批摘要与长期记忆预算配置无效")
        self.history_window = history_window
        self.repository = repository
        self.max_summary_batches = max_summary_batches
        self.compression_timeout = compression_timeout
        self.long_term_budget = long_term_budget
        self.archive_budget = archive_budget
        # None的行为不同：分析器补默认规则对象，个人索引保持关闭，历史检索器补基础对象。
        self.request_analyzer = request_analyzer or MemoryRequestAnalyzer()
        self.semantic_index = semantic_index
        self.history_retriever = history_retriever if history_retriever is not None else HistoryRetriever(repository)

    @staticmethod
    def session_scope(user_id: str, session_id: str) -> str:
        """组合后端认证的用户 ID 与客户端会话 ID，返回转义后的存储 scope。

        open_turn 调用本方法，使相同 session_id 在不同用户下对应不同数据。
        这里只组合标识，不验证 JWT；身份认证由 api/deps.py 提前完成。
        """
        if not user_id or not user_id.strip() or not session_id or not session_id.strip():
            raise ValueError("用户身份和会话 ID 不能为空")
        return f"{quote(user_id, safe='')}:{quote(session_id, safe='')}"

    async def _snapshot(self, scope, owner, keep):
        """读取SQL快照并恢复仍有效的冷原文；摘要因删除/遗忘失效后也能从真实原文重建。"""
        snapshot = await asyncio.to_thread(self.repository.snapshot, scope, owner, keep)
        archive = getattr(self.history_retriever, "archive", None)
        if archive is not None:
            originals = {row["id"]: row for row in snapshot["pending"] + snapshot["recent"]}
            restored = await asyncio.to_thread(archive.hydrate, list(originals.values()))
            by_id = {row["id"]: row for row in restored if not row.get("expired")}
            for name in ("pending", "recent"):
                snapshot[name] = [by_id[row["id"]] for row in snapshot[name] if row["id"] in by_id]
        return snapshot

    async def open_turn(self, session_id, user_input, user_id, request_id=None):
        """接口调用：获取双层租约、事务归档用户消息与明确事实，再组装有限模型上下文。

        客户端可传request_id去重；超时/准备失败标记failed、释放租约，原文保留。
        Redis或内存租约是快速互斥，数据库租约仍保护Redis过期/丢失后的权威写入。

        输入：前端会话ID、本轮原话、JWT认证用户、可选请求ID。
        输出：ChatTurn，包含本轮上下文、SQL记录ID及处理权；这里尚未执行回答Agent。
        同步SQL/Redis通过to_thread执行，避免等待数据库时阻塞其他异步请求。
        """
        # 1. 先检查当前输入；message_tokens是字节预算估算，不是模型账单Token。
        if not user_input.strip():
            raise ValueError("用户输入不能为空")
        if message_tokens([{"role": "user", "content": user_input}]) > self.context_budget:
            raise ContextBudgetError("本轮消息超过上下文预算，请缩短输入")
        # 2. scope区分用户/会话；owner标识本次执行；request_id识别重复提交，三者不可互换。
        scope = self.session_scope(user_id, session_id)
        owner = uuid4().hex
        request_id = request_id or uuid4().hex
        deadline = asyncio.get_running_loop().time() + self.turn_timeout
        # 快速锁先拦截同会话请求；下面仍需SQL租约，不能把Redis锁当成最终写入授权。
        claimed = await asyncio.to_thread(self.leases.claim, scope, owner, self.lease_seconds)
        if not claimed:
            raise SessionBusyError("该会话正在处理上一条消息")
        turn_id = None
        try:
            async with asyncio.timeout_at(deadline):
                # 3. SQL短事务申请权威租约。这里退出后不持有事务等待模型分析或摘要。
                claimed = await asyncio.to_thread(
                    self.repository.claim, scope, user_id, session_id, owner, self.lease_seconds,
                )
                if not claimed:
                    raise SessionBusyError("数据库中该会话仍有未结束请求")
                # 4. 分析前只取4条近期消息和摘要；先过滤遗忘内容，再交给规则/模型分析器。
                before = await self._snapshot(scope, owner, 4)
                before_policy = await asyncio.to_thread(self.repository.access_policy, user_id)
                # 分析器也只能看安全的小窗口；不把已经撤回的原文交给路由模型。
                previous = before_policy.messages(before["recent"])
                known = await asyncio.to_thread(self.repository.deletion_targets, user_id) if re.search(r"忘记|删除|别再记|不再保存", user_input) else []
                before_summary = before["summary"] if before["forget_version"] == before_policy.version else ""
                analysis = await self.request_analyzer.analyze(user_input, previous, before_summary, known)
                # 5. 原文、请求状态、记忆操作在同一SQL事务写入。
                # before_policy.version用于检查分析期间是否又发生遗忘，不能提交过期分析结果。
                turn_id, source_id = await asyncio.to_thread(
                    self.repository.start_request, scope, user_id, owner, request_id, user_input, analysis.operations,
                    before_policy.version,
                )
                # 6. 读取写入后的快照，尝试分批摘要；摘要只推进水位，不删除SQL原文。
                snapshot = await self._snapshot(scope, owner, self.history_window)
                policy = await asyncio.to_thread(self.repository.access_policy, user_id)
                if snapshot["forget_version"] != policy.version:
                    snapshot["summary"] = ""
                snapshot["pending"] = policy.messages(snapshot["pending"])
                snapshot["recent"] = policy.messages(snapshot["recent"])
                # 摘要降级也继续组装有界输入；下方会对尚未覆盖的本会话原文尝试相关片段兜底。
                status = await self._compress_snapshot(scope, owner, snapshot)
                # 摘要提交可能改变summary/summary_upto，因此必须重新读取，不能继续用旧快照。
                snapshot = await self._snapshot(scope, owner, self.history_window)
                policy = await asyncio.to_thread(self.repository.access_policy, user_id)
                if snapshot["forget_version"] != policy.version:
                    snapshot["summary"] = ""
                recent = policy.messages([row for row in snapshot["recent"] if row["id"] > snapshot["summary_upto"]])
                # 当前删除请求不能被其自己新立的屏障移除；模糊删除不携带任何旧上下文。
                current = [row for row in snapshot["recent"] if row["id"] == source_id]
                recent = [row for row in recent if row["id"] != source_id] + current
                if analysis.clarification:
                    recent = current
                # 7. 按读计划召回：普通字段事实、自由笔记及历史问答走各自入口。
                # 要求澄清时不额外携带旧上下文，避免模型在多个设备/删除对象中擅自选一个。
                if self.semantic_index and analysis.read.search_notes and not analysis.clarification:
                    try:
                        await asyncio.to_thread(self.semantic_index.sync_user, user_id)
                    except Exception:
                        logger.warning("个人记忆向量索引同步失败，保留SQL事实并使用词法检索", exc_info=True)
                facts = (await asyncio.to_thread(self._recall, user_id, user_input, recent, analysis.read,
                                                require_fresh=bool(analysis.operations), policy=policy)
                         if not analysis.clarification else [])
                facts = policy.facts(facts)
                archive = []
                plan = None
                if analysis.read.search_history and not analysis.clarification:
                    try:
                        scope_plan = parse_history_scope(user_input, session_id, self.repository.clock())
                        from dataclasses import replace
                        # 只替换检索词，保留从原输入解析的日期/会话范围；归档原话也不被改写。
                        plan = replace(scope_plan, text=analysis.read.query or user_input)
                    except ValueError as error:
                        analysis.clarification = str(error)
                if plan is not None:
                    archive = await asyncio.to_thread(
                        self.history_retriever.search, user_id, plan.text,
                        session_id=plan.session_id, after=plan.after, before=plan.before,
                        exclude_turn_ids=list({row["turn_id"] for row in recent}),
                    )
                # 摘要降级后主动从本会话未覆盖原文补取证据，不依赖路由器再次识别历史意图。
                # 这是有界相关检索，不会把所有积压原文塞进上下文；遗忘请求和澄清请求不走此兜底。
                if status in (CompressionStatus.FAILED, CompressionStatus.PARTIAL,
                              CompressionStatus.COOLDOWN, CompressionStatus.CONFLICT) and not (
                                  analysis.clarification or analysis.forget_requested):
                    recovered = await asyncio.to_thread(
                        self.history_retriever.search, user_id, user_input, session_id=session_id,
                        after_message_id=snapshot["summary_upto"],
                        exclude_turn_ids=list({row["turn_id"] for row in recent}),
                    )
                    seen = {turn["turn_id"] for turn in archive}
                    archive.extend(turn for turn in recovered if turn["turn_id"] not in seen)
                    archive = archive[:self.history_retriever.result_limit]
                from memory.conflict_resolution import clarification_message, sanitize_reference
                old_values = await asyncio.to_thread(self.repository.superseded_values, user_id)
                safe_summary = sanitize_reference(snapshot["summary"], old_values) if not analysis.clarification else ""
                # 明确回忆旧事时保留当时原话与时间；普通问题仍遮蔽已更正/遗忘的旧值。
                if plan is None or not plan.preserve_original:
                    archive = [dict(turn, messages=[dict(row, content=sanitize_reference(row["content"], old_values))
                                                   for row in turn["messages"]]) for turn in archive]
                archive = policy.turns(archive)
                # 按冲突属性/对象生成澄清；保留分析器已有的其他澄清，不将地面、偏好都称作型号问题。
                memory_clarification = clarification_message(facts)
                if memory_clarification:
                    analysis.clarification = memory_clarification
                # 8. 将参考资料与近期问答装入总预算；没有选中的原文仍留在数据库中。
                context = compose_context(
                    recent, safe_summary, facts, archive, self.context_budget,
                    self.long_term_budget, self.archive_budget, as_of=self.repository.clock(),
                )
                # 组装期间其他会话可能又提出遗忘，返回前再核验本请求的遗忘版本。
                await asyncio.to_thread(self.repository.assert_request_current, user_id, turn_id)
                direct = analysis.clarification
                if analysis.forget_requested and not direct and not analysis.read.search_history:
                    direct = "已停止使用指定的个人记忆；原始会话档案仍按保留策略保存。"
            # ChatTurn只属于这一轮；共享ChatService不保存本轮messages作为下一用户的上下文。
            return ChatTurn(
                scope, owner, context, deadline, status, user_id, session_id,
                request_id, turn_id, source_id, direct_answer=direct,
                memory_analysis={"model_called": analysis.model_called, "degraded": analysis.degraded,
                                 "search_history": analysis.read.search_history, "search_notes": analysis.read.search_notes},
            )
        except BaseException:
            # 包括取消/超时：已成功归档的原文不删除；没有完成start_request时turn_id仍为None。
            if turn_id:
                await asyncio.to_thread(self.repository.fail_request, turn_id)
            try:
                await asyncio.to_thread(self.repository.release, scope, owner)
            finally:
                await asyncio.to_thread(self.leases.release, scope, owner)
            raise

    async def _compress_snapshot(self, scope, owner, snapshot):
        """逐段提交完整问答前缀；后段失败保留已提交进度，任意情况下都不删除原文。"""
        # pending是当前会话摘要水位之后、数量受限的原文，不是跨会话检索结果archive，也不是全部历史。
        pending = snapshot["pending"]
        summary_size = (estimate_tokens("[对话历史摘要，回答时请结合] " + snapshot["summary"]) + 12
                        if snapshot["summary"] else 0)
        over_budget = message_tokens(pending) + summary_size > self.context_budget
        # 在本轮用户原话入库后检查；正常一问一答从21条触发首次摘要，不是等第22条助手回答保存后。
        # 消息数和预算都未触发时明确返回SKIPPED；调用方无需把None猜成某种状态。
        if len(pending) < self.history_window and not over_budget:
            return CompressionStatus.SKIPPED
        now = self._clock()
        self._retry_after = {key: end for key, end in self._retry_after.items() if end > now}
        if self._retry_after.get(scope, 0) > now:
            return CompressionStatus.COOLDOWN
        recent = snapshot["recent"]
        keep = min(len(recent), self.keep_after_compress)
        cutoff = recent[-keep]["id"]
        # 即使keep边界落在一轮中间，也保留这一轮的双方，避免只摘要提问、留下孤立回答。
        retained_turns = {row["turn_id"] for row in recent[-keep:]}
        originals = [row for row in pending if row["id"] < cutoff and row["turn_id"] not in retained_turns]
        if not originals and over_budget:
            originals = [row for row in pending if row["id"] < recent[-1]["id"]]
        # 分页边界或近期窗口都可能落在一轮中间；摘要水位只推进到完整问答的末尾。
        if originals and originals[-1]["role"] == "user":
            last_turn = originals[-1]["turn_id"]
            originals = [row for row in originals if row["turn_id"] != last_turn]
        if not originals:
            return CompressionStatus.SKIPPED
        progress = 0
        async def compress_prefixes():
            """在总超时范围内生成并提交；每次SQL提交同时推进摘要、水位和本地预期版本。"""
            nonlocal progress
            revision = snapshot["revision"]
            summarizer = BatchSummarizer(
                self._get_summarizer(), self.summary_input_budget, self.summary_budget,
                self.summary_timeout, self.max_summary_batches,
            )
            async for summary, upto_id, _ in summarizer.prefixes(snapshot["summary"], originals):
                committed = await asyncio.to_thread(
                    self.repository.commit_summary, scope, owner, revision, upto_id, summary,
                )
                if not committed:
                    return CompressionStatus.CONFLICT
                progress += 1
                revision += 1
            return CompressionStatus.SUCCESS
        try:
            # 总超时覆盖模型及提交；半个问答从不提交，完整前缀已提交的进度不回退。
            return await asyncio.wait_for(compress_prefixes(), self.compression_timeout)
        except Exception:
            # 普通异常转为FAILED/PARTIAL，外层继续对话；半轮半成品不落库，完整前缀进度保留。
            # 整轮截止时间引起的取消不属于此处普通Exception，会由外层请求超时逻辑处理。
            logger.warning("分批摘要未完成，原文保留，已提交前缀段数=%s：%s", progress, scope, exc_info=True)
            # 从失败发生后开始完整冷却，而不是从摘要请求开始时计时。
            self._retry_after[scope] = self._clock() + self.retry_cooldown
            return CompressionStatus.PARTIAL if progress else CompressionStatus.FAILED

    async def reply_turn(self, turn, user_id):
        """将有限上下文交给Agent，正常结束事务保存回答；失败/取消仅标记请求，不伪造回复。"""
        # parts只收集answer事件用于最终归档；action等工具事件仍可发前端，但不拼进回答正文。
        parts = []
        try:
            if user_id != turn.user_id:
                raise PermissionError("本轮身份与认证用户不一致")
            async with asyncio.timeout_at(turn.deadline):
                await asyncio.to_thread(self.repository.assert_request_current, user_id, turn.turn_id)
                # 检查点线程使用内部turn_id隔离一次执行；外部request_id须先经SQL映射与归属校验。
                kwargs = {"execution_id": turn.turn_id, "resume": turn.resume} if getattr(self.agent, "checkpointer", None) else {}
                async def items():
                    """明确澄清/遗忘确认由服务给出，避免模型自行挑设备或声称物理清空。"""
                    if turn.direct_answer:
                        yield {"type": "answer", "content": turn.direct_answer}
                    else:
                        async for item in self.agent.execute_stream(turn.messages, user_id=user_id, **kwargs):
                            yield item
                async for item in items():
                    # 每次向前端输出前检查并发遗忘；已经发出的流式片段无法撤回。
                    await asyncio.to_thread(self.repository.assert_request_current, user_id, turn.turn_id)
                    if item["type"] == "answer":
                        parts.append(item["content"])
                        if sum(len(part.encode("utf-8")) for part in parts) > self.repository.limits["max_answer_bytes"]:
                            raise ContextBudgetError("回答超过本轮归档长度上限，未保存为成功回答")
                    yield item
                answer = "".join(parts)
                if not answer.strip():
                    raise ValueError("模型未返回有效回答")
                # 只有取得非空完整回答后才事务保存并标记completed；异常请求由except标failed。
                await asyncio.to_thread(
                    self.repository.finish_request, turn.scope, turn.owner, turn.turn_id, answer,
                )
        except BaseException:
            await asyncio.to_thread(self.repository.fail_request, turn.turn_id)
            raise
        finally:
            await self.close_turn(turn)

    async def request_status(self, session_id, request_id, user_id):
        """查询本人请求供页面断线恢复；返回状态、已保存答案和是否可恢复，不调用模型。

        完成结果沿用历史检索器的冷档案读取器；档案不可读时报错，不伪装成空回答。
        仅失败且SQL允许恢复时检查持久快照；查询不取得租约，也不启动第二次执行。
        """
        scope = self.session_scope(user_id, session_id)
        snapshot = await asyncio.to_thread(self.repository.request_snapshot, scope, user_id, request_id)
        if snapshot is None:
            raise LookupError("未找到本人请求")
        result = {"request_id": request_id, "status": snapshot["status"],
                  "answer": None, "resumable": False}
        if snapshot["status"] == "completed":
            rows = snapshot["messages"]
            archive = self.history_retriever.archive
            if archive is not None:
                try:
                    rows = await asyncio.to_thread(archive.hydrate, rows)
                except (OSError, ValueError, KeyError) as error:
                    raise HistoryArchiveError("已保存回答的冷档案暂不可读取") from error
            answer = next((row["content"] for row in rows if row["role"] == "assistant"), "")
            if not answer.strip():
                raise HistoryArchiveError("已完成请求的回答暂不可读取")
            result["answer"] = answer
        elif snapshot["can_resume"] and getattr(self.agent, "checkpointer", None):
            config = {"configurable": {"thread_id": snapshot["id"]}}
            result["resumable"] = await self.agent.checkpointer.aget_tuple(config) is not None
        return result

    async def resume_turn(self, session_id, request_id, user_id):
        """申请新租约后继续失败请求；不追加用户原文，不重做图外记忆写入，重新注入认证身份。"""
        if not getattr(self.agent, "checkpointer", None):
            raise ValueError("当前Agent未配置持久检查点")
        scope = self.session_scope(user_id, session_id)
        row = await asyncio.to_thread(self.repository.request, scope, user_id, request_id)
        if row is None:
            raise LookupError("未找到本人请求")
        # 先查询本人请求，再用数据库内部ID查快照；不允许客户端任意提供thread_id。
        config = {"configurable": {"thread_id": row["id"]}}
        if await self.agent.checkpointer.aget_tuple(config) is None:
            raise LookupError("该请求尚无可恢复检查点")
        owner = uuid4().hex
        if not await asyncio.to_thread(self.leases.claim, scope, owner, self.lease_seconds):
            raise SessionBusyError("该会话正在处理上一条消息")
        try:
            if not await asyncio.to_thread(self.repository.claim, scope, user_id, session_id, owner, self.lease_seconds):
                raise SessionBusyError("数据库中该会话仍有未结束请求")
            turn_id, source_id = await asyncio.to_thread(self.repository.resume_request, scope, user_id, owner, request_id)
            deadline = asyncio.get_running_loop().time() + self.turn_timeout
            # 恢复时messages为空，Agent从检查点继续；不再次追加用户原文或重复提取长期事实。
            return ChatTurn(scope, owner, [], deadline, CompressionStatus.SKIPPED,
                                  user_id, session_id, request_id, turn_id, source_id, True)
        except BaseException:
            try:
                await asyncio.to_thread(self.repository.release, scope, owner)
            finally:
                await asyncio.to_thread(self.leases.release, scope, owner)
            raise

    async def list_checkpoints(self, session_id, request_id, user_id):
        """由认证接口调用，只能查看本人请求的检查点概况，不能指定其他人的内部执行ID。"""
        row = await asyncio.to_thread(self.repository.request, self.session_scope(user_id, session_id), user_id, request_id)
        if row is None:
            raise LookupError("未找到本人请求")
        return await self.agent.checkpoints(row["id"])

    def _recall(self, user_id, query, recent, read_plan=None, require_fresh=False, policy=None):
        """向量服务失败时退回本人SQL词法检索，不将网络异常伪装成事实不存在。"""
        try:
            return recall_memories(self.repository, user_id, query, recent,
                                   self.semantic_index if read_plan is None or read_plan.search_notes else None, read_plan,
                                   require_fresh=require_fresh, policy=policy)
        except Exception:
            logger.warning("个人记忆语义检索不可用，使用SQL词法召回", exc_info=True)
            return recall_memories(self.repository, user_id, query, recent, read_plan=read_plan, require_fresh=require_fresh, policy=policy)

    async def close_turn(self, turn):
        """同时释放权威数据库和短期存储的本轮租约；重复调用只影响匹配owner。"""
        try:
            await asyncio.to_thread(self.repository.release, turn.scope, turn.owner)
        finally:
            await asyncio.to_thread(self.leases.release, turn.scope, turn.owner)

    def _get_summarizer(self):
        """返回摘要模型：优先使用注入对象，否则首次加载全局 chat_model。

        由 _compress_snapshot 调用；此处只获取模型对象，不执行摘要推理。
        """
        if self._summarizer is None:
            from model.factory import chat_model
            self._summarizer = chat_model
        return self._summarizer
