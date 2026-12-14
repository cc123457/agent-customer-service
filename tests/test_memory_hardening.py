"""检索证据、摘要续跑、全量历史候选与跨存储删除的行为回归，模型替身只控制程序路径。"""
import asyncio
import gzip
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from sqlalchemy import delete, select, update

from db.memory_schema import conversations, messages
from db.history_search import documents, postings, pending_vectors, index_stats
from memory.archive import MemoryArchive
from memory.budget import estimate_tokens, message_tokens
from memory.context_builder import compose_context, format_history_turn
from memory.history_maintenance import backfill
from memory.history_retrieval import HistoryRetriever
from memory.lifecycle import MemoryLifecycle
from services.chat_service import ChatService
from services.chat_types import CompressionStatus, SessionBusyError
from tests.memory_helpers import complete, service
from tests.test_history_retrieval import ConceptEmbeddings, write_round


@pytest.fixture
def enforce_foreign_keys(repository):
    """SQLite也启用真实外键约束，验证删除顺序；MySQL/InnoDB默认已强制外键。"""
    if repository.engine.dialect.name == "sqlite":
        from sqlalchemy import event
        def enable(connection, record):
            """后续线程若新建连接也强制引用完整性，不只验证当前连接。"""
            connection.execute("PRAGMA foreign_keys=ON")
        event.listen(repository.engine, "connect", enable)
        with repository.engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")


class DistinctConceptEmbeddings(ConceptEmbeddings):
    """为流程测试中的重复填充块加入微小差异，避免完全重复向量把测试变成ANN退化实验。"""

    def embed_documents(self, texts):
        """保留概念方向和位置，微扰不携带答案；真实Embedding质量由独立在线评测衡量。"""
        offset = len(self.documents)
        vectors = super().embed_documents(texts)
        for index, vector in enumerate(vectors):
            vector[1] += (offset + index + 1) * 0.001
        return vectors


@pytest.mark.parametrize("position", ["middle", "end"])
def test_long_answer_keeps_hit_in_actual_context(repository, position):
    """答案位于长原文中部/末尾时，检索成功后实际模型输入仍包含该答案，且不突破预算。"""
    answer = "例行检查未发现异常。" * 180 + "维修授权码RX-8421，最终更换电源模块。"
    if position == "middle":
        answer += "后续运行观察正常。" * 180
    write_round(repository, "无法启动，记录一下处理结果。", answer)
    found = HistoryRetriever(repository).search("1001", "维修授权码RX-8421")
    recent = [dict(role="user", content="维修授权码RX-8421对应什么处理？")]
    context = compose_context(recent, "", [], found, 1500, archive_budget=1200)
    # 查询本身也有编号，因此只检查历史参考块，避免把提问中的词当作成功保留的证据。
    historical = "\n".join(row["content"] for row in context[:-1])
    assert "RX-8421" in historical and "更换电源模块" in historical
    assert "用户原话#" in historical and "助手原答#" in historical
    assert message_tokens(context) <= 1500
    assert found[0]["messages"][1]["content"] == answer


def test_semantic_only_hit_keeps_chunk_location(repository, tmp_path):
    """查询与原文无共享关键词，也能使用真实Chroma返回的位置选中远离开头的证据。"""
    from memory.history_index import HistorySemanticIndex
    answer = "常规检查正常。" * 200 + "半夜轰隆影响小孩，清洁改到白天执行。" + "设备观察正常。" * 200
    write_round(repository, "设备使用安排", answer)
    index = HistorySemanticIndex(repository, tmp_path / "semantic", DistinctConceptEmbeddings(), chunk_chars=80, chunk_overlap=10)
    try:
        found = HistoryRetriever(repository, semantic_index=index).search("1001", "睡眠被打扰")
        assert found and "semantic" in found[0]["matched_by"]
        assert "bm25" not in found[0]["matched_by"]
        text = format_history_turn(found[0], 1100)
        assert "白天执行" in text
        assert estimate_tokens(text) <= 1100
    finally:
        index.close()


def test_stale_excerpt_positions_are_not_reused(repository):
    """上层遮蔽/更正原文后旧位置失效，不能按旧下标拿另一段文字当作命中。"""
    write_round(repository, "维修", "观察正常。" * 120 + "授权码QR-1407")
    turn = HistoryRetriever(repository).search("1001", "QR-1407")[0]
    turn["messages"][1]["content"] = "当前原文已更正。" * 100
    text = format_history_turn(turn, 900)
    assert "QR-1407" not in text and "当前原文已更正" in text


def test_common_query_word_does_not_displace_rare_answer_anchor(repository):
    """大量重复泛词早于答案时，优先选取稀有查询词附近，不能仍把预算花在原文开头。"""
    answer = "设备运行观察正常。" * 300 + "维修授权码为RT-9708，最终更换供电模块。"
    write_round(repository, "设备故障", answer)
    found = HistoryRetriever(repository).search("1001", "设备维修授权码")
    text = format_history_turn(found[0], 1100)
    assert "RT-9708" in text and "更换供电模块" in text


def test_completed_prefix_survives_later_failure_and_resumes(repository):
    """第一整轮成功、第二整轮失败后水位停在第一轮末尾；下一次不重复处理已提交前缀。"""
    async def run():
        """制造后段失败后继续同会话，核对已提交水位及后续模型输入。"""
        for _ in range(3):
            write_round(repository, "甲" * 120, "乙" * 120, session="prefix")
        chat = service(repository, summary_input_budget=1600, summary_budget=100)
        chat._summarizer.ainvoke.side_effect = [SimpleNamespace(content="第一整轮摘要"), RuntimeError("后段失败")]
        turn = await complete(chat, "prefix", "继续")
        assert turn.compression == CompressionStatus.PARTIAL
        history = repository.history(turn.scope, "1001", limit=100)
        first_pair_end = sorted(row["id"] for row in history)[1]
        assert repository.claim(turn.scope, "1001", "prefix", "inspect", 120)
        snapshot = repository.snapshot(turn.scope, "inspect")
        assert snapshot["summary_upto"] == first_pair_end
        assert snapshot["summary"] == "第一整轮摘要" and len(history) == 8
        repository.release(turn.scope, "inspect")
        chat._summarizer.ainvoke.reset_mock()
        chat._summarizer.ainvoke.side_effect = None
        await complete(chat, "prefix", "恢复后继续")
        assert chat._summarizer.ainvoke.await_count
        prompts = "\n".join(call.args[0] for call in chat._summarizer.ainvoke.call_args_list)
        assert f"[消息{first_pair_end - 1} user]" not in prompts
    asyncio.run(run())


def test_old_keyword_hit_beyond_two_hundred_recent_turns(repository):
    """旧答案位于205轮之前，近期种子只取5轮仍能通过全量倒排候选返回。"""
    old = write_round(repository, "冷凝阀门复核", "检修编号VL-6092")
    for _ in range(205):
        write_round(repository, "日常运行观察", "设备正常")
    write_round(repository, "冷凝阀门复核", "外人秘密", user="1002")
    found = HistoryRetriever(repository, max_turns=5).search("1001", "冷凝阀门复核")
    assert found and found[0]["turn_id"] == old
    assert index_stats(repository, "1001")["keyword_coverage"] == 1


def test_legacy_index_backfill_has_stable_resume_cursor(repository, tmp_path):
    """旧库没有倒排记录时逐页补建，两次游标衔接不重复、不漏轮次，预览不写库。"""
    for _ in range(3):
        write_round(repository, "旧档案校准", "已完成")
    with repository.engine.begin() as connection:
        for table in (postings, documents, pending_vectors):
            connection.execute(delete(table))
    archive = MemoryArchive(repository, tmp_path / "archives")
    preview = backfill(repository, "1001", archive, page_size=2, max_pages=1)
    assert preview["keyword_indexed_turns"] == 0 and preview["next_before_id"]
    first = backfill(repository, "1001", archive, page_size=2, max_pages=1, apply=True)
    second = backfill(repository, "1001", archive, before_id=first["next_before_id"], page_size=2, max_pages=1, apply=True)
    assert first["scanned_turns"] == 2 and second["scanned_turns"] == 1
    assert second["exhausted"] and second["keyword_indexed_turns"] == 3


def test_delete_mixed_cold_archive_preserves_other_user(repository, tmp_path, enforce_foreign_keys):
    """一个gzip内混有两位用户，删除只重写本人来源；另一位用户仍可恢复完整原文。"""
    async def run():
        """导出两位用户的混合档案，删除一方并验证另一方原文仍可恢复。"""
        chat = service(repository)
        one = await complete(chat, "delete-me", "我用的是X10")
        two = await complete(chat, "keep-me", "我用的是B8", user="1002")
        with repository.engine.begin() as connection:
            connection.execute(update(conversations).values(summary_upto=1000000))
        archive = MemoryArchive(repository, tmp_path / "archives")
        exported = archive.archive(repository.clock() + 1, limit=100, apply=True)
        assert exported["eligible_messages"] == 4
        old_file = next(archive.directory.glob("*.jsonl.gz"))
        lifecycle = MemoryLifecycle(repository, archive)
        result = lifecycle.delete(one.scope, "1001")
        assert result["cleanup"] == "done"
        assert repository.history(one.scope, "1001") == [] and repository.list_memories("1001") == []
        preserved = archive.hydrate(repository.history(two.scope, "1002"))
        assert any("B8" in row["content"] for row in preserved)
        assert not old_file.exists()
        for path in archive.directory.glob("*.jsonl.gz"):
            assert "X10" not in gzip.decompress(path.read_bytes()).decode()
        assert lifecycle.delete(one.scope, "1002") is None
        assert lifecycle.delete(one.scope, "1001")["cleanup"] == "done"
        with pytest.raises(ValueError, match="会话已删除"):
            await chat.open_turn("delete-me", "旧会话不可复活", "1001")
    asyncio.run(run())


def test_delete_failure_keeps_retry_job_and_sql_is_already_invisible(repository, tmp_path):
    """向量库故障时SQL先不可见，任务重试后完成；活动会话不得被删除。"""
    identity = write_round(repository, "删除测试", "原始回答", session="delete")
    scope = ChatService.session_scope("1001", "delete")
    archive = MemoryArchive(repository, tmp_path / "archives")
    index = SimpleNamespace(remove_ids=Mock(side_effect=RuntimeError("索引暂不可用")))
    lifecycle = MemoryLifecycle(repository, archive, history_index=index)
    assert repository.claim(scope, "1001", "delete", "active", 120)
    with pytest.raises(SessionBusyError):
        lifecycle.delete(scope, "1001")
    repository.release(scope, "active")
    result = lifecycle.delete(scope, "1001")
    assert result["cleanup"] == "pending"
    assert repository.history(scope, "1001") == [] and HistoryRetriever(repository).search("1001", "删除测试") == []
    index.remove_ids.side_effect = None
    assert lifecycle.retry()[0]["cleanup"] == "done"
    index.remove_ids.assert_called_with("1001", [identity])


def test_inactive_uses_last_activity_and_preview_does_not_delete(repository, tmp_path):
    """创建很久但近期有消息的会话保留；真正不活跃者只有显式执行才删除。"""
    write_round(repository, "旧问题", "旧回答", session="old", at=100)
    write_round(repository, "旧问题", "旧回答", session="active", at=100)
    write_round(repository, "最近更新", "新回答", session="active", at=900)
    lifecycle = MemoryLifecycle(repository, MemoryArchive(repository, tmp_path / "archive"))
    assert lifecycle.inactive(500)["eligible_conversations"] == 1
    old_scope = ChatService.session_scope("1001", "old")
    assert repository.history(old_scope, "1001")
    lifecycle.inactive(500, apply=True)
    assert not repository.history(old_scope, "1001")
    assert repository.history(ChatService.session_scope("1001", "active"), "1001")


def test_cold_expiry_uses_source_time_not_export_time(repository, tmp_path):
    """100时产生的原文在1000时才归档，也不能把保留期起点重新计为1000。"""
    write_round(repository, "历史信息", "原文回答", at=100)
    with repository.engine.begin() as connection:
        connection.execute(update(conversations).values(summary_upto=1000000))
    repository.clock = lambda: 1000
    archive = MemoryArchive(repository, tmp_path / "archive")
    archive.archive(200, apply=True)
    assert archive.retire_archives(200)["expired_archive_files"] == 1


def test_summary_failure_recovers_old_evidence_even_if_router_did_not_request_history(repository):
    """历史意图漏判且摘要失败时，当前会话窗口外的未摘要证据仍可被有界兜底找回。"""
    from memory.request_analyzer import MemoryPlan
    async def run():
        """注入不读历史的计划和失败摘要器，运行实际上下文补取流程。"""
        write_round(repository, "维修授权码", "本次维修授权码为JK-8924", session="fallback")
        for _ in range(4):
            write_round(repository, "无关巡检", "未发现异常", session="fallback")
        chat = service(repository)
        chat.request_analyzer.analyze = AsyncMock(return_value=MemoryPlan())
        chat._summarizer.ainvoke.side_effect = TimeoutError("摘要失败")
        turn = await complete(chat, "fallback", "维修授权码")
        assert turn.compression == CompressionStatus.FAILED
        assert "JK-8924" in str(turn.messages) and message_tokens(turn.messages) <= chat.context_budget
    asyncio.run(run())


def test_delete_purges_real_redis_body_and_all_model_collections(repository, tmp_path, redis_client, fact_cache_redis, enforce_foreign_keys):
    """单键删除立即清理缓存和全部模型集合；旧回填标记被撤销，不再等待发布租约。"""
    from memory.fact_cache import RedisFactCache
    from memory.semantic_index import SemanticMemoryIndex
    from memory.history_index import HistorySemanticIndex
    from memory.index_cleanup import IndexCleanup
    prefix = "memory:pytest_delete:" + uuid4().hex
    cache = RedisFactCache(fact_cache_redis, key_prefix=prefix, ttl_jitter_seconds=0)
    repository.fact_cache = cache
    personal = SemanticMemoryIndex(repository, tmp_path / "personal", ConceptEmbeddings())
    history = HistorySemanticIndex(repository, tmp_path / "history", ConceptEmbeddings())
    history_cleanup = IndexCleanup(tmp_path / "history", "conversation_history_", repository._cache_partition)
    personal_cleanup = IndexCleanup(tmp_path / "personal", "personal_memory_")
    try:
        async def run():
            """通过聊天服务保存有来源的事实，供后续真实缓存和索引清理验证。"""
            chat = service(repository)
            return await complete(chat, "delete-cache", "我用的是X10")
        turn = asyncio.run(run())
        rows = repository.search_memories("1001", keys=["device_model"])
        identity = rows[0]["id"]
        personal.sync_user("1001")
        history._sync("1001", repository.history_turns("1001"))
        old = personal.client.get_or_create_collection("personal_memory_old_model", embedding_function=None)
        old.upsert(ids=[identity], embeddings=[[1.0, 0.0, 0.0, 0.0]], documents=["X10"], metadatas=[dict(user_id="1001")])
        assert list(fact_cache_redis.scan_iter(match=prefix + ":*"))
        lifecycle = MemoryLifecycle(repository, MemoryArchive(repository, tmp_path / "archive"), history_cleanup, personal_cleanup)
        result = lifecycle.delete(turn.scope, "1001")
        assert result["cleanup"] == "done"
        assert not personal.collection.get(ids=[identity])["ids"]
        assert not old.get(ids=[identity])["ids"]
        assert history.collection.count() == 0
        for key in fact_cache_redis.scan_iter(match=prefix + ":*"):
            assert b"X10" not in fact_cache_redis.get(key)
    finally:
        history_cleanup.close()
        personal_cleanup.close()
        personal.close()
        history.close()
        for client in (redis_client, fact_cache_redis):
            for key in client.scan_iter(match=prefix + ":*"):
                client.delete(key)


def test_delete_api_distinguishes_pending_and_checks_user(repository, tmp_path):
    """HTTP删除越权404，清理失败202，重试完成200；依赖注入只替换认证来源和存储装配。"""
    import httpx
    from fastapi import FastAPI
    from api.memory import router
    from api.deps import get_limited_user, get_memory_lifecycle
    identity = write_round(repository, "本人历史", "本人回答", session="api-delete")
    write_round(repository, "外人历史", "外人回答", session="other", user="1002")
    index = SimpleNamespace(remove_ids=Mock(side_effect=RuntimeError("暂不可用")))
    lifecycle = MemoryLifecycle(repository, MemoryArchive(repository, tmp_path / "archive"), history_index=index)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_limited_user] = lambda: "1001"
    app.dependency_overrides[get_memory_lifecycle] = lambda: lifecycle
    async def run():
        """发送ASGI请求，依次核验越权、清理待办及幂等重试的HTTP结果。"""
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.delete("/conversations/other")).status_code == 404
            response = await client.delete("/conversations/api-delete")
            assert response.status_code == 202 and response.json()["cleanup"] == "pending"
            index.remove_ids.side_effect = None
            response = await client.delete("/conversations/api-delete")
            assert response.status_code == 200 and response.json()["cleanup"] == "done"
    asyncio.run(run())


def test_expiry_retires_history_indexes_but_not_independent_facts(repository, tmp_path):
    """原文到期撤下历史关键词并排队清向量，长期设备事实仍按自己的有效规则保留。"""
    async def run():
        """固定业务时钟触发原文到期，检查历史索引与长期事实各自的生命周期。"""
        repository.clock = lambda: 100
        chat = service(repository)
        turn = await complete(chat, "expiry", "我用的是X10")
        with repository.engine.begin() as connection:
            connection.execute(update(conversations).values(summary_upto=1000000))
        repository.clock = lambda: 1000
        archive = MemoryArchive(repository, tmp_path / "archive")
        archive.archive(200, apply=True)
        archive.retire_archives(200, apply=True)
        stats = index_stats(repository, "1001")
        assert stats["completed_turns"] == 1 and stats["searchable_turns"] == 0
        assert stats["keyword_indexed_turns"] == 0 and stats["pending_vector_turns"] == 0
        assert repository.list_memories("1001")[0]["value"] == "X10"
        index = SimpleNamespace(remove_ids=Mock())
        assert MemoryLifecycle(repository, archive, history_index=index).retry()[0]["cleanup"] == "done"
        index.remove_ids.assert_called_once_with("1001", [turn.turn_id])
    asyncio.run(run())


def test_invalidated_summary_rebuilds_from_other_conversation_cold_originals(repository, tmp_path):
    """删除一个会话作废旧摘要后，保留会话的冷原文仍能进入新的摘要请求，不会把空热正文当原文。"""
    for text in ("校准口令TT-3904", "保留问答第二轮", "保留问答第三轮"):
        write_round(repository, text, "处理过程完整保留", session="keep")
    write_round(repository, "待删除内容", "待删除回答", session="remove")
    with repository.engine.begin() as connection:
        connection.execute(update(conversations).values(summary_upto=1000000))
    archive = MemoryArchive(repository, tmp_path / "archive")
    archive.archive(repository.clock() + 1, apply=True)
    lifecycle = MemoryLifecycle(repository, archive)
    lifecycle.delete(ChatService.session_scope("1001", "remove"), "1001")
    async def run():
        """继续保留会话，检查摘要提示中确实恢复了冷原文且未混入已删除内容。"""
        chat = service(repository, history_retriever=HistoryRetriever(repository, archive=archive))
        await complete(chat, "keep", "继续下一步")
        prompts = "\n".join(call.args[0] for call in chat._summarizer.ainvoke.call_args_list)
        assert "TT-3904" in prompts and "待删除内容" not in prompts
    asyncio.run(run())


def test_new_evaluation_dataset_is_reproducible_and_disjoint():
    """新20题可重建且不复用旧验收用户/问句；参考答案不出现在当前问题中。"""
    import json
    from pathlib import Path
    from evals.build_hardening_cases import build
    root = Path(__file__).resolve().parents[1] / "evals"
    data = json.loads((root / "hardening_cases.json").read_text(encoding="utf-8"))
    assert data == build() and len(data["cases"]) == 20
    for old_file in ("history_cases.json", "memory_qa_holdout.json"):
        old = json.loads((root / old_file).read_text(encoding="utf-8"))["cases"]
        for key in ("id", "user_id", "question"):
            assert not {case[key] for case in old} & {case[key] for case in data["cases"]}
    assert all(not case["expected"] or case["expected"] not in case["question"] for case in data["cases"])


def test_delete_old_source_cleans_stale_index_but_preserves_corrected_fact(repository, tmp_path, enforce_foreign_keys):
    """同一记忆ID已在别处更正时，删除旧会话仍清理旧向量正文，同时保留新来源的当前事实。"""
    from memory.semantic_index import SemanticMemoryIndex
    from memory.index_cleanup import IndexCleanup
    index = SemanticMemoryIndex(repository, tmp_path / "personal", ConceptEmbeddings())
    cleaner = IndexCleanup(tmp_path / "personal", "personal_memory_")
    try:
        async def run():
            """先更正事实再删除旧来源，验证当前SQL事实保留且旧向量被清理。"""
            chat = service(repository)
            old = await complete(chat, "old-source", "我用的是X10")
            index.sync_user("1001")
            identity = repository.list_memories("1001")[0]["id"]
            await complete(chat, "new-source", "实际型号是B8")
            lifecycle = MemoryLifecycle(repository, MemoryArchive(repository, tmp_path / "archive"), personal_index=cleaner)
            assert lifecycle.delete(old.scope, "1001")["cleanup"] == "done"
            assert repository.list_memories("1001")[0]["value"] == "B8"
            assert index.collection.get(ids=[identity])["ids"] == []
            index.sync_user("1001")
            assert "B8" in index.collection.get(ids=[identity], include=["documents"])["documents"][0]
        asyncio.run(run())
    finally:
        cleaner.close()
        index.close()
