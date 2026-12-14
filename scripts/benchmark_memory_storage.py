"""隔离SQLite/Redis读取压测；只连接本机6391/6392测试端口，不触碰业务6379或生产数据库。"""
import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def percentile(values, fraction):
    """对本次实际毫秒耗时取最近秩分位；样本为空时不伪造0延迟。"""
    import math
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


def main():
    """固定16用户、每用户10轮合成历史，对比无缓存/有缓存的并发读取；不调用任何模型。"""
    import redis
    from sqlalchemy import event
    from db.memory_repository import MemoryRepository
    from memory.archive import MemoryArchive
    from memory.fact_cache import RedisFactCache
    from memory.history_retrieval import HistoryRetriever
    from memory.long_term import extract_memories
    from services.chat_service import ChatService
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--operations", type=int, default=256)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or not 32 <= args.operations <= 4096:
        raise ValueError("压测并发或请求数超出隔离实验上限")
    args.output.mkdir(parents=True, exist_ok=False)
    control = redis.Redis(host="127.0.0.1", port=6391, db=15, socket_timeout=2, socket_connect_timeout=1)
    cache_client = redis.Redis(host="127.0.0.1", port=6392, db=15, socket_timeout=2, socket_connect_timeout=1)
    control.ping()
    cache_client.ping()
    if control.info("server")["run_id"] == cache_client.info("server")["run_id"]:
        raise ValueError("缓存与控制Redis必须物理隔离")
    prefix = "memory:pytest_load:" + uuid4().hex
    cache = RedisFactCache(cache_client, key_prefix=prefix)
    repo = MemoryRepository("sqlite:///" + (args.output / "isolated.db").as_posix())
    repo.initialize()
    users = [f"load_{index}" for index in range(16)]
    counts, lock = Counter(), Lock()

    def count_sql(connection, cursor, statement, parameters, context, executemany):
        """只数当前实验连接池执行的SELECT，不保存参数/正文；包含缓存命中所需版本查询。"""
        if statement.lstrip().upper().startswith("SELECT"):
            with lock:
                counts["select"] += 1

    try:
        for user in users:
            scope = ChatService.session_scope(user, "benchmark")
            for index in range(10):
                owner = uuid4().hex
                repo.claim(scope, user, "benchmark", owner, 120)
                question = "我用的是X10，我家是木地板" if index == 0 else f"第{index}次充电底座巡检"
                identity, _ = repo.start_request(scope, user, owner, uuid4().hex, question, extract_memories(question))
                repo.finish_request(scope, owner, identity, "清洁底座触点后恢复正常")
                repo.release(scope, owner)
        event.listen(repo.engine, "before_cursor_execute", count_sql)
        retriever = HistoryRetriever(repo)

        def request(index):
            """一半查长期字段，一半走实际BM25/SQL历史检索；合成问句只在本人范围执行。"""
            kind = "fact" if index % 2 == 0 else "history"
            user = users[(index // 2) % len(users)]
            start = time.perf_counter()
            try:
                rows = repo.search_memories(user, keys=["device_model", "floor_type"]) if kind == "fact" else retriever.search(user, "充电底座")
                return dict(kind=kind, milliseconds=(time.perf_counter() - start) * 1000, success=bool(rows))
            except Exception as error:
                return dict(kind=kind, milliseconds=(time.perf_counter() - start) * 1000, success=False, error=type(error).__name__)

        results = {}
        for arm in ("sql_only", "redis_cache"):
            repo.fact_cache = cache if arm == "redis_cache" else None
            counts.clear()
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                rows = list(executor.map(request, range(args.operations)))
            elapsed = time.perf_counter() - start
            results[arm] = dict(operations=len(rows), success=sum(row["success"] for row in rows), seconds=elapsed,
                                operations_per_second=len(rows) / elapsed, sql_selects=counts["select"],
                                latency={kind: dict(p50_ms=percentile([row["milliseconds"] for row in rows if row["kind"] == kind], .5),
                                                     p95_ms=percentile([row["milliseconds"] for row in rows if row["kind"] == kind], .95))
                                         for kind in ("fact", "history")})
        counters = [cache.stats(user) for user in users]
        hits, misses = sum(row["hits"] for row in counters), sum(row["misses"] for row in counters)
        report = dict(users=len(users), completed_turns=160, workers=args.workers, results=results,
                      cache=dict(hits=hits, misses=misses, hit_rate=hits / (hits + misses) if hits + misses else None),
                      scope="本机SQLite+隔离Redis、8线程合成读负载；不含模型/向量/网络客户端，非线上命中率或容量承诺")
        (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
    finally:
        for client in (control, cache_client):
            for key in client.scan_iter(match=prefix + ":*"):
                client.delete(key)
            client.close()
        repo.engine.dispose()


if __name__ == "__main__":
    main()
