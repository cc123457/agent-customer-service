"""双层租约真实SQL/Redis/HTTP故障验收；主动拒绝、请求去重和数据正确性单独报告。"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

from benchmark_chat_backend import ControlledAnswer, ControlledSummary, PARAMETERS, build_app, import_source, prepare_accounts, request_wave, start_server, write_json


def main(argv=None):
    """新建记忆和账号SQLite并使用6391测试Redis；控制锁故障时仍验证真实账号状态。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--concurrency", type=int, default=100)
    args = parser.parse_args(argv)
    if not 2 <= args.concurrency <= 100:
        parser.error("竞争请求范围2..100")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    ChatService, MemoryRepository, SessionLeaseStore = import_source(args.source_root)
    import redis
    from sqlalchemy import select, update, func
    from db.memory_schema import conversations, messages, turns
    from services.chat_types import SessionLeaseError
    from utils.security import create_token
    import api.deps as deps
    import httpx
    control = redis.Redis(host="127.0.0.1", port=6391, db=15, socket_timeout=2, socket_connect_timeout=1)
    control.ping()
    repository = MemoryRepository("sqlite:///" + (output / "memory.db").as_posix())
    repository.initialize()
    leases = SessionLeaseStore(redis_client=control)
    service = ChatService(ControlledAnswer(delay=0.5), leases, repository,
                          summarizer=ControlledSummary([]), **PARAMETERS)
    prefix = "leasebench_" + uuid4().hex[:10]
    prepare_accounts(output, [prefix + suffix for suffix in ("_same", "_lost", "_dedup", "_one", "_two")])
    app = build_app(service, control)
    # 此实验专门看会话互斥；临时测试限额放宽，生产默认10次/分钟不变。
    deps.rate_limiter.max_requests = args.concurrency + 20
    service.bench_inflight = {"current": 0, "peak": 0}
    server, thread, url = start_server(app)
    checks = {}
    raw = {}

    async def post(user, session, request_id):
        """真实JWT与HTTP路由，用固定请求编号验证去重和身份作用域。"""
        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            response = await client.post(url + "/chat", json={"message": "你好", "session_id": session,
                "request_id": request_id}, headers={"Authorization": "Bearer " + create_token(user)})
            return {"status": response.status_code, "body": response.text}

    try:
        contender = prefix + "_same"
        rows = asyncio.run(request_wave(url, [contender] * args.concurrency, 0, args.concurrency))
        raw["same_session_burst"] = rows
        accepted = sum(row["success"] for row in rows)
        rejected = sum(row["http_status"] == 409 for row in rows)
        checks["same_session_one_success_others_409"] = accepted == 1 and rejected == args.concurrency - 1
        with repository.engine.connect() as connection:
            recorded = connection.execute(select(func.count()).select_from(turns)).scalar_one()
        checks["same_session_only_one_archived_turn"] = recorded == 1

        user = prefix + "_lost"
        scope = service.session_scope(user, "lost")
        owner_a, owner_b = "old_" + uuid4().hex[:8], "new_" + uuid4().hex[:8]
        assert leases.claim(scope, owner_a, 40) and repository.claim(scope, user, "lost", owner_a, 40)
        old_turn, _ = repository.start_request(scope, user, owner_a, "old_request", "第一条原文", [])
        # 主动删除本实验自己的Redis快速锁；SQL租约仍有效，应阻止第二执行者。
        control.delete("session:" + scope + ":turn-lock")
        blocked = asyncio.run(post(user, "lost", "new_request"))
        raw["redis_lock_lost_http_status"] = blocked["status"]
        checks["redis_lock_lost_sql_still_rejects_competing_request"] = blocked["status"] == 409

        # 仅在独立测试库模拟SQL租约过期，避免通过缩短生产租约构造不安全部署配置。
        with repository.engine.begin() as connection:
            connection.execute(update(conversations).where(conversations.c.scope == repository.scope_key(scope))
                               .values(lease_until=time.time() - 1))
        assert leases.claim(scope, owner_b, 40) and repository.claim(scope, user, "lost", owner_b, 40)
        try:
            repository.finish_request(scope, owner_a, old_turn, "旧执行者迟到回答")
            denied = False
        except SessionLeaseError:
            denied = True
        checks["expired_owner_cannot_save_answer"] = denied
        checks["expired_owner_cannot_release_sql_lease"] = repository.release(scope, owner_a) is False
        checks["expired_owner_cannot_release_redis_lease"] = leases.release(scope, owner_a) is False and leases.owns(scope, owner_b)
        repository.release(scope, owner_b)
        leases.release(scope, owner_b)

        dedup_user = prefix + "_dedup"
        first = asyncio.run(post(dedup_user, "dedup", "fixed_request"))
        second = asyncio.run(post(dedup_user, "dedup", "fixed_request"))
        checks["completed_request_duplicate_rejected"] = first["status"] == 200 and second["status"] == 409
        raw["duplicate_http_statuses"] = [first["status"], second["status"]]
        with repository.engine.connect() as connection:
            scope_hash = repository.scope_key(service.session_scope(dedup_user, "dedup"))
            count = connection.execute(select(func.count()).select_from(messages).where(messages.c.scope == scope_hash)).scalar_one()
        checks["duplicate_does_not_append_second_user_message"] = count == 2

        isolated = [prefix + "_one", prefix + "_two"]
        responses = [asyncio.run(post(who, "shared_session_id", "same_request_id")) for who in isolated]
        checks["same_session_id_different_users_independent"] = all(
            row["status"] == 200 and "benchmark-answer:" + who in row["body"] and "benchmark-answer:" + other not in row["body"]
            for row, who, other in zip(responses, isolated, reversed(isolated)))
        with repository.engine.connect() as connection:
            active = connection.execute(select(func.count()).select_from(conversations).where(conversations.c.lease_until > time.time())).scalar_one()
        checks["no_active_sql_lease_after_all_checks"] = active == 0
        report = {"concurrency": args.concurrency, "same_session_success": accepted, "same_session_409": rejected,
                  "checks": checks, "all_passed": all(checks.values()),
                  "test_rate_limit": args.concurrency + 20, "production_rate_limit_changed": False,
                  "scope": "真实环回HTTP/JWT、Redis及SQLite；模拟快速锁丢失和SQL过期；409为主动保护，不当作容量成功请求"}
        write_json(output / "records.json", raw)
        write_json(output / "summary.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["all_passed"] else 1
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        for pattern in ("session:" + prefix + "*:turn-lock", "ratelimit:" + prefix + "*"):
            keys = list(control.scan_iter(match=pattern))
            if keys:
                control.delete(*keys)
        control.close()
        repository.engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
