"""真实HTTP/SSE、SQL与Redis的受控并发基准；模型替身与真实Token补测严格分开。"""
import argparse
import asyncio
from collections import Counter
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import re
import socket
import sqlite3
import statistics
import subprocess
import sys
from threading import Thread
import time
from types import SimpleNamespace
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
REQUEST = ContextVar("benchmark_request", default=("unscoped", 0))
SEED_USER = "日常检查：充电触点清洁，底座通电，电池温度正常；记录清扫后电量变化。"
SEED_ANSWER = "检查结果：目前没有新增故障，继续保持底座周围通畅，按记录观察回充情况。"
QUESTION = "设备现在能正常充电吗？"
SUMMARY = "历史巡检中充电触点保持清洁，底座通电，电池温度正常；继续观察回充和电量变化。"
PARAMETERS = dict(history_window=20, keep_after_compress=10, context_budget=8192, summary_budget=256,
                  summary_input_budget=1600, summary_timeout=1.0, retry_cooldown=0,
                  turn_timeout=30, lease_seconds=40, max_summary_batches=16, compression_timeout=8,
                  long_term_budget=0, archive_budget=800)


def write_json(path, value):
    """保存完整原始结果；父目录自动创建，聚合不覆盖其他运行目录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def percentile(values, fraction):
    """对实际耗时取最近秩分位；空样本返回None，不伪填零延迟。"""
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


def fingerprints(root):
    """冻结两份源码与配置，不包含数据库、密钥、运行产物或测试缓存。"""
    root = Path(root)
    folders = ("api", "services", "memory", "db", "utils", "model", "config", "agent", "prompts")
    return {str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in folders for path in sorted((root / folder).rglob("*"))
            if path.is_file() and path.suffix in {".py", ".yml", ".txt"}}


def import_source(root):
    """只在隔离子进程中导入指定版本；真实模型不在并发基准中调用。"""
    sys.path.insert(0, str(root))
    os.environ["REDIS_URL"] = "redis://127.0.0.1:6391/15"
    os.environ["REDIS_CONTROL_REQUIRED"] = "1"
    os.environ["FACT_CACHE_REDIS_URL"] = ""
    os.environ["DASHSCOPE_API_KEY"] = "benchmark-local-placeholder"
    os.environ["LANGFUSE_PUBLIC_KEY"] = ""
    logging.getLogger("agent").addHandler(logging.NullHandler())
    logging.getLogger().setLevel(logging.ERROR)
    from services.chat_service import ChatService
    from db.memory_repository import MemoryRepository
    from memory.session_lease import SessionLeaseStore
    return ChatService, MemoryRepository, SessionLeaseStore


def seed(repository, users, rounds):
    """在新建测试库批量准备等量已完成历史，排除种子写入耗时；不执行模型或修改业务库。"""
    from sqlalchemy import insert
    from db.memory_schema import memory_users, conversations, turns, messages
    now = time.time()
    with repository.engine.begin() as connection:
        for user in users:
            scope = repository.scope_key(user + ":load")
            connection.execute(insert(memory_users).values(user_id=user))
            connection.execute(insert(conversations).values(scope=scope, user_id=user, session_id="load",
                summary="", summary_upto=0, revision=0, owner="", lease_until=0))
            history_turns, history_messages = [], []
            for index in range(rounds):
                turn = hashlib.sha256(json.dumps([user, index]).encode()).hexdigest()[:32]
                created = now - (rounds - index) * 3
                history_turns.append(dict(id=turn, scope=scope, request_id="seed_" + str(index), status="completed", created_at=created))
                history_messages.extend([dict(turn_id=turn, scope=scope, role="user", content=SEED_USER, created_at=created),
                                         dict(turn_id=turn, scope=scope, role="assistant", content=SEED_ANSWER, created_at=created + 1)])
            connection.execute(insert(turns), history_turns)
            connection.execute(insert(messages), history_messages)


class ControlledSummary:
    """可控等待/超时的模型替身；只计估算单位，绝不把它称作API真实Token。"""

    def __init__(self, fault_users):
        """只向预先选择的用户首波第2次摘要注入超时，不依赖优化组身份选择故障。"""
        self.fault_users = set(fault_users)
        self.counts = Counter()
        self.inputs = Counter()
        self.timeouts = Counter()
        self.prompts = []

    async def ainvoke(self, prompt):
        """等待在asyncio中可取消；保存合成提示供核对，故障不是提供商真实错误率。"""
        user, wave = REQUEST.get()
        key = (user, wave)
        self.counts[key] += 1
        self.inputs[key] += len(prompt.encode("utf-8"))
        observation = {"user": user, "wave": wave, "prompt": prompt, "completed": False,
                       "message_labels": re.findall(r"\[消息(\d+) (?:user|assistant)\]", prompt)}
        self.prompts.append(observation)
        if user in self.fault_users and wave == 0 and self.counts[key] == 2:
            self.timeouts[key] += 1
            await asyncio.sleep(PARAMETERS["summary_timeout"] * 3)
        else:
            await asyncio.sleep(0.005)
        observation["completed"] = True
        return SimpleNamespace(content=SUMMARY)


class ControlledAnswer:
    """固定短回答和可控等待，用于后端容量测量；没有真实Agent工具或模型推理成本。"""

    def __init__(self, delay=0.02):
        """delay只模拟等待时间，不模拟模型语义质量。"""
        self.delay = delay

    async def execute_stream(self, messages, user_id):
        """通过相同answer事件走SSE及SQL归档，用户标识用于校验身份隔离。"""
        await asyncio.sleep(self.delay)
        yield {"type": "answer", "content": "benchmark-answer:" + user_id}


def prepare_accounts(output, users):
    """为基准用户新建独立真实账号库并绑定本进程；不改正式账号，不跳过新增状态鉴权SQL。"""
    from db import repository as account_module
    database = Path(output) / "accounts.db"
    if database.exists():
        raise FileExistsError("基准账号库已存在，拒绝覆盖")
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE users (user_id TEXT PRIMARY KEY, city TEXT NOT NULL, "
                           "password_hash TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active')")
        connection.executemany("INSERT INTO users (user_id, city, password_hash) VALUES (?, ?, ?)",
                               [(user, "基准测试", "login-not-enabled-in-benchmark") for user in users])
    account_module.DB_PATH = str(database)
    return database


def build_app(service, control):
    """复用生产/chat、JWT和Redis限流；调用前须prepare_accounts，使测试身份接受真实状态查询。"""
    from fastapi import FastAPI
    from api.chat import router
    import api.deps as deps
    from utils.rate_limiter import RateLimiter
    deps.redis_client = control
    deps.rate_limiter = RateLimiter(max_requests=10, window_seconds=60, redis_client=control)
    app = FastAPI()

    class InflightMiddleware:
        """观测完整HTTP/SSE生命周期的在途数，直到最后一块响应发完才减少。"""

        def __init__(self, app):
            """保存框架应用，不改变鉴权、限流或路由逻辑。"""
            self.app = app

        async def __call__(self, scope, receive, send):
            """只记录/chat真实请求，异常也减少计数，避免把响应头返回当作请求已结束。"""
            if scope.get("type") != "http" or scope.get("path") != "/chat":
                return await self.app(scope, receive, send)
            service.bench_inflight["current"] += 1
            service.bench_inflight["peak"] = max(service.bench_inflight["peak"], service.bench_inflight["current"])
            try:
                return await self.app(scope, receive, send)
            finally:
                service.bench_inflight["current"] -= 1

    service.bench_inflight = {"current": 0, "peak": 0}
    app.add_middleware(InflightMiddleware)
    app.include_router(router)
    app.dependency_overrides[deps.get_chat_service] = lambda: service
    return app


def start_server(app):
    """真实TCP环回HTTP服务器运行于专属线程；客户端使用另一个事件循环，结束由调用者关停。"""
    import uvicorn
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(2048)
    server = uvicorn.Server(uvicorn.Config(app, log_level="critical", access_log=False, lifespan="off"))

    def run():
        """服务器线程独立运行异步请求和默认工作线程池，不将会话绑定到固定线程。"""
        asyncio.run(server.serve(sockets=[sock]))

    thread = Thread(target=run, daemon=True)
    thread.start()
    for _ in range(1000):
        if server.started:
            return server, thread, "http://127.0.0.1:" + str(sock.getsockname()[1])
        if not thread.is_alive():
            break
        time.sleep(0.01)
    raise RuntimeError("测试HTTP服务未成功启动")


async def request_wave(url, users, wave, concurrency):
    """HTTP客户端发出一波请求；首个answer不是逐Token TTFT，SSE error必须计失败。"""
    import httpx
    from utils.security import create_token
    gate = asyncio.Event()

    async def send(client, user):
        """完整消费SSE并校验DONE及正文，HTTP200不能单独算成功。"""
        await gate.wait()
        started, first_answer, events, status = time.perf_counter(), None, [], None
        row = {"user": user, "wave": wave}
        try:
            async with client.stream("POST", url + "/chat", json={"message": QUESTION, "session_id": "load",
                                     "request_id": "request_" + str(wave)},
                                     headers={"Authorization": "Bearer " + create_token(user)}) as response:
                status = response.status_code
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        events.append({"type": "done"})
                    else:
                        event = json.loads(data)
                        if event["type"] == "answer" and first_answer is None:
                            first_answer = time.perf_counter() - started
                        events.append(event)
            answer = "".join(event.get("content", "") for event in events if event["type"] == "answer")
            row.update(http_status=status, success=status == 200 and answer == "benchmark-answer:" + user
                       and any(event["type"] == "done" for event in events) and not any(event["type"] == "error" for event in events),
                       stream_error=any(event["type"] == "error" for event in events),
                       first_answer_seconds=first_answer)
        except Exception as error:
            row.update(http_status=status, success=False, client_error=type(error).__name__)
        row["seconds"] = time.perf_counter() - started
        return row

    async with httpx.AsyncClient(trust_env=False, timeout=90,
            limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)) as client:
        tasks = [asyncio.create_task(send(client, user)) for user in users]
        gate.set()
        return await asyncio.gather(*tasks)


def worker(args):
    """在独立进程运行HTTP负载；新建记忆及账号SQLite与6391测试Redis，不跳过账号鉴权。"""
    import redis
    from sqlalchemy import select, func, and_
    ChatService, MemoryRepository, SessionLeaseStore = import_source(args.source_root)
    from memory.budget import message_tokens
    from db.memory_schema import turns, messages, conversations
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    prefix = "chatbench_" + uuid4().hex[:10]
    users = [prefix + "_" + str(index) for index in range(args.concurrency)]
    prepare_accounts(output, users)
    control = redis.Redis(host="127.0.0.1", port=6391, db=15, socket_timeout=2, socket_connect_timeout=1)
    control.ping()
    repository = MemoryRepository("sqlite:///" + (output / "memory.db").as_posix())
    repository.initialize()
    seed(repository, users, args.history_rounds)
    fault_users = users[::5] if args.scenario == "summary_timeout" else []
    summarizer = ControlledSummary(fault_users)
    observations = {}

    class MeasuredService(ChatService):
        """仅观察既有业务调用，不改摘要、租约、检索或错误处理逻辑。"""

        async def open_turn(self, session_id, user_input, user_id, request_id=None):
            """绑定本轮观测标签，真实服务完成准备后记录上下文和摘要状态。"""
            wave = int(request_id.rsplit("_", 1)[-1])
            token = REQUEST.set((user_id, wave))
            started = time.perf_counter()
            row = {"user": user_id, "wave": wave}
            observations[(user_id, wave)] = row
            try:
                turn = await super().open_turn(session_id, user_input, user_id, request_id)
                row.update(compression=turn.compression.value, messages=turn.messages,
                           reply_input_estimated_units=message_tokens(turn.messages), turn_id=turn.turn_id)
                return turn
            except Exception as error:
                row["prepare_error"] = type(error).__name__
                raise
            finally:
                row.update(prepare_seconds=time.perf_counter() - started,
                           summary_calls=summarizer.counts[(user_id, wave)],
                           summary_input_estimated_units=summarizer.inputs[(user_id, wave)],
                           injected_summary_timeouts=summarizer.timeouts[(user_id, wave)])
                REQUEST.reset(token)

    service = MeasuredService(ControlledAnswer(), SessionLeaseStore(redis_client=control), repository,
                             summarizer=summarizer, **PARAMETERS)
    server, thread, url = start_server(build_app(service, control))
    records, waves = [], []
    try:
        started = time.perf_counter()
        for wave in range(args.waves):
            tick = time.perf_counter()
            current = asyncio.run(request_wave(url, users, wave, args.concurrency))
            elapsed = time.perf_counter() - tick
            with repository.engine.connect() as connection:
                watermarks = {row["user_id"]: row["summary_upto"] for row in connection.execute(select(conversations)).mappings()}
                coverage = dict(connection.execute(select(conversations.c.user_id, func.count(messages.c.id))
                    .outerjoin(messages, and_(messages.c.scope == conversations.c.scope, messages.c.id <= conversations.c.summary_upto))
                    .group_by(conversations.c.user_id)).all())
            for row in current:
                row.update(observations.get((row["user"], wave), {}))
                row["summary_upto"] = watermarks.get(row["user"])
                row["committed_summary_message_count"] = coverage.get(row["user"], 0)
                records.append(row)
            waves.append({"wave": wave, "seconds": elapsed, "rps": len(current) / elapsed})
        elapsed = time.perf_counter() - started
        with repository.engine.connect() as connection:
            status_counts = dict(connection.execute(select(turns.c.status, func.count()).group_by(turns.c.status)).all())
            message_count = connection.execute(select(func.count()).select_from(messages)).scalar_one()
            active_sql = connection.execute(select(func.count()).select_from(conversations).where(conversations.c.lease_until > time.time())).scalar_one()
        success = sum(row["success"] for row in records)
        rejected = Counter(str(row["http_status"]) for row in records if row.get("http_status") in {409, 429})
        timeout_rows = [row for row in records if row.get("injected_summary_timeouts")]
        repeated = {}
        for user in fault_users:
            successful_first = {label for item in summarizer.prompts if item["user"] == user and item["wave"] == 0 and item["completed"] for label in item["message_labels"]}
            next_wave = {label for item in summarizer.prompts if item["user"] == user and item["wave"] == 1 for label in item["message_labels"]}
            repeated[user] = len(successful_first & next_wave)
        summary = {"arm": args.arm, "trial": args.trial, "scenario": args.scenario,
            "concurrency": args.concurrency, "requests": len(records), "success": success,
            "peak_inflight_http_requests": service.bench_inflight["peak"],
            "failure_rate": 1 - success / len(records), "rejections": dict(rejected),
            "rps_including_between_wave_checks": len(records) / elapsed,
            "p50_seconds": percentile([row["seconds"] for row in records], .5),
            "p95_seconds": percentile([row["seconds"] for row in records], .95),
            "first_answer_p95_seconds": percentile([row["first_answer_seconds"] for row in records if row.get("first_answer_seconds") is not None], .95),
            "compression_status": dict(Counter(row.get("compression", "unavailable") for row in records)),
            "injected_timeout_requests": len(timeout_rows), "failed_requests_with_injected_summary_timeout": sum(not row["success"] for row in timeout_rows),
            "committed_message_counts_at_timeout": [row.get("committed_summary_message_count", 0) for row in timeout_rows],
            "repeated_message_labels_after_timeout": sum(repeated.values()),
            "summary_calls": sum(row.get("summary_calls", 0) for row in records),
            "summary_input_estimated_units": sum(row.get("summary_input_estimated_units", 0) for row in records),
            "reply_input_estimated_units": sum(row.get("reply_input_estimated_units", 0) for row in records),
            "completed_turns": status_counts.get("completed", 0), "running_turns": status_counts.get("running", 0),
            "message_count": message_count, "active_sql_leases": active_sql,
            "active_redis_leases": len(list(control.scan_iter(match="session:" + prefix + "*:turn-lock"))),
            "archival_complete": status_counts.get("completed", 0) == len(users) * args.history_rounds + success and message_count == len(users) * args.history_rounds * 2 + len(records) + success,
            "waves": waves,
            "scope": "同机真实HTTP/SSE、JWT、Redis限流/租约、SQLite；摘要与回答为可控替身，无产品工具/检查点/真实模型容量或实际Token结论"}
        write_json(output / "records.json", records)
        write_json(output / "summary-prompts.json", summarizer.prompts)
        write_json(output / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False))
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        for pattern in ("session:" + prefix + "*:turn-lock", "ratelimit:" + prefix + "*"):
            keys = list(control.scan_iter(match=pattern))
            if keys:
                control.delete(*keys)
        control.close()
        repository.engine.dispose()


def aggregate(output, protocol):
    """按相同负载聚合所有正式运行；多轮P95取中位数，失败和拒绝不从分母剔除。"""
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("runs/*/summary.json"))]
    groups = []
    for scenario in protocol["scenarios"]:
        for concurrency in protocol["concurrency"]:
            for arm in ("before", "current"):
                selected = [row for row in rows if row["arm"] == arm and row["scenario"] == scenario and row["concurrency"] == concurrency]
                if not selected:
                    continue
                count = sum(row["requests"] for row in selected)
                groups.append({"arm": arm, "scenario": scenario, "concurrency": concurrency,
                    "trials": len(selected), "requests": count, "success": sum(row["success"] for row in selected),
                    "failure_rate": 1 - sum(row["success"] for row in selected) / count,
                    "median_trial_p95_seconds": statistics.median(row["p95_seconds"] for row in selected),
                    "median_trial_rps": statistics.median(row["rps_including_between_wave_checks"] for row in selected),
                    "summary_calls": sum(row["summary_calls"] for row in selected),
                    "peak_inflight_http_requests": max(row["peak_inflight_http_requests"] for row in selected),
                    "summary_input_estimated_units": sum(row["summary_input_estimated_units"] for row in selected),
                    "reply_input_estimated_units": sum(row["reply_input_estimated_units"] for row in selected),
                    "injected_timeout_requests": sum(row["injected_timeout_requests"] for row in selected),
                    "failed_requests_with_injected_summary_timeout": sum(row["failed_requests_with_injected_summary_timeout"] for row in selected),
                    "committed_message_counts_at_timeout": [count for row in selected for count in row["committed_message_counts_at_timeout"]],
                    "repeated_message_labels_after_timeout": sum(row["repeated_message_labels_after_timeout"] for row in selected),
                    "archive_checks_all_passed": all(row["archival_complete"] for row in selected),
                    "no_active_sql_lease_after_response": all(row["active_sql_leases"] == 0 for row in selected),
                    "no_active_redis_lease_after_response": all(row.get("active_redis_leases", 0) == 0 for row in selected)})
    result = {"protocol": protocol, "groups": groups, "runs_completed": len(rows),
              "evaluator_fingerprint_verified": hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == protocol["evaluator_sha256"],
              "all_source_fingerprints_verified": all(fingerprints(protocol["sources"][arm]) == protocol["fingerprints"][arm] for arm in ("before", "current")),
              "limits": ["替身模拟推理等待，不代表千问或完整Agent能承受同样并发", "估算单位为UTF-8字节预算，不能写成真实Token",
                         "两版均已有双层租约及摘要失败降级，不预设失败率改善", "多轮同一会话按波次顺序，不把同会话409当成功", "本机SQLite容量不等于MySQL或线上容量"]}
    write_json(output / "summary.json", result)
    return result


def run(args):
    """冻结协议后交替顺序执行两版，所有子进程与原始结果保留；不自动调参或挑最佳重跑。"""
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = {"before": str(Path(args.before_root).resolve()), "current": str(Path(args.source_root).resolve())}
    protocol = {"version": "chat-backend-benchmark-v1", "date": "2026-12-01", "sources": sources,
        "fingerprints": {arm: fingerprints(path) for arm, path in sources.items()},
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "concurrency": args.concurrency, "trials": args.trials, "waves": args.waves, "history_rounds": args.history_rounds,
        "scenarios": args.scenarios, "service_parameters": PARAMETERS,
        "fault_rule": "summary_timeout场景每5个用户选1个，只在首波该用户第2次摘要调用注入超过1秒等待；这不是实测供应商超时率",
        "model": "controlled-summary-and-answer-stubs", "sqlite": "real-new-database-per-run", "redis": "127.0.0.1:6391/15",
        "system": {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count()},
        "seed_data_sha256": hashlib.sha256((SEED_USER + SEED_ANSWER + QUESTION + SUMMARY).encode()).hexdigest()}
    write_json(output / "protocol.json", protocol)
    for trial in range(args.trials):
        for concurrency in args.concurrency:
            for scenario in args.scenarios:
                for arm in (("before", "current") if trial % 2 == 0 else ("current", "before")):
                    if fingerprints(sources[arm]) != protocol["fingerprints"][arm]:
                        raise ValueError("运行前源码指纹变化")
                    destination = output / "runs" / f"t{trial + 1}-c{concurrency}-{scenario}-{arm}"
                    command = [sys.executable, str(Path(__file__).resolve()), "worker", "--source-root", sources[arm],
                        "--output", str(destination), "--arm", arm, "--trial", str(trial + 1), "--scenario", scenario,
                        "--concurrency", str(concurrency), "--waves", str(args.waves), "--history-rounds", str(args.history_rounds)]
                    print("RUN", destination.name, flush=True)
                    with (output / (destination.name + ".log")).open("w", encoding="utf-8") as stream:
                        completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, cwd=output, timeout=600)
                    if completed.returncode:
                        aggregate(output, protocol)
                        raise RuntimeError("运行失败，保留日志：" + destination.name)
                    print("DONE", destination.name, flush=True)
    report = aggregate(output, protocol)
    print(json.dumps(report["groups"], ensure_ascii=False, indent=2))


def main():
    """run组织两版对照，worker只运行单组；输出必须为新目录以保留失败与首次记录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--source-root", default=str(ROOT))
    parent.add_argument("--output", required=True)
    parent.add_argument("--waves", type=int, default=3)
    parent.add_argument("--history-rounds", type=int, default=20)
    runner = subs.add_parser("run", parents=[parent])
    runner.add_argument("--before-root", required=True)
    runner.add_argument("--concurrency", type=int, nargs="+", default=[10, 30, 100])
    runner.add_argument("--trials", type=int, default=3)
    runner.add_argument("--scenarios", nargs="+", choices=["normal", "summary_timeout"], default=["normal", "summary_timeout"])
    child = subs.add_parser("worker", parents=[parent])
    child.add_argument("--arm", required=True)
    child.add_argument("--trial", type=int, default=0)
    child.add_argument("--scenario", choices=["normal", "summary_timeout"], default="normal")
    child.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()
    workers = args.concurrency if isinstance(args.concurrency, list) else [args.concurrency]
    if not all(1 <= value <= 100 for value in workers) or not 1 <= args.waves <= 5 or args.history_rounds < 10:
        parser.error("并发范围1..100，波次1..5，历史至少10轮")
    if args.command == "run" and not 1 <= args.trials <= 5:
        parser.error("正式轮数范围1..5")
    run(args) if args.command == "run" else worker(args)


if __name__ == "__main__":
    main()
