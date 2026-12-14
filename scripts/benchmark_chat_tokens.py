"""两版同历史的真实摘要/回答Token补测；小样本顺序调用，不混入100并发替身基准。"""
import argparse
import asyncio
from collections import Counter
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmark_chat_backend import PARAMETERS, QUESTION, SEED_ANSWER, SEED_USER, fingerprints, seed, write_json


CALL = ContextVar("live_bench_call", default=("none", 0))


def worker(args):
    """真实API只在本分支创建；保留全部usage和失败，首个鉴权/额度错误后阻断后续调用。"""
    sys.path.insert(0, str(args.source_root))
    from dotenv import load_dotenv
    # --env-file是显式补测输入，优先于启动终端中遗留的同名环境变量；不写回任何密钥。
    load_dotenv(args.env_file, override=True)
    logging.getLogger("agent").addHandler(logging.NullHandler())
    logging.disable(logging.CRITICAL)
    from langchain_openai import ChatOpenAI
    from services.chat_service import ChatService
    from db.memory_repository import MemoryRepository
    from memory.session_lease import SessionLeaseStore
    from model.usage import UsageLedger, usage_scope, record_usage
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    repository = MemoryRepository("sqlite:///" + (output / "memory.db").as_posix())
    repository.initialize()
    users = ["live_bench_" + str(index) for index in range(args.cases)]
    seed(repository, users, 20)
    model = ChatOpenAI(model=args.model, api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL"), temperature=0, max_tokens=128, max_retries=0,
        timeout=20, extra_body={"enable_thinking": False})
    ledger = UsageLedger()
    calls, summary_counts = [], Counter()
    denied, blocked, used = False, False, 0

    async def invoke(prompt, stage):
        """按实际响应usage计量；调用次数上限和鉴权熔断不伪造成功结果。"""
        nonlocal denied, blocked, used
        if blocked or used >= args.max_api_calls:
            raise RuntimeError("API调用已阻断或达到本轮上限")
        user, wave = CALL.get()
        used += 1
        started = time.perf_counter()
        item = {"user": user, "wave": wave, "stage": stage}
        try:
            with usage_scope(ledger, stage):
                response = await model.ainvoke(prompt)
                usage = response.usage_metadata or {}
                record_usage(args.model, "chat", usage)
            item.update(usage=usage, output=response.content)
            return response
        except Exception as error:
            item["error_type"] = type(error).__name__
            item["http_status"] = getattr(error, "status_code", None)
            blocked = True
            with usage_scope(ledger, stage):
                record_usage(args.model, "chat", error=type(error).__name__)
            if getattr(error, "status_code", None) in (401, 403):
                denied = True
            raise
        finally:
            item["seconds"] = time.perf_counter() - started
            calls.append(item)

    class RealSummary:
        """调用真实模型；故障组一个固定用户首波第2批在本地注入可取消超时。"""

        async def ainvoke(self, prompt):
            """注入等待不发送HTTP，不将其伪装成提供商超时或Token用量。"""
            user, wave = CALL.get()
            summary_counts[(user, wave)] += 1
            if user == users[0] and wave == 0 and summary_counts[(user, wave)] == 2:
                await asyncio.sleep(60)
            return await invoke(prompt, "summary")

    class RealAnswer:
        """使用同模型同系统要求生成回答；不运行产品工具Agent或Embedding。"""

        async def execute_stream(self, messages, user_id):
            """只把服务选择的上下文交给回答模型，真实输入Token由APIusage报告。"""
            prompt = [{"role": "system", "content": "你是设备客服。根据提供的巡检历史简短回答当前问题，证据不足时说明缺少什么，不编造。"}] + messages
            response = await invoke(prompt, "answer")
            yield {"type": "answer", "content": response.content}

    settings = {**PARAMETERS, "summary_timeout": 20, "compression_timeout": 40, "turn_timeout": 90, "lease_seconds": 120}
    service = ChatService(RealAnswer(), SessionLeaseStore(), repository, summarizer=RealSummary(), **settings)

    async def execute():
        """同一组用户按波次顺序请求；局部失败保留，达到接口阻断条件就结束而非重跑取好成绩。"""
        records = []
        for wave in range(args.waves):
            for user in users:
                if blocked or used >= args.max_api_calls:
                    return records
                token = CALL.set((user, wave))
                row = {"user": user, "wave": wave}
                turn = None
                try:
                    turn = await service.open_turn("load", QUESTION, user, "request_" + str(wave))
                    row["compression"] = turn.compression.value
                    row["messages"] = turn.messages
                    answer = []
                    async for event in service.reply_turn(turn, user):
                        if event["type"] == "answer":
                            answer.append(event["content"])
                    row.update(success=True, answer="".join(answer))
                except Exception as error:
                    row.update(success=False, error_type=type(error).__name__)
                    if turn is not None:
                        await service.close_turn(turn)
                finally:
                    CALL.reset(token)
                records.append(row)
                write_json(output / "records.json", records)
                write_json(output / "calls.json", calls)
        return records

    try:
        records = asyncio.run(execute())
        summary = {"arm": args.arm, "model": args.model, "cases": args.cases, "waves": args.waves,
            "planned_requests": args.cases * args.waves, "completed_requests": len(records),
            "success": sum(row["success"] for row in records), "api_calls": used, "blocked_authentication": denied,
            "blocked_api": blocked,
            "usage": ledger.report(), "scope": "顺序小样本真实摘要及回答；本地注入一次超时；不含Embedding、JWT/工具Agent容量"}
        write_json(output / "calls.json", calls)
        write_json(output / "summary.json", summary)
        print(json.dumps({key: value for key, value in summary.items() if key != "usage"}, ensure_ascii=False))
    finally:
        repository.engine.dispose()


def main():
    """主进程只组织两份源码快照，实际模型调用分别在隔离进程执行并核验代码指纹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-root", required=False)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--model", default="qwen3-omni-flash")
    parser.add_argument("--cases", type=int, default=2)
    parser.add_argument("--waves", type=int, default=2)
    parser.add_argument("--max-api-calls", type=int, default=24)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--arm")
    args = parser.parse_args()
    if not 1 <= args.cases <= 4 or not 1 <= args.waves <= 3 or not 1 <= args.max_api_calls <= 40:
        parser.error("真实补测范围：1..4个用户、1..3波、每版最多40次API调用")
    if args.worker:
        return worker(args)
    if not args.before_root:
        parser.error("主进程必须指定--before-root")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    roots = {"before": str(Path(args.before_root).resolve()), "current": str(Path(args.source_root).resolve())}
    protocol = {"sources": roots, "fingerprints": {arm: fingerprints(root) for arm,root in roots.items()},
                "model": args.model, "cases": args.cases, "waves": args.waves,
                "max_api_calls_per_arm": args.max_api_calls,
                "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(output / "protocol.json", protocol)
    summaries = {}
    for arm, root in roots.items():
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--arm", arm,
            "--source-root", root, "--output", str(output / arm), "--env-file", args.env_file,
            "--model", args.model, "--cases", str(args.cases), "--waves", str(args.waves),
            "--max-api-calls", str(args.max_api_calls)]
        with (output / (arm + ".log")).open("w", encoding="utf-8") as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=1200)
        path = output / arm / "summary.json"
        if process.returncode or not path.exists():
            summaries[arm] = {"setup_error": True}
            break
        summaries[arm] = json.loads(path.read_text(encoding="utf-8"))
        if summaries[arm]["blocked_api"]:
            break
    complete = len(summaries) == 2 and all(row.get("success") == args.cases * args.waves and row.get("usage", {}).get("unpriced_or_missing_calls") == 0 for row in summaries.values())
    result = {"protocol": protocol, "arms": summaries, "comparison_complete": complete,
              "all_source_fingerprints_verified": all(fingerprints(root) == protocol["fingerprints"][arm] for arm, root in roots.items()),
              "limits": ["与100并发受控替身基准分开，不用顺序小样本证明模型服务并发容量", "失败或usage缺失时不报告有效Token降幅", "参考原价不是实际账单"]}
    if complete:
        totals = {arm: {kind: sum(event["input_tokens"] for event in row["usage"]["events"] if event["stage"] == kind)
                        for kind in ("summary", "answer")} for arm,row in summaries.items()}
        result["input_tokens"] = totals
        before = sum(totals["before"].values())
        result["total_chat_input_reduction"] = 1 - sum(totals["current"].values()) / before if before else None
    write_json(output / "summary.json", result)
    print(json.dumps({"comparison_complete": complete, "output": str(output)}, ensure_ascii=False))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
