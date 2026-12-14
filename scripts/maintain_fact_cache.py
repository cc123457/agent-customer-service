"""事实计划与缓存Outbox维护；默认预览，显式--apply才激活计划和投递失效事件。"""
import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def preview(database_url, limit):
    """只读预览现有库，不调用仓库initialize、不补旧删除屏障；不存在的SQLite文件不创建。"""
    from sqlalchemy import create_engine, inspect, select
    from sqlalchemy.engine import make_url
    from db.fact_cache_outbox import cache_outbox
    from db.memory_extensions import scheduled_facts
    if not 1 <= limit <= 1000:
        raise ValueError("缓存维护批量必须在1到1000之间")
    url = make_url(database_url)
    result = dict(applied=False, database_exists=True, schema_ready=False, due_users=0, pending_events=0)
    if url.get_backend_name() == "sqlite":
        path = Path(url.database or "")
        if not path.is_file():
            return dict(result, database_exists=False)
        uri = path.resolve().as_uri() + "?mode=ro"

        def readonly_connection():
            """SQLite预览使用只读URI，驱动也不能偷偷新建业务库或提交业务写入。"""
            return sqlite3.connect(uri, uri=True)
        engine = create_engine("sqlite://", creator=readonly_connection)
    else:
        engine = create_engine(url, connect_args={"connect_timeout": 3, "read_timeout": 5, "write_timeout": 5})
    try:
        existing = set(inspect(engine).get_table_names())
        result["schema_ready"] = {cache_outbox.name, scheduled_facts.name}.issubset(existing)
        with engine.connect() as connection:
            if cache_outbox.name in existing:
                result["pending_events"] = len(connection.execute(select(cache_outbox.c.user_id).where(
                    cache_outbox.c.state == "pending").limit(limit)).all())
            if scheduled_facts.name in existing:
                result["due_users"] = len(connection.execute(select(scheduled_facts.c.user_id).where(
                    scheduled_facts.c.status == "pending", scheduled_facts.c.effective_at <= time.time(),
                ).distinct().limit(limit)).all())
        return result
    finally:
        engine.dispose()


def main():
    """按显式环境/数据库选择仓库，仅输出计数，不输出数据库凭据、用户ID或记忆正文。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--database-url")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if args.env_file:
        from dotenv import load_dotenv
        load_dotenv(args.env_file, override=True)
    if not args.apply:
        from utils.path_tool import get_abs_path
        from sqlalchemy.engine import URL
        url = args.database_url or os.getenv("MEMORY_DATABASE_URL") or URL.create("sqlite", database=get_abs_path("data/memory.db"))
        print(json.dumps(preview(url, args.limit), ensure_ascii=False))
        return
    from db.memory_factory import _build_repository, get_memory_repository
    from memory.cache_maintenance import maintain_fact_cache
    repository = _build_repository(args.database_url) if args.database_url else get_memory_repository()
    try:
        print(json.dumps(maintain_fact_cache(repository, args.limit, args.apply), ensure_ascii=False))
    finally:
        repository.engine.dispose()


if __name__ == "__main__":
    main()
