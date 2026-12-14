"""一次性退役v2缓存；默认只读预览，apply须确认旧发布者已停止，不删除SQL事实。"""
import argparse
import hashlib
import json
import os
import re
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url


def legacy_plan(engine):
    """只读取得旧登记及数据库所有者ID，不调用仓库初始化；缺少登记时不猜任意Redis前缀。"""
    tables = set(inspect(engine).get_table_names())
    if "memory_cache_namespaces" not in tables:
        return [], []
    with engine.connect() as connection:
        namespaces = [dict(row) for row in connection.execute(text(
            "SELECT `partition`, prefix FROM memory_cache_namespaces")).mappings()]
        users = [row[0] for row in connection.execute(text("SELECT user_id FROM memory_users"))] if "memory_users" in tables else []
    for row in namespaces:
        if not re.fullmatch(r"[0-9a-f]{64}", row["partition"]) or not re.fullmatch(r"[A-Za-z0-9:_-]{1,255}", row["prefix"]):
            raise ValueError("旧登记格式异常，请人工核对，拒绝扩大清理范围")
    return namespaces, users


def owned_keys(cache, control, namespaces, users):
    """只枚举本SQL库用户/历史分区可证明归属的旧键；不同用户/数据库的同前缀键不会被删除。"""
    from memory.fact_cache import FACT_FIELDS
    found = {"cache": set(), "control": set()}
    for row in namespaces:
        scopes, digests = set(), set()
        for user in users:
            scopes.add(hashlib.sha256(json.dumps([row["partition"], user], ensure_ascii=False).encode()).hexdigest())
            for size in range(len(FACT_FIELDS) + 1):
                for keys in combinations(sorted(FACT_FIELDS), size):
                    for limit in range(1, 101):
                        value = json.dumps([row["partition"], user, list(keys), limit], ensure_ascii=False, separators=(",", ":"))
                        digests.add(hashlib.sha256(value.encode()).hexdigest())
        prefix = row["prefix"]
        for key in cache.scan_iter(match=prefix + ":data:*", count=128):
            name = key.decode() if isinstance(key, bytes) else key
            tail = name[len(prefix + ":data:"):]
            identity, separator, version = tail.rpartition(":r")
            if separator and version.isascii() and version.isdecimal():
                own = identity in digests if ":" not in identity else identity.split(":", 1)[0] in scopes
                if own:
                    found["cache"].add(key)
        for scope in scopes:
            for kind in ("directory", "purge"):
                key = prefix + ":" + kind + ":" + scope
                if control.exists(key):
                    found["control"].add(key)
    return found


def retire(engine, cache, control, apply=False, writers_stopped=False):
    """预览只计数；确认停止旧写入后删除本人旧副本，再清登记，存储失败不清登记、不宣告完成。"""
    if apply and not writers_stopped:
        raise ValueError("apply前必须停止所有v2发布者，并显式传入--writers-stopped")
    namespaces, users = legacy_plan(engine)
    if namespaces and (cache is None or control is None):
        raise ValueError("有旧登记但缺少原缓存/控制Redis，不能认定旧副本不存在")
    found = owned_keys(cache, control, namespaces, users) if namespaces else {"cache": set(), "control": set()}
    result = dict(applied=apply, namespaces=len(namespaces), users=len(users),
                  old_body_keys=len(found["cache"]), old_control_keys=len(found["control"]), retired=False)
    if apply:
        for name, client in (("cache", cache), ("control", control)):
            keys = list(found[name])
            for offset in range(0, len(keys), 128):
                client.delete(*keys[offset:offset + 128])
        # 旧发布者停机是本命令的操作前提；再次枚举后才允许删除无正文的登记。
        remaining = owned_keys(cache, control, namespaces, users) if namespaces else found
        if any(remaining.values()):
            raise RuntimeError("旧键仍存在，保留登记并稍后重试")
        if namespaces:
            with engine.begin() as connection:
                for row in namespaces:
                    connection.execute(text("DELETE FROM memory_cache_namespaces WHERE `partition`=:partition AND prefix=:prefix"), row)
        result["retired"] = True
    return result


def main():
    """命令行只输出数量与异常类型，不输出连接凭据、用户ID或正文；失败返回非零。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--writers-stopped", action="store_true")
    args = parser.parse_args()
    if args.env_file:
        from dotenv import load_dotenv
        load_dotenv(args.env_file, override=True)
    from utils.path_tool import get_abs_path
    url = make_url(args.database_url or os.getenv("MEMORY_DATABASE_URL") or "sqlite:///" + get_abs_path("data/memory.db"))
    if url.get_backend_name() == "sqlite" and not Path(url.database or "").is_file():
        print(json.dumps(dict(database_exists=False, namespaces=0, retired=True)))
        return 0
    from redis import Redis
    options = dict(socket_connect_timeout=2, socket_timeout=3)
    cache_url, control_url = os.getenv("FACT_CACHE_REDIS_URL"), os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    cache = Redis.from_url(cache_url, **options) if cache_url else None
    control = Redis.from_url(control_url, **options) if cache_url else None
    engine = create_engine(url)
    try:
        print(json.dumps(retire(engine, cache, control, args.apply, args.writers_stopped), ensure_ascii=False))
        return 0
    except Exception as error:
        print(json.dumps(dict(error=type(error).__name__, retired=False)))
        return 1
    finally:
        engine.dispose()
        for client in (cache, control):
            if client is not None:
                client.close()


if __name__ == "__main__":
    raise SystemExit(main())
