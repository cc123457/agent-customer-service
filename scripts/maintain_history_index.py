"""分页回填本人旧历史索引；默认预览，--apply才写入，输出next_before_id供下一次续跑。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    """无需启动Agent；每次限制页数，真实Embedding仅在--apply且语义通道启用时调用。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--before-id", type=int)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    if args.env_file:
        from dotenv import load_dotenv
        load_dotenv(args.env_file, override=True)
    from db.memory_factory import get_memory_repository
    from memory.archive import MemoryArchive
    from memory.history_maintenance import backfill
    from utils.config_handler import memory_conf
    from utils.path_tool import get_abs_path
    repository = get_memory_repository()
    archive = MemoryArchive(repository, get_abs_path(memory_conf["retention"]["archive_directory"]))
    index = None
    options = dict(memory_conf["history_retrieval"].get("semantic", {}))
    if args.apply and options.pop("enabled", False):
        from model.factory import embed_model
        from memory.history_index import HistorySemanticIndex
        index = HistorySemanticIndex(repository, get_abs_path(options.pop("directory")), embed_model, **options)
    try:
        result = backfill(repository, args.user_id, archive, index, before_id=args.before_id,
                          page_size=args.page_size, max_pages=args.max_pages, apply=args.apply)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        if index:
            index.close()


if __name__ == "__main__":
    main()
