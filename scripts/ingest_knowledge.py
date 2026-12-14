"""知识入库CLI：默认只预览解析，--apply明确写入独立指定集合。"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.ingestion import prepare_file
from utils.config_handler import chroma_conf
from utils.file_handler import listdir_with_allowed_type
from utils.path_tool import get_abs_path


def main(argv=None):
    """解析文件并输出报告；预览不创建模型客户端，apply需显式指定独立目录和集合。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help="TXT/PDF路径；省略时读取配置中的data目录")
    parser.add_argument("--mode", choices=["auto", "force", "text"], default="auto")
    parser.add_argument("--output", help="JSON解析报告路径，含识别正文供核对")
    parser.add_argument("--apply", action="store_true", help="调用Embedding并写入指定知识库")
    parser.add_argument("--collection", help="apply必须显式指定；不自动替换现用知识库")
    parser.add_argument("--persist-directory", help="apply必须显式指定独立Chroma目录")
    parser.add_argument("--query", help="apply后试查一次混合检索；会产生查询Embedding用量")
    args = parser.parse_args(argv)
    config = deepcopy(chroma_conf)
    config.setdefault("pdf", {})["mode"] = args.mode
    files = args.files or listdir_with_allowed_type(get_abs_path(config["data_path"]), tuple(config["allow_knowledge_file_type"]))
    if args.apply:
        if not args.collection or not args.persist_directory:
            parser.error("--apply必须指定--collection和--persist-directory")
        target = Path(args.persist_directory).resolve()
        if target == Path(get_abs_path(chroma_conf["persist_directory"])).resolve():
            parser.error("此验证入口拒绝写入当前生产Chroma目录，请指定独立目录")
        config.update(collection_name=args.collection, persist_directory=str(target),
                      md5_hex_store=str(target / (args.collection + ".md5")))
        from rag.vector_store import VectorStoreService
        service = VectorStoreService(config=config)
        records = service.load_document(files)
        retrieval = [{"text": doc.page_content, "metadata": doc.metadata}
                     for doc in service.hybrid_search(args.query)] if args.query else []
    else:
        if args.query:
            parser.error("--query仅可与--apply一起使用")
        records = []
        for file in files:
            try:
                prepared = prepare_file(file, config)
                records.append({"source": str(file), "status": "preview", "report": prepared.report})
            except Exception as error:
                records.append({"source": str(file), "status": "failed", "error": str(error)})
        retrieval = []
    report = {"mode": args.mode, "applied": args.apply, "records": records, "retrieval": retrieval}
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    brief = {"applied": args.apply, "files": len(records), "failed": sum(row["status"] == "failed" for row in records),
             "chunks": sum(row.get("report", {}).get("chunks", 0) for row in records),
             "ocr_pages": sum(row.get("report", {}).get("ocr_pages", 0) for row in records), "report": args.output}
    print(json.dumps(brief, ensure_ascii=False))
    return 1 if brief["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
