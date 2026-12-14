"""真实OCR受控验收：文字识别、标识完整性和BM25召回；可额外启用真实Embedding混合检索。"""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_community.retrievers import BM25Retriever
import jieba

from rag.ingestion import prepare_file
from utils.config_handler import chroma_conf, rag_conf
from utils.pdf_parser import PdfOptions


def normalized(text):
    """评分时仅统一全半角和空白，不修改识别到的字词、型号或故障码。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def edit_distance(first, second):
    """计算字符编辑距离；用于CER，不用标准答案反向修补模型输出。"""
    previous = list(range(len(second) + 1))
    for i, char in enumerate(first, 1):
        current = [i]
        for j, other in enumerate(second, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def main(argv=None):
    """读取已有固定资料，在新输出目录保存所有结果；默认不消耗聊天或Embedding额度。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--live-embedding", action="store_true", help="额外真实调用Embedding，只写独立测试集合")
    parser.add_argument("--env-file", help="显式读取模型环境文件，不输出密钥")
    args = parser.parse_args(argv)
    manifest_path = Path(args.cases).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("输出目录非空，请保留首轮记录并使用新目录")
    output.mkdir(parents=True, exist_ok=True)
    records, corpora = [], defaultdict(list)
    for arm, mode in (("text_only", "text"), ("ocr_auto", "auto")):
        for case in manifest["cases"]:
            path = manifest_path.parent / case["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
                raise ValueError("测试PDF指纹发生变化")
            row = {"id": case["id"], "kind": case["kind"], "arm": arm}
            started = time.perf_counter()
            try:
                prepared = prepare_file(path, chroma_conf, pdf_options=PdfOptions(**{**chroma_conf.get("pdf", {}), "mode": mode}))
                text = "\n".join(item["text"] for item in prepared.report["preview"])
                for doc in prepared.chunks:
                    doc.metadata["fixture_id"] = case["id"]
                corpora[(arm, case["kind"])].extend(prepared.chunks)
                reference, actual = normalized(case["expected_text"]), normalized(text)
                matched = [bool(re.search(r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?![A-Za-z0-9])", text)) for value in case["identifiers"]]
                row.update(status="ok", text=text, errors=edit_distance(reference, actual), reference_chars=len(reference),
                           identifiers_matched=sum(matched), identifiers_total=len(matched), identifiers_complete=all(matched),
                           report=prepared.report)
            except Exception as error:
                row.update(status="failed", error=str(error), errors=len(normalized(case["expected_text"])),
                           reference_chars=len(normalized(case["expected_text"])), identifiers_matched=0,
                           identifiers_total=len(case["identifiers"]), identifiers_complete=False)
            row["seconds"] = time.perf_counter() - started
            records.append(row)
    retrieval = []
    for (arm, kind), docs in corpora.items():
        retriever = BM25Retriever.from_documents(docs, preprocess_func=jieba.lcut, k=min(3, len(docs))) if docs else None
        for case in (item for item in manifest["cases"] if item["kind"] == kind):
            found = retriever.invoke(case["query"]) if retriever else []
            retrieval.append({"arm": arm, "kind": kind, "id": case["id"], "channel": "bm25",
                              "hit": any(doc.metadata.get("fixture_id") == case["id"] and case["expected_code"] in doc.page_content for doc in found),
                              "returned_ids": [doc.metadata.get("fixture_id") for doc in found]})
    # 空语料也计入分母，不能因为扫描对照没有文字就丢掉这组题。
    for arm in ("text_only", "ocr_auto"):
        for case in manifest["cases"]:
            if not any(row["arm"] == arm and row["id"] == case["id"] for row in retrieval):
                retrieval.append({"arm": arm, "kind": case["kind"], "id": case["id"], "channel": "bm25", "hit": False, "returned_ids": []})
    live = None
    # OCR结果先落盘；后续真实Embedding接口不可用，也不能丢掉已完成的本地验收。
    (output / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "retrieval.json").write_text(json.dumps(retrieval, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.live_embedding:
        # 此分支只在显式指定后调用真实API；金标准始终只用于评分，不作为入库正文。
        import os
        from dotenv import load_dotenv
        load_dotenv(args.env_file) if args.env_file else load_dotenv()
        from langchain_openai import OpenAIEmbeddings
        from rag.vector_store import VectorStoreService
        from model.usage import MeteredEmbeddingClient, UsageLedger, usage_scope
        embedding = OpenAIEmbeddings(model=os.getenv("EMBEDDING_MODEL_NAME") or rag_conf["embedding_model_name"],
            api_key=os.getenv("DASHSCOPE_API_KEY"), base_url=os.getenv("DASHSCOPE_BASE_URL"),
            dimensions=rag_conf.get("embedding_dimensions"), check_embedding_ctx_length=False,
            chunk_size=10, max_retries=0, request_timeout=20)
        embedding.client = MeteredEmbeddingClient(embedding.client, embedding.model)
        live = {"model": embedding.model, "dimensions": embedding.dimensions, "results": []}
        for kind in ("native", "scan", "mixed"):
            config = deepcopy(chroma_conf)
            config.update(collection_name="ocr_verification_" + kind, persist_directory=str(output / "chroma"),
                          md5_hex_store=str(output / (kind + ".md5")))
            config['rerank'] = {'enabled': False}  # OCR验收只比较解析后的原检索，不混入排序模型收益。
            service = VectorStoreService(embedding=embedding, config=config)
            docs = corpora[("ocr_auto", kind)]
            ledger = UsageLedger()
            try:
                with usage_scope(ledger, "pdf-ocr-" + kind):
                    service.vector_store.add_documents(docs, ids=[hashlib.sha256((kind + str(index) + doc.page_content).encode()).hexdigest() for index,doc in enumerate(docs)])
                    for case in (item for item in manifest["cases"] if item["kind"] == kind):
                        found = service.hybrid_search(case["query"])
                        live["results"].append({"id": case["id"], "kind": kind,
                            "hit": any(doc.metadata.get("fixture_id") == case["id"] and case["expected_code"] in doc.page_content for doc in found),
                            "returned_ids": [doc.metadata.get("fixture_id") for doc in found]})
            except Exception as error:
                # 首次接口/索引失败后停止整组，不能反复消耗额度或把未执行项当成成功。
                live["error_type"] = type(error).__name__
                live["complete"] = False
            finally:
                live.setdefault("usage", {})[kind] = ledger.report()
            if live.get("error_type"):
                break
        live.setdefault("complete", len(live["results"]) == len(manifest["cases"]))
    summaries = []
    for arm in ("text_only", "ocr_auto"):
        for kind in ("native", "scan", "mixed"):
            group = [row for row in records if row["arm"] == arm and row["kind"] == kind]
            hits = [row for row in retrieval if row["arm"] == arm and row["kind"] == kind]
            summaries.append({"arm": arm, "kind": kind, "cases": len(group),
                "failures": sum(row["status"] != "ok" for row in group),
                "character_error_rate": sum(row["errors"] for row in group) / sum(row["reference_chars"] for row in group),
                "identifier_accuracy": sum(row["identifiers_matched"] for row in group) / sum(row["identifiers_total"] for row in group),
                "bm25_evidence_recall_at3": sum(row["hit"] for row in hits) / len(hits),
                "ocr_pages": sum(row.get("report", {}).get("ocr_pages", 0) for row in group),
                "pages": sum(len(row.get("report", {}).get("pages", ())) for row in group),
                "mean_seconds": statistics.mean(row["seconds"] for row in group)})
    report = {"scope": manifest["scope"], "dataset_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "summaries": summaries, "live_hybrid": live,
              "versions": {name: importlib.metadata.version(name) for name in ("rapidocr", "pypdfium2", "onnxruntime")},
              "limits": ["内部受控合成页，未声称真实扫描分布效果", "默认仅测真实OCR及真实BM25，不冒充真实向量或最终问答效果", "不调用聊天模型"]}
    (output / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "retrieval.json").write_text(json.dumps(retrieval, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if any(row["status"] != "ok" for row in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
