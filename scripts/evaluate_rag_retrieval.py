"""独立产品知识库检索验收：冻结标注、真实Embedding、三路对照与调试集候选深度选择。"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    """保存完整记录，自动创建父目录；正式入口仍拒绝复用已有输出目录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sha(path):
    """以文件字节计算SHA256，路径或读取异常直接上抛，不忽略来源缺失。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprints():
    """冻结相关实现、配置和评分器；不包含凭据、向量数据库、报告和输出缓存。"""
    paths = [path for name in ("rag", "utils", "model", "config") for path in (ROOT / name).rglob("*")
             if path.is_file() and path.suffix in {".py", ".yml"}]
    paths += [Path(__file__), ROOT / "evals/build_rag_knowledge_cases.py", ROOT / "evals/rag_retrieval_metrics.py"]
    return {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path) for path in sorted(set(paths))}


def validate_dataset(dataset, chunks, corpus):
    """调用API前核验原文件、证据ID和分组划分；未知证据、重复问题或跨划分主题均报错。"""
    ids = {row["id"] for row in chunks}
    assert len(ids) == len(chunks), "语料片段ID重复"
    assert len({row["id"] for row in dataset["cases"]}) == len(dataset["cases"]), "问题ID重复"
    assert len({row["query"] for row in dataset["cases"]}) == len(dataset["cases"]), "问题文本重复"
    for row in dataset["sources"]:
        assert sha(Path(corpus) / row["name"]) == row["sha256"], "原始资料变化"
    topics = defaultdict(set)
    for case in dataset["cases"]:
        topics[case["topic"]].add(case["split"])
        assert bool(case["evidence_groups"]) == case["answerable"]
        for group in case["evidence_groups"]:
            assert group["chunk_ids"] and set(group["chunk_ids"]).issubset(ids), "证据指向不存在片段"
    assert all(len(splits) == 1 for splits in topics.values()), "同主题改写跨调试/验收集"


class FrozenVectors:
    """使用本轮真实API生成的向量复用各路检索；复用耗时不冒充在线Embedding接口延迟。"""
    def __init__(self, delegate, values):
        """delegate仅标识模型空间；values按完整文本索引，未预先向量化的输入明确报错。"""
        self.delegate, self.values = delegate, values

    def embed_documents(self, texts):
        """返回各原始文本的真实向量，供独立Chroma写入；不发送新的网络请求。"""
        return [self.values[text] for text in texts]

    def embed_query(self, text):
        """返回相同问题的一份真实向量，让向量与混合通道公平复用；缺失时抛KeyError。"""
        return self.values[text]


def evaluate_cases(service, cases, depth, mode):
    """调用生产BM25、Chroma或RRF入口并保留失败；仅计检索内核耗时，不含预计算Embedding。"""
    from evals.rag_retrieval_metrics import score
    results = []
    for case in cases:
        started = time.perf_counter()
        try:
            if mode == "bm25":
                retriever = service._get_bm25_retriever()
                retriever.k = 3
                docs = retriever.invoke(case["query"])
            elif mode == "vector":
                docs = service.vector_store.similarity_search(case["query"], k=3)
            else:
                # 生产top_n同时控制候选数与最终数；取其前3与直接RRF保留Top3一致。
                docs = service.hybrid_search(case["query"], top_n=depth)[:3]
            row = score(case, [doc.metadata["eval_id"] for doc in docs])
            row["returned_texts"] = [doc.page_content for doc in docs]
        except Exception as error:
            row = score(case, [], error=type(error).__name__)
            row["returned_texts"] = []
        row.update(mode=mode, candidate_depth=depth, search_kernel_seconds=time.perf_counter() - started)
        results.append(row)
    return results


def report_group(records):
    """汇总准确性、类别及内核P95；故障仍计分母，时间口径不包括Embedding或回答模型。"""
    from evals.rag_retrieval_metrics import aggregate
    value = aggregate(records)
    times = sorted(row["search_kernel_seconds"] for row in records)
    value["search_kernel_p95_ms"] = times[max(0, math.ceil(len(times) * .95) - 1)] * 1000 if times else None
    value["by_category"] = {category: aggregate([row for row in records if row["category"] == category])
                            for category in sorted({row["category"] for row in records})}
    return value


def main(argv=None):
    """先冻结、再真实向量化、只用dev选择候选深度、最后一次验收；API首次失败后停止并保留用量。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="包含cases.json和chunks.json的已生成目录")
    parser.add_argument("--corpus", default=str(ROOT / "data"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--env-file", required=True)
    parser.add_argument("--model", default="text-embedding-v3")
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from dotenv import load_dotenv
    load_dotenv(args.env_file, override=True)
    directory = Path(args.dataset)
    dataset = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
    chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
    validate_dataset(dataset, chunks, args.corpus)
    protocol = {"dataset_sha256": sha(directory / "cases.json"), "chunks_sha256": sha(directory / "chunks.json"),
        "sources": dataset["sources"], "source_fingerprints": fingerprints(), "model": args.model, "dimensions": 1024,
        "depth_candidates": [3, 10, 20], "final_k": 3,
        "selection": "仅dev，依次最大化证据覆盖/完整证据/精确率/MRR，同分取更小深度。test不调参。",
        "scope": "真实Embedding/Chroma/BM25/RRF；不调用聊天模型，不运行Agent查询改写、工具总结或最终回答。",
        "latency_scope": "共享预计算真实查询向量，报告检索内核P95；API批次耗时单列，不称完整在线查询延迟。"}
    write_json(output / "protocol.json", protocol)
    from langchain_openai import OpenAIEmbeddings
    from langchain_core.documents import Document
    from model.usage import MeteredEmbeddingClient, UsageLedger, usage_scope
    from rag.vector_store import VectorStoreService
    embedding = OpenAIEmbeddings(model=args.model, dimensions=1024, api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("DASHSCOPE_BASE_URL"), check_embedding_ctx_length=False, chunk_size=10,
        max_retries=0, request_timeout=25)
    embedding.client = MeteredEmbeddingClient(embedding.client, embedding.model)
    ledger, values, batches = UsageLedger(), {}, []
    document_texts = list(dict.fromkeys(row["text"] for row in chunks))
    query_texts = [row["query"] for row in dataset["cases"]]
    assert len(document_texts) + len(query_texts) <= 500, "超过本轮真实向量化预算"
    assert sum(map(len, document_texts + query_texts)) < 100000, "超过本轮字符预算"
    try:
        for stage, texts in (("documents", document_texts), ("queries", query_texts)):
            for start in range(0, len(texts), 10):
                batch = texts[start:start + 10]
                began = time.perf_counter()
                with usage_scope(ledger, "product_rag/" + stage):
                    vectors = embedding.embed_documents(batch)
                assert len(vectors) == len(batch) and all(len(vector) == 1024 for vector in vectors)
                values.update(zip(batch, vectors))
                batches.append({"stage": stage, "start": start, "texts": len(batch), "seconds": time.perf_counter() - began})
                write_json(output / "embedding-progress.json", {"batches": batches, "usage": ledger.report()})
                print(f"Embedding {stage}: {start + len(batch)}/{len(texts)}", flush=True)
    except Exception as error:
        write_json(output / "summary.json", {"status": "blocked", "error_type": type(error).__name__,
            "usage": ledger.report(), "completed_batches": batches, "comparison_complete": False})
        return 1
    write_json(output / "vectors.json", values)
    config = dict(dataset["chunk_config"])
    config.update(collection_name="product_rag_evaluation", persist_directory=str(output / "chroma"), md5_hex_store=str(output / "unused.md5"))
    config['rerank'] = {'enabled': False}  # 本入口保留原BM25/向量/RRF对照，不隐式调用排序API。
    service = VectorStoreService(embedding=FrozenVectors(embedding, values), config=config)
    started = time.perf_counter()
    service.vector_store.add_documents([Document(page_content=row["text"], metadata=row["metadata"]) for row in chunks], ids=[row["id"] for row in chunks])
    bm25_started = time.perf_counter()
    service._get_bm25_retriever()
    setup = {"chroma_write_seconds": bm25_started - started, "bm25_build_seconds": time.perf_counter() - bm25_started}
    dev = [case for case in dataset["cases"] if case["split"] == "dev"]
    test = [case for case in dataset["cases"] if case["split"] == "test"]
    from evals.rag_retrieval_metrics import select_depth
    dev_results = {depth: evaluate_cases(service, dev, depth, "hybrid") for depth in protocol["depth_candidates"]}
    dev_summary = {depth: report_group(records) for depth, records in dev_results.items()}
    selected = select_depth(dev_summary)
    # 在验收计分前把选择结果落盘，不能观察test成绩后再改选择。
    write_json(output / "dev-selection.json", {"selected_depth": selected, "summary": dev_summary, "records": dev_results})
    modes = [("bm25", 3), ("vector", 3), ("hybrid", 3)]
    if selected != 3:
        modes.append(("hybrid", selected))
    records = {f"{mode}_{depth}": evaluate_cases(service, test, depth, mode) for mode, depth in modes}
    write_json(output / "records.json", records)
    summary = {"status": "complete", "comparison_complete": all(not row["error"] for rows in records.values() for row in rows),
        "protocol": protocol, "setup": setup, "selected_depth": selected,
        "test": {key: report_group(rows) for key, rows in records.items()}, "dev": dev_summary,
        "all_source_fingerprints_verified": fingerprints() == protocol["source_fingerprints"],
        "dataset_unchanged": sha(directory / "cases.json") == protocol["dataset_sha256"] and sha(directory / "chunks.json") == protocol["chunks_sha256"],
        "usage": ledger.report(), "embedding_batches": batches,
        "limits": [dataset["scope"], dataset["gold_policy"], dataset["negative_policy"], protocol["latency_scope"],
                   "EvidenceRecall按必要事实组覆盖计，不是所有等价chunk的数量召回；同主题改写相关，不能当独立真实用户。",
                   "只做本次冻结检索验收，不声称最终回答准确率、自动拒答率、线上性能或费用下降。"]}
    write_json(output / "summary.json", summary)
    print(json.dumps({"selected_depth": selected, "test": {key: {name: value for name, value in row.items() if name != 'by_category'} for key, row in summary["test"].items()}}, ensure_ascii=False, indent=2))
    return 0 if summary["comparison_complete"] and summary["all_source_fingerprints_verified"] and summary["dataset_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
