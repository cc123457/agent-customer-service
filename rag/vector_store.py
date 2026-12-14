from langchain_chroma import Chroma
from langchain_core.documents import Document
from utils.config_handler import chroma_conf
from model.factory import embed_model
from utils.path_tool import get_abs_path
from utils.file_handler import listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger
from langchain_community.retrievers import BM25Retriever
import jieba
import os
from pathlib import Path
from threading import RLock
from model.embedding_space import embedding_space
from rag.ingestion import prepare_file
from rag.chunking import index_suffix


_INGEST_LOCK = RLock()


class VectorStoreService:
    def __init__(self, *, embedding=None, config=None, reranker=None):
        """装配知识库并按Embedding空间及分块配置隔离集合/MD5清单；构造不调用模型。

        新分块策略不能读取旧清单而跳过，也不能把新旧chunk混查。未配置chunking的旧索引命名兼容。
        """
        self.config = dict(chroma_conf if config is None else config)
        self.reranker = reranker
        # candidate_k决定每路初筛数量；k决定最终返回给Agent的资料数量。
        final_k, candidate_k = self.config['k'], self.config.get('candidate_k', self.config['k'])
        if type(final_k) is not int or type(candidate_k) is not int or not 1 <= final_k <= candidate_k <= 100:
            raise ValueError('知识库候选数需满足1 <= k <= candidate_k <= 100')
        settings = self.config.get('rerank') or {}
        if not isinstance(settings, dict) or type(settings.get('enabled', False)) is not bool:
            raise ValueError('rerank.enabled必须为布尔值')
        active_embedding = embed_model if embedding is None else embedding
        self.space = embedding_space(active_embedding)
        self.index_version = index_suffix(self.config)
        self.md5_store = get_abs_path(self.config["md5_hex_store"]) + "." + self.space + self.index_version
        self.vector_store = Chroma(
            collection_name=self.config["collection_name"] + "_" + self.space + self.index_version,
            embedding_function=active_embedding,
            persist_directory=get_abs_path(self.config["persist_directory"]),
        )

        self._bm25_retriever = None   # BM25 关键词检索器（懒加载 + 缓存）

    def get_retriever(self):
        """返回混合检索器（向量 + BM25 关键词，RRF 融合）"""
        return HybridRetriever(self)

    def _load_all_documents(self) -> list[Document]:
        """从向量库取回所有分片文档，用于构建 BM25 关键词索引"""
        data = self.vector_store.get(include=["documents", "metadatas"])
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or [{}] * len(documents)
        docs = []
        for text, meta in zip(documents, metadatas):
            docs.append(Document(page_content=text, metadata=meta or {}))
        return docs

    def _get_bm25_retriever(self) -> BM25Retriever | None:
        """BM25 关键词检索器（中文用 jieba 分词，懒加载 + 缓存）"""
        if self._bm25_retriever is None:
            documents = [doc for doc in self._load_all_documents() if doc.page_content.strip()]
            if not documents:
                return None
            self._bm25_retriever = BM25Retriever.from_documents(
                documents,
                preprocess_func=jieba.lcut,   # 中文分词：默认按空格会整句当一词，BM25 失效
            )
            self._bm25_retriever.k = self.config["k"]
        return self._bm25_retriever

    def _retrieve_channels(self, query, limit):
        """按指定深度执行向量和BM25两路初筛，返回两份原片段列表；不融合、不重排、不生成回答。"""
        vector_docs = self.vector_store.similarity_search(query, k=limit)
        bm25_retriever = self._get_bm25_retriever()
        bm25_docs = []
        if bm25_retriever is not None:
            bm25_retriever.k = limit
            bm25_docs = bm25_retriever.invoke(query)
        return [vector_docs, bm25_docs]

    def hybrid_search(self, query: str, top_n: int = None, *, trace=None) -> list[Document]:
        """关闭重排时沿用原TopK/RRF；开启时扩大候选后重排，超时/接口/结构失败回退原窗口RRF。

        top_n只控制最终返回数；trace是调用方本次请求的字典，不保存为共享实例状态。
        初筛/Embedding错误仍向上传播；仅排序失败允许回退，避免伪装成整个检索成功。
        """
        top_n = self.config["k"] if top_n is None else top_n
        if type(top_n) is not int or not 1 <= top_n <= 100:
            raise ValueError("top_n must be an integer in 1..100")
        if not isinstance(query, str):
            raise ValueError('query must be a string')
        if not query.strip():
            return []
        settings = self.config.get('rerank') or {}
        enabled = settings.get('enabled', False)
        depth = max(top_n, self.config.get('candidate_k', top_n)) if enabled else top_n
        channels = self._retrieve_channels(query, depth)
        if trace is not None:
            trace.update(ranking='rrf', candidate_depth=depth)
        if not enabled:
            return self._rrf_fusion(channels, top_n=top_n)
        # RRF在这里仅合并并去重，保留全部候选给重排器，不能提前截成最终3段。
        candidates = self._rrf_fusion(channels, top_n=depth * 2)
        if not candidates:
            if trace is not None:
                trace['ranking'] = 'empty'
            return []
        rerank_trace = {}
        try:
            from model.reranker import DashScopeReranker, RerankError
            if getattr(self, 'reranker', None) is None:
                self.reranker = DashScopeReranker.from_settings(settings)
            result = self.reranker.rerank(query, candidates, top_n=top_n, trace=rerank_trace)
            if trace is not None:
                trace.update(ranking='rerank', candidate_count=len(candidates), rerank=rerank_trace)
            return result
        except RerankError as error:
            logger.warning('[RAG重排]失败后回退原窗口RRF：%s', type(error).__name__)
            if trace is not None:
                trace.update(ranking='rrf_fallback', rerank_error=type(error).__name__, rerank=rerank_trace)
            return self._rrf_fusion([docs[:top_n] for docs in channels], top_n=top_n)

    @staticmethod
    def _rrf_fusion(doc_lists: list, k: int = 60, top_n: int = 3) -> list[Document]:
        """RRF 融合：score = Σ 1/(k + rank)，按文档内容去重累加排名倒数"""
        fused = {}
        for docs in doc_lists:
            for rank, doc in enumerate(docs):
                key = doc.page_content
                if key not in fused:
                    fused[key] = [doc, 0.0]
                fused[key][1] += 1.0 / (k + rank + 1)
        ranked = sorted(fused.values(), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in ranked[:top_n]]

    def load_document(self, paths=None):
        """离线入库并返回逐文件结果：先完整解析，再upsert固定ID，最后原子登记MD5。

        默认读取data，仅复用当前Embedding/分块版本清单；新版离线构建和验证后切换配置，旧索引保留。
        单进程串行入库；请勿同时运行多个写入脚本。Chroma与清单不是跨存储原子事务，
        写入失败会尝试删除本文件ID；清理也失败时保留失败结果，稳定ID让下次重试不重复。
        """
        paths = list(paths) if paths is not None else listdir_with_allowed_type(
            get_abs_path(self.config["data_path"]), tuple(self.config["allow_knowledge_file_type"]))
        outcomes = []
        with _INGEST_LOCK:
            manifest = Path(self.md5_store)
            completed = set(manifest.read_text(encoding="utf-8").splitlines()) if manifest.exists() else set()
            for path in paths:
                digest = get_file_md5_hex(str(path))
                if digest and digest in completed:
                    outcomes.append({"source": str(path), "status": "skipped", "file_md5": digest})
                    continue
                prepared = None
                wrote = False
                try:
                    prepared = prepare_file(path, self.config)
                    if not prepared.chunks:
                        raise ValueError("文件没有可入库正文")
                    # 解析全部成功后才触及向量库；局部写入失败也需要让本实例BM25失效。
                    self._bm25_retriever = None
                    wrote = True
                    self.vector_store.add_documents(prepared.chunks, ids=prepared.ids)
                    # 清单保留原文件MD5格式，临时文件+replace避免半行写入误判成功。
                    manifest.parent.mkdir(parents=True, exist_ok=True)
                    temporary = manifest.with_name(manifest.name + ".tmp")
                    temporary.write_text("".join(value + "\n" for value in sorted(completed | {prepared.file_hash})), encoding="utf-8")
                    os.replace(temporary, manifest)
                    completed.add(prepared.file_hash)
                    outcomes.append({"source": str(path), "status": "indexed", "report": prepared.report})
                except Exception as error:
                    cleanup_error = None
                    if wrote:
                        try:
                            self.vector_store.delete(ids=prepared.ids)
                        except Exception as cleanup:
                            cleanup_error = str(cleanup)
                    outcomes.append({"source": str(path), "status": "failed", "error": str(error), "cleanup_error": cleanup_error})
                    logger.error("[知识入库]文件失败且未登记成功：%s", path, exc_info=True)
        return outcomes


class HybridRetriever:
    """混合检索器包装：暴露 invoke 接口，与 LangChain retriever 调用方式一致"""

    def __init__(self, service: VectorStoreService):
        """保存已创建的知识库服务，包装本身不检索，也不重复创建向量库。"""
        self._service = service

    def invoke(self, query: str) -> list[Document]:
        """返回混合检索/重排选中的原始片段；FAQ在入库时完整保存，不再读相邻块补齐。

        最终数量由k控制，基础检索错误继续向上传播，不改变工具执行或回答流程。
        """
        return self._service.hybrid_search(query)


if __name__ == '__main__':
    vs = VectorStoreService()

    vs.load_document()

    retriever = vs.get_retriever()

    res = retriever.invoke("迷路")
    for r in res:
        print(r.page_content)
        print("-"*20)


