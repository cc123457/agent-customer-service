"""知识入库的纯准备阶段：PDF/OCR、切分、稳定片段ID；不创建模型客户端。"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

from langchain_core.documents import Document
from rag.chunking import ingestion_profile, split_knowledge

from utils.file_handler import get_file_md5_hex, txt_loader
from utils.pdf_parser import options_from_config, parse_pdf


@dataclass
class PreparedFile:
    """准备好的完整文件；ids与chunks逐项对应，report包含页码、方式和预览文字。"""

    path: str
    file_hash: str
    profile: str
    chunks: list[Document]
    ids: list[str]
    report: dict


def prepare_file(filepath, config, *, pdf_options=None, ocr=None):
    """先完整解析再切分，返回可预览资料；失败抛异常，绝不调用Embedding或写MD5清单。

    VectorStoreService和入库CLI共用；ocr仅供确定性异常测试注入，真实调用默认本地OCR。
    文件MD5不依赖模型/切分；完整FAQ与普通资料使用同一分块入口。
    稳定片段ID包含解析/分块指纹，供失败重试upsert；超预算FAQ等错误发生在写库前。
    """
    path = Path(filepath).resolve()
    digest = get_file_md5_hex(str(path))
    if not digest:
        raise ValueError(f"无法计算文件指纹：{path.name}")
    options = pdf_options or options_from_config(config)
    if path.suffix.lower() == ".pdf":
        result = parse_pdf(path, options=options, ocr=ocr)
        documents = result.documents
        report = result.report()
        report["preview"] = [{"page_number": doc.metadata["page_number"], "text": doc.page_content} for doc in documents]
    elif path.suffix.lower() == ".txt":
        documents = txt_loader(str(path))
        report = {"documents": len(documents), "pages": [], "ocr_pages": 0,
                  "preview": [{"text": doc.page_content} for doc in documents]}
    else:
        raise ValueError("知识库仅支持TXT和PDF")
    chunks, chunk_report = split_knowledge(documents, config)
    profile = ingestion_profile(config, options)
    ids = []
    for index, doc in enumerate(chunks):
        identity = hashlib.sha256(f"knowledge:{digest}:{profile}:{index}".encode()).hexdigest()
        doc.metadata.update(file_md5=digest, chunk_index=index, parser_profile=profile)
        ids.append(identity)
    if get_file_md5_hex(str(path)) != digest:
        raise ValueError("解析期间文件发生变化，请重新入库")
    report.update(source=str(path), file_md5=digest, parser_profile=profile, chunks=len(chunks),
                  characters=sum(len(doc.page_content) for doc in documents), chunking=chunk_report)
    return PreparedFile(str(path), digest, profile, chunks, ids, report)
