"""PDF真实解析/渲染与可控OCR分支测试；识别质量另由真实模型验收报告衡量。"""
import io
import hashlib
from pathlib import Path
from unittest.mock import Mock

from PIL import Image, ImageDraw
from pypdf import PdfReader, PdfWriter
import pytest
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

from rag.ingestion import prepare_file
from rag.vector_store import VectorStoreService
from utils.config_handler import chroma_conf
from utils.file_handler import get_file_md5_hex, listdir_with_allowed_type, pdf_loader
from utils.pdf_parser import PdfOptions, PdfParseError, parse_pdf


def make_pdf(path, kinds=("native",)):
    """生成小型真实PDF；OCR结果由各测试注入，以可复现验证流程、页码和异常。"""
    writer = canvas.Canvas(str(path), pagesize=(400, 500), invariant=1)
    for kind in kinds:
        writer.setFont("Helvetica", 16)
        if kind in {"native", "mixed", "layered"}:
            writer.drawString(25, 450, "Inspection report. Device model X10.")
        if kind in {"scan", "mixed", "layered"}:
            image = Image.new("RGB", (900, 300), "white")
            ImageDraw.Draw(image).text((30, 100), "ERROR E03 DEVICE X10", fill="black", font_size=30)
            y = 400 if kind == "layered" else 200
            writer.drawImage(ImageReader(image), 20, y, width=360, height=90)
            image.close()
        writer.showPage()
    writer.save()
    return path


def sample_ocr(text="Error code E03. Device model X10.", score=0.99):
    """提供可控OCR输出；不将它计入真实识别质量或线上指标。"""
    return Mock(return_value=[{"text": text, "score": score}])


def service_stub(tmp_path):
    """只替换Chroma外部写入；真实运行文件读取、切分、MD5与稳定ID。"""
    service = VectorStoreService.__new__(VectorStoreService)
    service.config = dict(chroma_conf)
    service.vector_store = Mock()
    service._bm25_retriever = object()
    service.md5_store = str(tmp_path / "files.md5")
    return service


def test_native_text_never_calls_ocr_and_preserves_page(tmp_path):
    """文字PDF不额外识别，保留0基页码、1基展示页码及文件来源。"""
    path = make_pdf(tmp_path / "native.pdf")
    ocr = Mock(side_effect=AssertionError("native page must not call OCR"))
    result = parse_pdf(path, ocr=ocr)
    assert "X10" in result.documents[0].page_content
    assert result.documents[0].metadata["page"] == 0
    assert result.documents[0].metadata["page_number"] == 1
    assert result.report()["ocr_pages"] == 0
    ocr.assert_not_called()


def test_scanned_page_uses_full_page_ocr(tmp_path):
    """真实无文字层扫描页必须进入OCR，不得返回空成功文档。"""
    path = make_pdf(tmp_path / "scan.pdf", ("scan",))
    ocr = sample_ocr()
    result = parse_pdf(path, ocr=ocr)
    assert "E03" in result.documents[0].page_content
    assert result.documents[0].metadata["extraction_method"] == "ocr"
    ocr.assert_called_once()


def test_mixed_page_keeps_heading_and_image_only_identifier(tmp_path):
    """已有可选文字标题也必须检查下方截图，否则图片里的故障码会丢失。"""
    path = make_pdf(tmp_path / "mixed.pdf", ("mixed",))
    result = parse_pdf(path, ocr=sample_ocr())
    assert "Inspection report" in result.documents[0].page_content
    assert "E03" in result.documents[0].page_content
    assert result.pages[0]["method"] == "mixed"


def test_existing_text_over_image_does_not_duplicate_ocr(tmp_path):
    """已有文字层覆盖图片区域时不再次识别，以免重复OCR同一层。"""
    path = make_pdf(tmp_path / "layered.pdf", ("layered",))
    ocr = sample_ocr()
    result = parse_pdf(path, ocr=ocr)
    assert "X10" in result.documents[0].page_content
    ocr.assert_not_called()


def test_force_replaces_native_text_instead_of_concatenating(tmp_path):
    """强制模式使用整页识别结果，不重复拼接旧文字层。"""
    path = make_pdf(tmp_path / "native.pdf")
    result = parse_pdf(path, options=PdfOptions(mode="force"), ocr=sample_ocr("Device X10"))
    assert result.documents[0].page_content == "Device X10"
    assert result.pages[0]["native_chars"] > 0


def test_text_mode_exposes_missing_scan_content(tmp_path):
    """对照模式明确记录扫描页没有文字，而不是伪装成识别成功。"""
    path = make_pdf(tmp_path / "scan.pdf", ("scan",))
    result = parse_pdf(path, options=PdfOptions(mode="text"), ocr=sample_ocr())
    assert result.documents == []
    assert result.pages[0]["method"] == "no_text"


def test_blank_page_is_skipped_without_model(tmp_path):
    """全白页面可以跳过，不触发OCR或误记识别失败。"""
    path = make_pdf(tmp_path / "blank.pdf", ("blank",))
    ocr = sample_ocr()
    result = parse_pdf(path, ocr=ocr)
    assert not result.documents
    assert result.pages[0]["method"] == "blank"
    ocr.assert_not_called()


def test_failed_second_page_does_not_return_partial_success(tmp_path):
    """第一页正常、第二页OCR异常时整个解析失败，不给上层半份成功资料。"""
    path = make_pdf(tmp_path / "two.pdf", ("native", "scan"))
    with pytest.raises(PdfParseError):
        parse_pdf(path, ocr=Mock(side_effect=RuntimeError("OCR failed")))


def test_scan_with_no_recognized_text_is_not_success(tmp_path):
    """有内容的扫描页却识别为空应明确失败，允许调整清晰度后重试。"""
    path = make_pdf(tmp_path / "scan.pdf", ("scan",))
    with pytest.raises(PdfParseError, match="未能识别"):
        parse_pdf(path, ocr=Mock(return_value=[]))


def test_low_confidence_is_marked_without_correcting_identifier(tmp_path):
    """低置信度型号原样保留且标记，不能自动把XIO改为X10。"""
    path = make_pdf(tmp_path / "scan.pdf", ("scan",))
    result = parse_pdf(path, ocr=sample_ocr("Model XIO", 0.4))
    assert "XIO" in result.documents[0].page_content
    assert "需核对" in result.documents[0].page_content
    assert result.pages[0]["low_confidence_lines"] == 1


def test_page_limit_checked_before_ocr(tmp_path):
    """资源上限在读取正文前执行，避免无界渲染大文件。"""
    path = make_pdf(tmp_path / "two.pdf", ("native", "scan"))
    ocr = sample_ocr()
    with pytest.raises(PdfParseError, match="超过"):
        parse_pdf(path, options=PdfOptions(max_pages=1), ocr=ocr)
    ocr.assert_not_called()


def test_password_pdf_reports_failure_and_accepts_correct_password(tmp_path):
    """加密PDF密码不正确时明确失败，正确密码可正常提取。"""
    original = make_pdf(tmp_path / "original.pdf")
    writer = PdfWriter()
    writer.append(PdfReader(original))
    writer.encrypt("test-password")
    target = tmp_path / "encrypted.pdf"
    with target.open("wb") as stream:
        writer.write(stream)
    with pytest.raises(PdfParseError):
        parse_pdf(target)
    assert "X10" in parse_pdf(target, password="test-password").documents[0].page_content


def test_stable_ids_and_metadata_survive_splitting(tmp_path):
    """同文件同配置生成相同ID，片段保留文件MD5和页码。"""
    path = make_pdf(tmp_path / "native.pdf")
    first = prepare_file(path, chroma_conf)
    second = prepare_file(path, chroma_conf)
    assert first.ids == second.ids
    assert first.chunks[0].metadata["file_md5"] == get_file_md5_hex(str(path))
    assert first.chunks[0].metadata["page_number"] == 1


def test_parser_configuration_changes_ids_but_not_file_md5(tmp_path):
    """解析策略与文件内容指纹分开：配置变动不改变原文件MD5。"""
    path = make_pdf(tmp_path / "native.pdf")
    normal = prepare_file(path, chroma_conf)
    other = prepare_file(path, chroma_conf, pdf_options=PdfOptions(parser_version="next-version"))
    assert normal.file_hash == other.file_hash
    assert normal.ids != other.ids


def test_existing_manifest_is_preserved_and_skips_known_file(tmp_path):
    """本次不迁移旧清单；其中已有的文件仍跳过，不重复消耗Embedding。"""
    path = tmp_path / "existing.txt"
    path.write_text("original knowledge", encoding="utf-8")
    service = service_stub(tmp_path)
    original = get_file_md5_hex(str(path)) + "\n"
    Path(service.md5_store).write_text(original, encoding="utf-8")
    assert service.load_document([path])[0]["status"] == "skipped"
    assert Path(service.md5_store).read_text(encoding="utf-8") == original
    service.vector_store.add_documents.assert_not_called()


def test_failed_vector_write_is_not_registered_and_retry_reuses_ids(tmp_path):
    """向量写入中断后撤下本文件ID；重试使用同一组ID，成功后才登记MD5。"""
    path = tmp_path / "new.txt"
    path.write_text("new knowledge", encoding="utf-8")
    service = service_stub(tmp_path)
    service.vector_store.add_documents.side_effect = [RuntimeError("write interrupted"), None]
    assert service.load_document([path])[0]["status"] == "failed"
    assert not Path(service.md5_store).exists()
    first_ids = service.vector_store.add_documents.call_args.kwargs["ids"]
    service.vector_store.delete.assert_called_once_with(ids=first_ids)
    assert service.load_document([path])[0]["status"] == "indexed"
    assert service.vector_store.add_documents.call_args.kwargs["ids"] == first_ids
    assert get_file_md5_hex(str(path)) in Path(service.md5_store).read_text(encoding="utf-8")


def test_parse_failure_never_starts_embedding_or_manifest(tmp_path, monkeypatch):
    """OCR失败发生在任何向量写入前；已建索引和成功清单保持不变。"""
    path = make_pdf(tmp_path / "scan.pdf", ("scan",))
    monkeypatch.setattr("utils.pdf_parser.recognize_image", Mock(side_effect=RuntimeError("OCR unavailable")))
    service = service_stub(tmp_path)
    assert service.load_document([path])[0]["status"] == "failed"
    service.vector_store.add_documents.assert_not_called()
    assert not Path(service.md5_store).exists()


def test_uppercase_extension_and_missing_directory(tmp_path):
    """PDF大写后缀可枚举，错误目录不能伪装为文件列表。"""
    path = make_pdf(tmp_path / "native.PDF")
    assert str(path) in listdir_with_allowed_type(str(tmp_path), ("pdf",))
    assert prepare_file(path, chroma_conf).chunks
    with pytest.raises(NotADirectoryError):
        listdir_with_allowed_type(str(tmp_path / "missing"), ("pdf",))


def test_preview_cli_has_no_embedding_client_and_writes_report(tmp_path):
    """预览入口只解析资料，输出可核查的逐页正文和切分数量。"""
    from scripts.ingest_knowledge import main
    path = make_pdf(tmp_path / "native.pdf")
    output = tmp_path / "preview.json"
    assert main([str(path), "--output", str(output)]) == 0
    assert '"applied": false' in output.read_text(encoding="utf-8")
    assert "X10" in output.read_text(encoding="utf-8")


def test_real_chroma_upsert_metadata_and_repeated_ingestion(tmp_path):
    """真实独立Chroma验证ID、元数据及重复入库；本地向量替身只验证协议，不作语义质量指标。"""
    from langchain_core.embeddings import Embeddings

    class LocalEmbeddings(Embeddings):
        """提供可复现小向量，避免流程测试消耗外部Embedding额度。"""

        def embed_documents(self, texts):
            """按输入内容生成固定向量，供真实Chroma写入测试使用。"""
            return [[value / 255 for value in hashlib.sha256(text.encode()).digest()[:8]] for text in texts]

        def embed_query(self, text):
            """查询使用同一向量函数，仅验证调用兼容性。"""
            return self.embed_documents([text])[0]

    config = dict(chroma_conf, collection_name="ocr_chroma_test", persist_directory=str(tmp_path / "chroma"),
                  md5_hex_store=str(tmp_path / "manifest"))
    service = VectorStoreService(embedding=LocalEmbeddings(), config=config)
    path = make_pdf(tmp_path / "native.pdf")
    assert service.load_document([path])[0]["status"] == "indexed"
    first = service.vector_store.get(include=["metadatas", "documents"])
    assert first["metadatas"][0]["page_number"] == 1
    assert first["metadatas"][0]["extraction_method"] == "native"
    assert service.load_document([path])[0]["status"] == "skipped"
    assert service.vector_store.get()["ids"] == first["ids"]
    service.vector_store.delete_collection()


@pytest.mark.parametrize("values", [{"mode": "unknown"}, {"dpi": 0}, {"max_pages": 0}, {"low_confidence": 2}])
def test_invalid_pdf_options_fail_early(values):
    """配置错误先报错，不发起OCR或索引操作。"""
    with pytest.raises(ValueError):
        PdfOptions(**values)
