"""PDF按页解析：文字层优先，扫描页和未覆盖图片区域由本地OCR补充。"""
from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path
import re
from threading import RLock
import time
import unicodedata

from langchain_core.documents import Document


# PDFium不支持多个线程同时访问；离线入库按文档顺序处理，避免渲染崩溃。
_PDF_LOCK = RLock()
_OCR_LOCK = RLock()


class PdfParseError(ValueError):
    """PDF无法完整解析时抛出；调用方不得将该文件登记为入库成功。"""


@dataclass(frozen=True)
class PdfOptions:
    """PDF解析配置；mode为auto/force/text，预算限制渲染资源，不代表OCR准确率。"""

    mode: str = "auto"
    parser_version: str = "pdf-ocr-v1"
    dpi: int = 200
    max_pages: int = 200
    max_pixels: int = 16000000
    min_native_chars: int = 20
    min_image_area_ratio: float = 0.005
    low_confidence: float = 0.65

    def __post_init__(self):
        """构造时拒绝无效模式和资源预算，防止错误配置进入渲染或索引。"""
        if self.mode not in {"auto", "force", "text"}:
            raise ValueError("PDF模式只能是auto、force或text")
        if not self.parser_version or self.dpi < 72 or self.max_pages < 1 or self.max_pixels < 10000:
            raise ValueError("PDF解析版本、清晰度、页数或像素预算无效")
        if self.min_native_chars < 1 or not 0 <= self.min_image_area_ratio <= 1 or not 0 <= self.low_confidence <= 1:
            raise ValueError("PDF文字、图片或置信度阈值无效")


@dataclass
class PdfParseResult:
    """完整解析结果；documents供切分入库，pages供预览与验收，不含模型标准答案。"""

    documents: list[Document] = field(default_factory=list)
    pages: list[dict] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def report(self):
        """返回可写JSON的逐页报告；不把整份报告塞进每一个Chroma片段。"""
        return {"pages": self.pages, "elapsed_seconds": self.elapsed_seconds,
                "documents": len(self.documents), "ocr_pages": sum(row["ocr_regions"] > 0 for row in self.pages)}


def options_from_config(config=None):
    """读取chroma.yml中的pdf小节；省略时使用默认值，未知字段明确报错。"""
    values = dict((config or {}).get("pdf", {}))
    return PdfOptions(**values)


@lru_cache(maxsize=1)
def _ocr_engine():
    """第一次需要图片识字时才加载RapidOCR；文字型PDF不会初始化OCR模型。"""
    try:
        from rapidocr import RapidOCR
        return RapidOCR()
    except Exception as error:
        raise PdfParseError("本地OCR模型不可用，请安装OCR依赖并检查模型文件") from error


def recognize_image(image):
    """真实识别PIL图片；纵向文字框占多数时比较90/270度方向，修复横排扫描旋转后的行序。"""
    import numpy as np
    with _OCR_LOCK:
        # RapidOCR数组入口采用BGR；PIL图片先转RGB，再明确交换通道。
        array = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        engine = _ocr_engine()
        output = engine(array)
        rotation = 0
        if output.boxes is not None and len(output.boxes):
            vertical = sum((max(box[:, 1]) - min(box[:, 1])) > 1.5 * (max(box[:, 0]) - min(box[:, 0])) for box in output.boxes)
            if vertical > len(output.boxes) / 2:
                # 关闭候选方向的逐行180度纠正，避免两个整页方向都被纠正后无法比较。
                candidates = [(angle, engine(np.rot90(array, k=angle // 90).copy(), use_cls=False)) for angle in (90, 270)]
                rotation, output = max(candidates, key=lambda pair: sum(len(text) * float(score)
                    for text, score in zip(pair[1].txts or (), pair[1].scores if pair[1].scores is not None else ())))
    if output.txts is None:
        return []
    return [{"text": str(text), "score": float(score), "box": box.tolist(), "rotation_degrees": rotation}
            for text, score, box in zip(output.txts, output.scores, output.boxes)]


def _normal(text):
    """仅用于判断重复文字：统一全半角和空白，不纠正型号、金额或OCR内容。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def _text_ok(text):
    """判断文字层是否可用；大量替换符/控制符会触发OCR，而非把乱码直接入库。"""
    meaningful = [char for char in text if not char.isspace()]
    bad = sum(char == "\ufffd" or unicodedata.category(char).startswith("C") for char in meaningful)
    return bool(meaningful) and bad / len(meaningful) < 0.1


def _render(page, options):
    """按DPI渲染一页并返回独立PIL图片；超像素预算则降低分辨率，及时释放位图。"""
    width, height = page.get_size()
    scale = min(options.dpi / 72, math.sqrt(options.max_pixels / max(1, width * height)))
    bitmap = page.render(scale=scale)
    try:
        return bitmap.to_pil().convert("RGB").copy()
    finally:
        bitmap.close()


def _page_boxes(page, textpage):
    """取文字矩形及图片范围，用于按位置合并；坐标保持PDF左下原点直到输出排序。"""
    import pypdfium2.raw as raw
    blocks = []
    for index in range(textpage.count_rects()):
        rect = textpage.get_rect(index)
        text = textpage.get_text_bounded(*rect).strip()
        if text:
            blocks.append((rect, text))
    images = [tuple(obj.get_bounds()) for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE])]
    return blocks, images


def _crop_image(image, rect, width, height):
    """将未旋转PDF的左下坐标转成PIL左上坐标；返回独立裁剪图和像素范围。"""
    left, bottom, right, top = rect
    box = (max(0, int(left / width * image.width)), max(0, int((height - top) / height * image.height)),
           min(image.width, math.ceil(right / width * image.width)), min(image.height, math.ceil((height - bottom) / height * image.height)))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None, box
    return image.crop(box), box


def _read_ocr(image, ocr, threshold):
    """执行一次OCR并校验结果；低置信度行保留并标记，不自动补写或改正文字。"""
    rows = ocr(image)
    normalized = []
    for row in rows:
        text, score = str(row["text"]).strip(), float(row["score"])
        if text:
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise PdfParseError("OCR返回了无效置信度")
            normalized.append({"text": text, "score": score, "low_confidence": score < threshold,
                               "rotation_degrees": row.get("rotation_degrees", 0)})
    return normalized


def _parse_page(page, number, path, options, ocr):
    """解析一页并返回Document/诊断；扫描页失败向上抛出，真实空白页单独记录。"""
    started = time.perf_counter()
    width, height = page.get_size()
    textpage = page.get_textpage()
    try:
        native = textpage.get_text_range().strip()
        native_chars = len(native)
        blocks, image_rects = _page_boxes(page, textpage)
        native_valid = _text_ok(native)
        force = options.mode == "force"
        # 没有文字层的非空页面按整页识别；仅有少量文字时仍检查图片区域，不能只看字符数。
        whole_page = force or (options.mode != "text" and not native_valid)
        image_regions = []
        if options.mode == "auto" and native_valid:
            for rect in image_rects:
                left, bottom, right, top = rect
                if (right - left) * (top - bottom) < width * height * options.min_image_area_ratio:
                    continue
                covered = textpage.get_text_bounded(*rect)
                # 有足够文字覆盖的图片通常已附OCR文字层；不再次识别同一层。
                if len(_normal(covered)) < options.min_native_chars:
                    image_regions.append(rect)
        # PDF旋转后图片坐标换算不同；这类混合页改用整页OCR，避免裁到错误区域。
        if image_regions and page.get_rotation():
            whole_page, image_regions = True, []
        image = None
        ocr_rows = []
        region_count = 0
        method = "native"
        additions = []
        if whole_page or image_regions:
            image = _render(page, options)
            try:
                # 真正全白的页面无需OCR；有图形但识不出文字不能假称已成功处理。
                from PIL import ImageStat
                gray = image.convert("L")
                blank = ImageStat.Stat(gray).stddev[0] < 0.5 and ImageStat.Stat(gray).mean[0] > 250
                if blank and not native:
                    method = "blank"
                elif whole_page:
                    region_count = 1
                    ocr_rows = _read_ocr(image, ocr, options.low_confidence)
                    if not ocr_rows:
                        raise PdfParseError(f"第{number + 1}页未能识别出有效文字，请人工核查或调整OCR模式")
                    native, blocks = "", []
                    additions = [((0, 0, width, height), ocr_rows)]
                    method = "ocr"
                else:
                    method = "mixed"
                    seen_regions = set()
                    for rect in image_regions:
                        marker = tuple(round(value, 1) for value in rect)
                        if marker in seen_regions:
                            continue
                        seen_regions.add(marker)
                        crop, _ = _crop_image(image, rect, width, height)
                        if crop is None:
                            continue
                        try:
                            rows = _read_ocr(crop, ocr, options.low_confidence)
                        finally:
                            crop.close()
                        region_count += 1
                        ocr_rows.extend(rows)
                        additions.append((rect, rows))
            finally:
                image.close()
        if options.mode == "text" and not native_valid:
            if native:
                raise PdfParseError(f"第{number + 1}页文字层无效，text模式不能完成解析")
            method = "no_text"
        # 原文字块与新增图片文字按大致位置组合；单列文档优先，复杂表格不重建结构。
        pieces = list(blocks) if native and blocks else ([((0, 0, width, height), native)] if native else [])
        native_key = _normal(native)
        seen = set()
        for rect, rows in additions:
            lines = []
            for row in rows:
                key = _normal(row["text"])
                if not key or key in native_key or key in seen:
                    continue
                seen.add(key)
                prefix = "[OCR低置信度，需核对] " if row["low_confidence"] else ""
                lines.append(prefix + row["text"])
            if lines:
                pieces.append((rect, "\n".join(lines)))
        pieces.sort(key=lambda pair: (-round(pair[0][3], 1), pair[0][0]))
        # 文字层按原提取顺序保存；混合页才采用区域组合，防止普通PDF多栏顺序无故变化。
        content = native if not additions else "\n".join(text for _, text in pieces)
        confidence = sum(row["score"] for row in ocr_rows) / len(ocr_rows) if ocr_rows else None
        report = {"page_number": number + 1, "method": method, "native_chars": native_chars,
                  "output_chars": len(content), "ocr_regions": region_count,
                  "ocr_mean_confidence": confidence, "low_confidence_lines": sum(row["low_confidence"] for row in ocr_rows),
                  "ocr_rotation_degrees": sorted({row["rotation_degrees"] for row in ocr_rows}),
                  "elapsed_seconds": round(time.perf_counter() - started, 6)}
        if not content.strip():
            return None, report
        metadata = {"source": str(path), "page": number, "page_number": number + 1,
                    "extraction_method": method, "parser_version": options.parser_version}
        if confidence is not None:
            metadata["ocr_mean_confidence"] = confidence
        return Document(page_content=content, metadata=metadata), report
    finally:
        textpage.close()


def parse_pdf(filepath, password=None, options=None, ocr=None):
    """完整解析一个PDF，返回文字及报告；任一必需页失败则抛异常，不返回半份成功文档。

    file_handler.pdf_loader和入库预览脚本共用此入口；ocr可注入以测试异常，生产默认真实RapidOCR。
    本函数不切分、不调用Embedding、不访问Chroma、不登记MD5。所有新增索引由上层明确执行。
    """
    options = options or PdfOptions()
    path = Path(filepath).resolve()
    started = time.perf_counter()
    result = PdfParseResult()
    try:
        import pypdfium2 as pdfium
    except ImportError as error:
        raise PdfParseError("缺少pypdfium2，请先安装项目PDF依赖") from error
    try:
        with _PDF_LOCK:
            with pdfium.PdfDocument(str(path), password=password) as pdf:
                if len(pdf) > options.max_pages:
                    raise PdfParseError(f"PDF共{len(pdf)}页，超过{options.max_pages}页预算")
                for number in range(len(pdf)):
                    page = pdf[number]
                    try:
                        document, report = _parse_page(page, number, path, options, ocr or recognize_image)
                    finally:
                        page.close()
                    result.pages.append(report)
                    if document is not None:
                        result.documents.append(document)
    except PdfParseError:
        raise
    except Exception as error:
        raise PdfParseError(f"PDF解析失败：{path.name}（{type(error).__name__}）") from error
    result.elapsed_seconds = round(time.perf_counter() - started, 6)
    return result
