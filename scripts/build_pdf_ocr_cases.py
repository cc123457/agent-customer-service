"""生成受控PDF验收资料；文字、扫描、混合共享明确原文，文件均新建在指定目录。"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader


def find_font(explicit=None):
    """选取可用中文字体；找不到则报错，不使用缺字字体伪造OCR质量材料。"""
    choices = [explicit] if explicit else [r"C:\Windows\Fonts\simhei.ttf",
                "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    for path in choices:
        if path and Path(path).is_file():
            return str(path)
    raise FileNotFoundError("请通过--font指定可读取的中文TTF/TTC字体")


def make_image(lines, font, *, rotate=False, low_resolution=False):
    """将固定原文画为图片，可控生成旋转/低分辨率资料；不调用OCR或聊天模型。"""
    image = Image.new("RGB", (1600, 220 + len(lines) * 95), "white")
    draw = ImageDraw.Draw(image)
    face = ImageFont.truetype(font, 52)
    for index, line in enumerate(lines):
        draw.text((70, 70 + index * 95), line, font=face, fill="black")
    if low_resolution:
        image = image.resize((image.width // 2, image.height // 2))
    return image.rotate(90, expand=True) if rotate else image


def build_cases(output, font=None, source_pdf=None):
    """新建三类各8页和空白页，并写金标准；已有目录非空时拒绝覆盖以保留首测。"""
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("测试资料目录已非空，请使用新目录")
    output.mkdir(parents=True, exist_ok=True)
    font = find_font(font)
    pdfmetrics.registerFont(TTFont("OCRFixtureChinese", font, subfontIndex=0))
    cases = []
    for kind in ("native", "scan", "mixed"):
        for index in range(8):
            model, code = f"X{10 + index}", f"E{index + 3:02d}"
            heading = f"设备检修记录 第{index + 1}项"
            lines = [f"设备型号：{model}", f"故障代码：{code}", "故障现象：无法正常充电。", "检查内容：充电触点和电源适配器。"]
            path = output / f"{kind}-{index + 1:02d}.pdf"
            writer = canvas.Canvas(str(path), pagesize=(595, 842), invariant=1)
            writer.setFont("OCRFixtureChinese", 18)
            image = None
            if kind == "native":
                for row, line in enumerate([heading] + lines):
                    writer.drawString(50, 780 - row * 45, line)
            else:
                rotated = index == 6
                image = make_image(([heading] if kind == "scan" else []) + lines, font,
                                   rotate=rotated, low_resolution=index == 7)
                if kind == "mixed":
                    # 文字标题确实存在，但关键型号/代码只在图片里，防止有标题就误判无需OCR。
                    writer.drawString(50, 780, heading)
                available_height = 650 if kind == "mixed" else 730
                scale = min(500 / image.width, available_height / image.height)
                width, height = image.width * scale, image.height * scale
                writer.drawImage(ImageReader(image), 45, (740 if kind == "mixed" else 790) - height,
                                 width=width, height=height)
            writer.showPage()
            writer.save()
            if image is not None:
                image.close()
            cases.append({"id": f"{kind}-{index + 1:02d}", "kind": kind, "path": path.name,
                          "expected_text": "\n".join([heading] + lines), "identifiers": [model, code],
                          "query": f"{model}无法充电的故障代码是什么？", "expected_code": code,
                          "rotated_image": index == 6 and kind != "native", "low_resolution": index == 7 and kind != "native",
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    blank = canvas.Canvas(str(output / "blank.pdf"), pagesize=(595, 842), invariant=1)
    blank.showPage()
    blank.save()
    if source_pdf:
        # 补充现有8页长文档的扫描/混合变体，避免只用短卡片得出过于乐观的OCR指标。
        import pypdfium2 as pdfium
        with pdfium.PdfDocument(str(source_pdf)) as source:
            source_texts = []
            scans = []
            for index in range(len(source)):
                page = source[index]
                textpage = page.get_textpage()
                source_texts.append(textpage.get_text_range())
                bitmap = page.render(scale=200 / 72)
                scans.append(bitmap.to_pil().convert("RGB").copy())
                bitmap.close()
                textpage.close()
                page.close()
        for kind in ("native", "scan", "mixed"):
            path = output / ("manual-" + kind + ".pdf")
            expected = []
            if kind == "native":
                shutil.copyfile(source_pdf, path)
                expected = source_texts
            else:
                writer = canvas.Canvas(str(path), pagesize=(595, 842), invariant=1)
                for index, image in enumerate(scans):
                    heading = f"项目资料第{index + 1}页"
                    if kind == "mixed":
                        writer.setFont("OCRFixtureChinese", 14)
                        writer.drawString(30, 818, heading)
                    available = 790 if kind == "mixed" else 830
                    scale = min(580 / image.width, available / image.height)
                    width, height = image.width * scale, image.height * scale
                    writer.drawImage(ImageReader(image), 7, available - height, width=width, height=height)
                    expected.append((heading + "\n" if kind == "mixed" else "") + source_texts[index])
                    writer.showPage()
                writer.save()
            cases.append({"id": "manual-" + kind, "kind": kind, "path": path.name,
                          "expected_text": "\n".join(expected), "identifiers": ["LDS", "VSLAM"],
                          "query": "扫地机器人是如何实现自主导航的？", "expected_code": "LDS",
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "source_document_pages": len(source_texts)})
        for image in scans:
            image.close()
    manifest = {"version": "pdf-ocr-fixture-v2" if source_pdf else "pdf-ocr-fixture-v1",
                "scope": "内部受控短页和可选现有长PDF渲染变体，非自然采集扫描分布或线上指标", "cases": cases}
    (output / "cases.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    """命令行指定输出目录和可选字体；只生成新测试文件，不修改data或知识库。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--font")
    parser.add_argument("--source-pdf", help="可选现有文字型PDF，额外生成整份扫描版和混合版")
    args = parser.parse_args()
    manifest = build_cases(args.output, args.font, args.source_pdf)
    print(json.dumps({"cases": len(manifest["cases"]), "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
