"""知识分块的唯一入口：编号FAQ保留完整问答，普通资料继续递归字符切分。"""
from dataclasses import asdict
import hashlib
import json
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.pdf_parser import options_from_config


QUESTION = re.compile(r'^[ \t]*(?:#{1,6}[ \t]*)?\d+[.、．)][ \t]*\**[^\r\n]*[？?]\**[ \t]*$')
HEADING = re.compile(r'^[ \t]*#{1,6}[ \t]+')


def chunking_options(config):
    """从chroma.yml读取内容分块策略，返回规范参数；省略时保留旧递归模式，非法配置报错。"""
    values = dict(config.get('chunking') or {})
    unknown = set(values) - {'strategy', 'version', 'max_faq_chars'}
    if unknown:
        raise ValueError('未知分块配置：' + ','.join(sorted(unknown)))
    strategy = values.get('strategy', 'recursive')
    if strategy not in {'faq', 'recursive'}:
        raise ValueError('分块strategy只能为faq或recursive')
    if strategy == 'recursive':
        return {'strategy': 'recursive'}
    version, limit = values.get('version', 'faq-v1'), values.get('max_faq_chars', 600)
    if version != 'faq-v1' or type(limit) is not int or not 1 <= limit <= 4000:
        raise ValueError('FAQ版本须为faq-v1，完整问答字符上限须为1至4000')
    return {'strategy': 'faq', 'version': version, 'max_faq_chars': limit}


def ingestion_profile(config, pdf_options=None):
    """以解析/分块参数返回稳定指纹；同时供片段ID、集合与MD5命名使用，内容MD5不变。"""
    values = {'pdf': asdict(pdf_options or options_from_config(config)),
              'chunk_size': config['chunk_size'], 'chunk_overlap': config['chunk_overlap'],
              'separators': config['separators']}
    options = chunking_options(config)
    # 递归模式沿用原指纹算法，便于核对旧资料；新FAQ策略显式加入指纹。
    if options['strategy'] != 'recursive':
        values['chunking'] = options
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def index_suffix(config):
    """新内容策略的索引版本后缀；无chunking配置的旧部署保持原集合/清单名称。"""
    return '_' + ingestion_profile(config) if config.get('chunking') else ''


def faq_spans(text):
    """按编号问句和章节标题返回(start,end,is_faq)原文范围；无问句返回空以走原递归路径。

    输入须已标准化换行。问答可以跨页，章节标题归下一问；未匹配的介绍/结尾保留，
    不推断答案含义，也不改写OCR识别文字。
    """
    if not any(QUESTION.fullmatch(line) for line in text.splitlines()):
        return []
    spans, start, offset, has_question = [], 0, 0, False
    for line in text.splitlines(keepends=True):
        body = line.rstrip('\n')
        question = bool(QUESTION.fullmatch(body))
        if has_question and (question or HEADING.match(body)):
            spans.append((start, offset, True))
            start, has_question = offset, False
        has_question = has_question or question
        offset += len(line)
    if text[start:].strip():
        spans.append((start, len(text), has_question))
    return spans


def span_metadata(documents, ranges, start, end):
    """合并实际覆盖页的元数据；页码记录起止，跨提取方式记录mixed，OCR置信度取保守最小值。"""
    touched = [doc.metadata for doc, (left, right) in zip(documents, ranges) if left < end and right > start]
    metadata = dict(touched[0]) if touched else dict(documents[0].metadata)
    pages = [row['page_number'] for row in touched if 'page_number' in row]
    if pages:
        metadata.update(page=pages[0]-1, page_number=pages[0])
        if pages[-1] != pages[0]:
            metadata['page_end'] = pages[-1]
    methods = {row['extraction_method'] for row in touched if 'extraction_method' in row}
    if len(methods) > 1:
        metadata['extraction_method'] = 'mixed'
    confidence = [row['ocr_mean_confidence'] for row in touched if 'ocr_mean_confidence' in row]
    if confidence:
        metadata['ocr_mean_confidence'] = min(confidence)
    return metadata


def split_knowledge(documents, config):
    """输入同一文件解析后的Document，返回分块及统计；失败抛错，调用方不能登记MD5。

    普通文件逐页保持原递归分块；编号FAQ按完整问答分块并校验正文完整保留。
    完整FAQ超预算或只有问题没有答案时拒绝该文件，不能偷偷截断或再拼下一问答案。
    """
    options = chunking_options(config)
    splitter = RecursiveCharacterTextSplitter(chunk_size=config['chunk_size'], chunk_overlap=config['chunk_overlap'],
                                              separators=config['separators'], length_function=len)
    texts = [doc.page_content.replace('\r\n', '\n').replace('\r', '\n') for doc in documents]
    text = '\n'.join(texts)
    spans = faq_spans(text) if options['strategy'] == 'faq' else []
    if not spans:
        chunks = [doc for doc in splitter.split_documents(documents) if doc.page_content.strip()]
        return chunks, {'strategy': 'recursive', 'faq_units': 0}
    ranges, offset = [], 0
    for content in texts:
        ranges.append((offset, offset+len(content)))
        offset += len(content)+1
    chunks, count = [], 0
    for start, end, is_faq in spans:
        raw = text[start:end]
        content = raw.strip()
        if not content:
            continue
        # 页码排除块边缘的空白，避免仅换行就误报跨页。
        start += len(raw)-len(raw.lstrip())
        end -= len(raw)-len(raw.rstrip())
        metadata = span_metadata(documents, ranges, start, end)
        if is_faq:
            lines = content.splitlines()
            position = next(i for i, line in enumerate(lines) if QUESTION.fullmatch(line))
            answer = '\n'.join(lines[position+1:]).strip()
            if not re.search(r'[\w\u3400-\u9fff]', answer):
                raise ValueError('编号FAQ没有答案正文，请检查原文件：' + lines[position])
            if len(content) > options['max_faq_chars']:
                raise ValueError(f"完整FAQ共{len(content)}字符，超过{options['max_faq_chars']}预算；请整理原文或调整预算")
            chunks.append(Document(page_content=content, metadata=metadata))
            count += 1
        else:
            chunks.extend(splitter.split_documents([Document(page_content=content, metadata=metadata)]))
    # 去空白后逐字对照，章节/答案一个也不能因为结构规则而丢掉。
    # 普通残余若太长会产生重叠，比较时仅核对完整结构范围已覆盖原文，FAQ正文无重叠。
    covered = ''.join(text[left:right] for left, right, _ in spans)
    if re.sub(r'\s+', '', covered) != re.sub(r'\s+', '', text):
        raise ValueError('结构分块没有完整保留解析原文')
    return chunks, {'strategy': 'faq', 'version': options['version'], 'faq_units': count,
                    'max_chunk_chars': max(map(lambda doc: len(doc.page_content), chunks), default=0)}
