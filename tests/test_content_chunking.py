"""按内容分块与新索引隔离验收；测试向量只验证存储流程，不作语义质量指标。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
import pytest

from rag.chunking import chunking_options, ingestion_profile, split_knowledge
from rag.ingestion import prepare_file
from rag.vector_store import HybridRetriever, VectorStoreService
from scripts.rebuild_knowledge import rebuild, validate_index
from utils.config_handler import chroma_conf


def config_for(tmp_path):
    """复制正式参数到临时独立目录，不碰正式库或真实模型。"""
    config = deepcopy(chroma_conf)
    config.update(collection_name='content_chunk_test', persist_directory=str(tmp_path/'chroma'),
                  md5_hex_store=str(tmp_path/'chroma/files.md5'))
    return config


class LocalEmbedding(Embeddings):
    """测试用固定小向量，仅验证真实Chroma隔离和持久化。"""
    model = 'offline-test'
    dimensions = 8
    openai_api_base = 'offline://test'

    def embed_documents(self, texts):
        """按文本摘要得到小向量，保持重复写入可复核。"""
        return [[number/255 for number in hashlib.sha256(text.encode()).digest()[:8]] for text in texts]

    def embed_query(self, text):
        """使用相同确定性算法，不调用网络。"""
        return self.embed_documents([text])[0]


def test_faq_keeps_partial_answer_with_following_lines():
    """问句后已有半句答案也完整保留，不依赖检索后看末行是否问句。"""
    text = '# 标题\n1. **如何晾干？**\n- 先吸水，\n再用冷风吹干。\n2. **如何保存？**\n- 放通风处。'
    chunks, report = split_knowledge([Document(page_content=text)], chroma_conf)
    assert len(chunks) == 2 and report['faq_units'] == 2
    assert '冷风吹干' in chunks[0].page_content and '如何保存' not in chunks[0].page_content
    assert ''.join(''.join(doc.page_content.split()) for doc in chunks) == ''.join(text.split())


def test_cross_page_metadata_and_ocr_sources():
    """FAQ跨页完整保存，页码不套第一张，提取方式/置信度合并自实际覆盖页。"""
    documents = [Document(page_content='1. 怎么做？\n先吸水，', metadata={'source':'a.pdf','page':0,'page_number':1,'extraction_method':'native'}),
                 Document(page_content='再冷风吹干。\n2. 怎么保存？\n通风处。', metadata={'source':'a.pdf','page':1,'page_number':2,
                          'extraction_method':'ocr','ocr_mean_confidence':.8})]
    chunks, _ = split_knowledge(documents, chroma_conf)
    assert chunks[0].metadata['page_number'] == 1 and chunks[0].metadata['page_end'] == 2
    assert chunks[0].metadata['extraction_method'] == 'mixed'
    assert chunks[0].metadata['ocr_mean_confidence'] == .8
    assert chunks[1].metadata['page_number'] == 2 and chunks[1].metadata['extraction_method'] == 'ocr'


def test_pdf_markdown_stars_and_section_titles():
    """容忍PDF多余星号；新章节标题附在下一问，避免借入上一问正文。"""
    text = '13. **怎么做？****\n- 冷风。\n## 保养\n14. **怎么清洗？**\n- 干布。'
    chunks, report = split_knowledge([Document(page_content=text)], chroma_conf)
    assert report['faq_units'] == 2
    assert '保养' not in chunks[0].page_content
    assert chunks[1].page_content.startswith('## 保养')


def test_plain_document_preserves_recursive_chunks():
    """数字说明列表不是FAQ，正文/页码逐项等于原递归模式结果。"""
    docs = [Document(page_content=('1. 每周检查设备。\n2. 定期维护。\n'*20),metadata={'page_number':1})]
    before = dict(chroma_conf, chunking={'strategy':'recursive'})
    legacy, _ = split_knowledge(docs,before)
    current, report = split_knowledge(docs,chroma_conf)
    assert [(d.page_content,d.metadata) for d in current] == [(d.page_content,d.metadata) for d in legacy]
    assert report['strategy'] == 'recursive'


def test_no_answer_and_oversized_faq_fail_before_indexing(tmp_path):
    """没有答案或超过预算则prepare失败，不产生半个问答或登记MD5。"""
    config = config_for(tmp_path)
    for text in ['1. 没有答案怎么办？', '1. 超长问题？\n'+'回答'*400]:
        file=tmp_path/'faq.txt'
        file.write_text(text,encoding='utf-8')
        with pytest.raises(ValueError):
            prepare_file(file,config)
    assert not (tmp_path/'chroma').exists()


def test_more_than_200_chars_stays_whole_under_faq_budget():
    """问答可超过普通块的200字符但不能超过FAQ预算，避免再次拆开。"""
    text='1. 如何处理？\n'+'完整操作。'*45
    chunks, _=split_knowledge([Document(page_content=text)],chroma_conf)
    assert len(chunks)==1 and chunks[0].page_content==text and len(text)>200


def test_configuration_and_source_md5_are_separate(tmp_path):
    """策略改变ID与索引版本，文件MD5不变；同策略重复准备ID相同。"""
    path=tmp_path/'faq.txt'
    path.write_text('1. 如何干燥？\n- 冷风吹干。',encoding='utf-8')
    config=config_for(tmp_path)
    first=prepare_file(path,config)
    second=prepare_file(path,config)
    previous=prepare_file(path,dict(config,chunking={'strategy':'recursive'}))
    assert first.ids==second.ids and first.file_hash==previous.file_hash
    assert first.profile!=previous.profile and first.ids!=previous.ids
    assert first.profile==ingestion_profile(config)


def test_new_collection_does_not_skip_due_to_old_md5(tmp_path):
    """真实Chroma：同源同Embedding，新策略不混入旧块，也不因旧清单跳过。"""
    config=config_for(tmp_path)
    config.pop('chunking')
    path=tmp_path/'faq.txt'
    path.write_text('1. 如何干燥？\n- 冷风吹干。\n2. 如何存放？\n- 通风。',encoding='utf-8')
    old=VectorStoreService(config=config,embedding=LocalEmbedding())
    assert old.load_document([path])[0]['status']=='indexed'
    old_ids=old.vector_store.get()['ids']
    config['chunking']={'strategy':'faq','version':'faq-v1','max_faq_chars':600}
    current=VectorStoreService(config=config,embedding=LocalEmbedding())
    assert current.md5_store!=old.md5_store and current.vector_store.get()['ids']==[]
    assert current.load_document([path])[0]['status']=='indexed'
    assert len(current.vector_store.get()['ids'])==2
    assert current.load_document([path])[0]['status']=='skipped'
    assert old.vector_store.get()['ids']==old_ids


def test_rebuild_and_repeat_verify_real_index(tmp_path):
    """整库验证后才ready；重复构建不重复写chunk，增加未知旧块时明确拒绝。"""
    config=config_for(tmp_path)
    path=tmp_path/'faq.txt'
    path.write_text('1. 如何干燥？\n- 冷风吹干。',encoding='utf-8')
    report=rebuild(config,[path],apply=True,embedding=LocalEmbedding())
    assert report['ready'] and (tmp_path/'chroma/ready.json').exists()
    assert rebuild(config,[path],apply=True,embedding=LocalEmbedding())['outcomes'][0]['status']=='skipped'
    service=VectorStoreService(config=config,embedding=LocalEmbedding())
    service.vector_store.add_documents([Document(page_content='外来旧片段')],ids=['unrelated'])
    with pytest.raises(ValueError,match='清单外'):
        rebuild(config,[path],apply=True,embedding=LocalEmbedding())


def test_rebuild_failure_no_ready_marker(tmp_path,monkeypatch):
    """Embedding中断后不登记ready；未写入的源文件继续保留。"""
    config=config_for(tmp_path)
    path=tmp_path/'faq.txt'
    path.write_text('1. 如何干燥？\n- 冷风吹干。',encoding='utf-8')
    monkeypatch.setattr(LocalEmbedding,'embed_documents',Mock(side_effect=RuntimeError('embedding failed')))
    with pytest.raises(RuntimeError):
        rebuild(config,[path],apply=True,embedding=LocalEmbedding())
    assert not (tmp_path/'chroma/ready.json').exists() and path.exists()


def test_retriever_returns_selected_blocks_without_neighbor_reads():
    """完整FAQ直接返回原片段，不额外读取邻居或改变排名。"""
    service=Mock()
    docs=[Document(page_content='1. 如何干燥？\n- 冷风吹干。')]
    service.hybrid_search.return_value=docs
    assert HybridRetriever(service).invoke('如何晾干') is docs
    service.vector_store.get.assert_not_called()


@pytest.mark.parametrize('values',[{'strategy':'unknown'},{'strategy':'faq','max_faq_chars':0},
                                 {'strategy':'faq','version':'unknown'},{'strategy':'faq','typo':1}])
def test_bad_configuration_fails(values):
    """策略和上限配置错误不继续入库，避免悄悄使用另一套切法。"""
    with pytest.raises(ValueError):
        chunking_options(dict(chroma_conf,chunking=values))
