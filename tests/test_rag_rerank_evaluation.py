"""新验收协议与标注勘误回归；不调用模型，不把已有题再称为未见题。"""
import hashlib
import json
from pathlib import Path

import pytest


def test_new_holdout_size_cross_chunk_and_topic_separation():
    """发布的新80题包含64正例、16负例、24跨片段题，基础主题与上一轮开发集区分。"""
    root=Path(__file__).resolve().parents[1]
    value=json.loads((root/'evals/rag_rerank_holdout/cases.json').read_text(encoding='utf-8'))
    old=json.loads((root/'evals/rag_knowledge/cases.json').read_text(encoding='utf-8'))
    assert len(value['cases'])==80 and sum(row['answerable'] for row in value['cases'])==64
    assert not {row['query'] for row in value['cases']}.intersection(row['query'] for row in old['cases'])
    groups=[row for row in value['cases'] if row['category']=='跨片段组合']
    assert len(groups)==24
    assert all(not set.intersection(*(set(group['chunk_ids']) for group in row['evidence_groups'])) for row in groups)


def test_equivalent_evidence_not_confused_with_different_value():
    """不同语序、砂/沙异体及等价磨损表达可支持同一事实，但不能把别的数值也算正确。"""
    import re
    from evals.build_rag_rerank_holdout import topics
    patterns={topic:groups[0]['patterns'] for topic,category,queries,groups in topics()}
    assert any(re.search(pattern,'拖地仅用清水,避免添加清洁液') for pattern in patterns['baby_water'])
    assert any(re.search(pattern,'拖布是否有砂粒、硬物') for pattern in patterns['scratches'])
    assert any(re.search(pattern,'刷毛磨损至<1cm、变形或断裂时更换') for pattern in patterns['bristles'])
    assert not any(re.search(pattern,'刷毛磨损至<2cm时更换') for pattern in patterns['bristles'])


def test_holdout_cannot_run_without_passing_development(tmp_path):
    """开发阶段未通过时，在任何API初始化前阻止使用新题反复试参数。"""
    from scripts.evaluate_rag_rerank import main
    held=tmp_path/'data'
    held.mkdir()
    for name in ('cases.json','chunks.json'):
        (held/name).write_text('[]',encoding='utf-8')
    freeze={'cases_sha256':hashlib.sha256((held/'cases.json').read_bytes()).hexdigest(),
            'chunks_sha256':hashlib.sha256((held/'chunks.json').read_bytes()).hexdigest()}
    (tmp_path/'freeze.json').write_text(json.dumps(freeze),encoding='utf-8')
    (tmp_path/'development.json').write_text(json.dumps({'comparison_complete':True,'development_acceptance':False}),encoding='utf-8')
    with pytest.raises(AssertionError,match='开发条件'):
        main(['--phase','holdout','--previous','unused','--holdout',str(held),'--freeze',str(tmp_path/'freeze.json'),
              '--development-result',str(tmp_path/'development.json'),'--env-file','unused','--output',str(tmp_path/'output')])
