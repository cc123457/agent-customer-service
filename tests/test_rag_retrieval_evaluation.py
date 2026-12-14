"""检索评测口径回归：多证据、替代出处、无答案、异常分母和冻结资料变化。"""
import hashlib
import importlib.util
from pathlib import Path

import pytest

from evals.rag_retrieval_metrics import aggregate, score, select_depth


def example(groups=(('a', 'a_other'), ('b',)), answerable=True):
    """构造两个必要事实及等价出处，避免把命中一条误判为全部证据找齐。"""
    return {"id": "q", "topic": "topic", "category": "故障", "split": "test", "answerable": answerable,
            "evidence_groups": [{"chunk_ids": list(group)} for group in groups] if answerable else []}


def test_hit_is_not_complete_recall_or_precision():
    """找回一个事实即Hit，但另一个必要事实丢失时Recall只有一半，不能写成完全成功。"""
    value = score(example(), ['a', 'irrelevant', 'other'])
    assert value['hit'] and not value['complete_evidence']
    assert value['evidence_recall'] == .5
    assert value['precision_at3'] == pytest.approx(1 / 3)


def test_alternative_source_covers_same_fact_and_duplicates_do_not_inflate():
    """同一事实的替代出处有效，重复同一ID不增加覆盖或精确率。"""
    value = score(example(), ['a_other', 'a_other', 'b'])
    assert value['evidence_recall'] == 1 and value['complete_evidence']
    assert value['precision_at3'] == pytest.approx(2 / 3)


def test_first_relevant_rank_controls_mrr():
    """前两条无关、第三条相关时倒数排名为1/3，不能只按返回非空判断排序质量。"""
    assert score(example(), ['x', 'y', 'b'])['reciprocal_rank'] == pytest.approx(1 / 3)


def test_failures_stay_in_positive_denominator():
    """一个成功加一个执行错误必须得到50%命中率，异常不从分母排除。"""
    rows = [score(example(), ['a', 'b']), score(example(), [], error='TimeoutError')]
    result = aggregate(rows)
    assert result['answerable'] == 2 and result['errors'] == 1
    assert result['hit_at3'] == .5 and result['evidence_recall_at3'] == .5


def test_unanswerable_is_separate_and_no_fake_recall():
    """无答案题返回三条也不能记为成功，且不将其当作正例召回零分混入。"""
    value = aggregate([score(example(answerable=False), ['x'])])
    assert value['hit_at3'] is None and value['evidence_recall_at3'] is None
    assert value['negative_nonempty_rate'] == 1


def test_depth_tie_prefers_smaller_and_coverage_has_priority():
    """相同质量选更小候选集，增加复杂度必须对应调试集上的实际收益。"""
    low = {'evidence_recall_at3': .5, 'complete_evidence_rate': .5, 'precision_at3': .5, 'mrr_at3': .5}
    assert select_depth({3: low, 10: dict(low), 20: dict(low)}) == 3
    assert select_depth({3: low, 10: dict(low, evidence_recall_at3=.6)}) == 10


@pytest.fixture
def evaluator():
    """仅导入标准库和入口定义，不创建Chroma、模型或网络连接。"""
    path = Path(__file__).resolve().parents[1] / 'scripts/evaluate_rag_retrieval.py'
    spec = importlib.util.spec_from_file_location('rag_evaluation_tests', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset_fixture(tmp_path):
    """建立一份真实小文件和对应证据，供来源变化与错误引用校验。"""
    source = tmp_path / 'test.txt'
    source.write_text('reference', encoding='utf-8')
    dataset = {'sources': [{'name': source.name, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}],
               'cases': [dict(example(groups=(('a',),)), query='question')]}
    return dataset, [{'id': 'a'}], source


def test_changed_corpus_is_rejected_before_api(evaluator, tmp_path):
    """原文件变化后拒绝对过期标签运行，不用旧标注给新文档报分。"""
    dataset, chunks, source = dataset_fixture(tmp_path)
    evaluator.validate_dataset(dataset, chunks, tmp_path)
    source.write_text('changed', encoding='utf-8')
    with pytest.raises(AssertionError, match='原始资料变化'):
        evaluator.validate_dataset(dataset, chunks, tmp_path)


def test_unknown_gold_chunk_is_rejected(evaluator, tmp_path):
    """标注指向不存在片段时必须显式失败，不能降低正确证据分母。"""
    dataset, chunks, source = dataset_fixture(tmp_path)
    dataset['cases'][0]['evidence_groups'][0]['chunk_ids'] = ['missing']
    with pytest.raises(AssertionError, match='不存在'):
        evaluator.validate_dataset(dataset, chunks, tmp_path)


def test_same_topic_cannot_leak_across_splits(evaluator, tmp_path):
    """同一原文问题的改写不能一条调试一条验收，避免挑参数时见过同主题。"""
    dataset, chunks, source = dataset_fixture(tmp_path)
    dataset['cases'].append(dict(dataset['cases'][0], id='q2', query='paraphrase', split='dev'))
    with pytest.raises(AssertionError, match='跨调试'):
        evaluator.validate_dataset(dataset, chunks, tmp_path)


def test_frozen_vectors_never_silently_call_model(evaluator):
    """遗漏查询向量时报错，不能隐式多调用模型导致比较用量或模型不一致。"""
    cache = evaluator.FrozenVectors(object(), {'query': [1, 0]})
    assert cache.embed_query('query') == [1, 0]
    with pytest.raises(KeyError):
        cache.embed_query('new query')


def test_existing_output_is_preserved(evaluator, tmp_path):
    """再次指定已有目录时拒绝运行，失败和较差成绩不被同名重跑覆盖。"""
    with pytest.raises(FileExistsError):
        evaluator.main(['--dataset', str(tmp_path), '--output', str(tmp_path), '--env-file', 'unused'])


def test_gold_rules_distinguish_warranty_boundary_and_component():
    """防止把1～2年误标至少2年，或把尘盒密封圈误标成水箱漏水证据。"""
    import re
    from evals.build_rag_knowledge_cases import catalog
    topics = {topic: groups for topic, category, questions, groups in catalog()[0]}
    assert not any(re.search(pattern, '一般整机保修1-2年，电池保修6个月') for pattern in topics['warranty_advice'][0]['patterns'])
    assert not any(re.search(pattern, '尘盒密封圈是否老化') for pattern in topics['water_leak'][1]['patterns'])


def test_label_review_keeps_original_prediction_and_can_add_equivalent_evidence():
    """标签勘误只能改变计分，原来的检索ID、顺序和首次结果必须保留。"""
    from copy import deepcopy
    from scripts.rescore_rag_retrieval import rescore
    case = dict(example(groups=(('a',),)), query='question')
    case['evidence_groups'][0].update(source='file', quote='original quote')
    before = {'cases': [case]}
    after = deepcopy(before)
    after['cases'][0]['evidence_groups'][0]['chunk_ids'].append('alternative')
    records = {'hybrid_3': [score(case, ['alternative'])]}
    result = rescore(before, after, records)
    assert result['scores']['hybrid_3']['hit_at3'] == 1
    assert not records['hybrid_3'][0]['hit']
    assert result['records']['hybrid_3'][0]['ranked_ids'] == records['hybrid_3'][0]['ranked_ids']


def test_label_review_rejects_rewriting_question_or_removing_fact():
    """不能通过改问法或删证据需求消除已知失败。"""
    from copy import deepcopy
    from scripts.rescore_rag_retrieval import rescore
    case = dict(example(groups=(('a',),)), query='question')
    case['evidence_groups'][0].update(source='file', quote='quote')
    before = {'cases': [case]}
    after = deepcopy(before)
    after['cases'][0]['query'] = 'easier question'
    with pytest.raises(AssertionError, match='改写'):
        rescore(before, after, {})


def test_supplement_really_requires_multiple_chunks():
    """用实际发布的标签检查组合题，避免多个事实仍全在一段而高估多段召回能力。"""
    import json
    from scripts.evaluate_rag_multievidence import build_cases
    path = Path(__file__).resolve().parents[1] / 'evals/rag_knowledge/cases.json'
    cases = build_cases(json.loads(path.read_text(encoding='utf-8')))
    assert len(cases) == 10
    assert all(not set.intersection(*(set(group['chunk_ids']) for group in case['evidence_groups'])) for case in cases)
