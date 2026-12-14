"""重排接口和检索衔接回归：更深候选、有限返回、异常回退、接口结构与真实usage口径。"""
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.documents import Document

from model.reranker import DashScopeReranker, RerankError
from model.usage import UsageLedger, usage_scope
from rag.vector_store import VectorStoreService


def documents(*texts):
    """用不同正文表示不同候选，保留原对象供测试核验顺序和元数据未被改写。"""
    return [Document(page_content=text, metadata={'original': text}) for text in texts]


def service_fixture():
    """仅替换外部检索与排序接口，RRF、候选合并及回退执行生产方法。"""
    service = VectorStoreService.__new__(VectorStoreService)
    service.config = {'k': 3, 'candidate_k': 4, 'rerank': {'enabled': True}}
    service.vector_store = Mock()
    keyword = Mock()
    service._get_bm25_retriever = Mock(return_value=keyword)
    service.reranker = Mock()
    return service, keyword


def test_deeper_candidate_is_sent_to_reranker_but_only_three_returned():
    """两路第4名可以进入重排池，不能在RRF处提前截掉；最终仍只返回3段。"""
    service, keyword = service_fixture()
    vector = documents('v1', 'v2', 'v3', 'correct')
    keyword.invoke.return_value = documents('b1', 'b2', 'b3', 'correct')
    service.vector_store.similarity_search.return_value = vector
    service.reranker.rerank.return_value = [vector[3], vector[0], vector[1]]
    trace = {}
    result = service.hybrid_search('question', trace=trace)
    service.vector_store.similarity_search.assert_called_once_with('question', k=4)
    pool = service.reranker.rerank.call_args.args[1]
    assert len(pool) == 7 and sum(doc.page_content == 'correct' for doc in pool) == 1
    assert result[0] is vector[3] and len(result) == 3
    assert trace['ranking'] == 'rerank'


def test_rerank_failure_recovers_original_window_not_worse_wide_rrf():
    """深候选中两路共同的噪声可能冲到前面；失败时必须恢复原各取3的结果。"""
    service, keyword = service_fixture()
    vector = documents('a', 'v2', 'v3', 'shared-noise')
    sparse = documents('b', 'b2', 'b3', 'shared-noise')
    keyword.invoke.return_value = sparse
    service.vector_store.similarity_search.return_value = vector
    service.reranker.rerank.side_effect = RerankError('timeout')
    trace = {}
    result = service.hybrid_search('question', trace=trace)
    expected = service._rrf_fusion([vector[:3], sparse[:3]], top_n=3)
    assert [doc.page_content for doc in result] == [doc.page_content for doc in expected]
    assert 'shared-noise' not in [doc.page_content for doc in result]
    assert service._rrf_fusion([vector, sparse], top_n=3)[0].page_content == 'shared-noise'
    assert trace['ranking'] == 'rrf_fallback'
    assert service.reranker.rerank.call_count == 1


def test_disabled_rerank_preserves_original_depth():
    """关闭重排后不用20段候选改变旧基线，也不隐式调用模型。"""
    service, keyword = service_fixture()
    service.config['rerank']['enabled'] = False
    service.vector_store.similarity_search.return_value = documents('a')
    keyword.invoke.return_value = []
    assert len(service.hybrid_search('q')) == 1
    service.vector_store.similarity_search.assert_called_once_with('q', k=3)
    service.reranker.rerank.assert_not_called()


def test_empty_results_skip_api_and_retrieval_error_propagates():
    """空知识库不消耗重排额度；初筛存储错误不能伪装成排序回退成功。"""
    service, keyword = service_fixture()
    service.vector_store.similarity_search.return_value = []
    keyword.invoke.return_value = []
    assert service.hybrid_search('q') == []
    service.reranker.rerank.assert_not_called()
    service.vector_store.similarity_search.side_effect = RuntimeError('index unavailable')
    with pytest.raises(RuntimeError):
        service.hybrid_search('q')


def test_native_request_maps_indices_and_captures_actual_tokens():
    """执行真实HTTP序列化和JSON解析，验证嵌套协议、正确索引、分数排序以及Token账本。"""
    captured = []
    def handler(request):
        """保存本次请求供断言，并返回官方原生结构的有限排序结果。"""
        import json
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={'output': {'results': [
            {'index': 0, 'relevance_score': .2}, {'index': 2, 'relevance_score': .9}]},
            'usage': {'total_tokens': 123}, 'request_id': 'trace-test'})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    reranker = DashScopeReranker('https://test/rerank', 'placeholder', client=client)
    docs = documents('a', 'b', 'c')
    ledger = UsageLedger()
    trace = {}
    with usage_scope(ledger, 'rerank-test'):
        result = reranker.rerank('question', docs, 2, trace=trace)
    assert result == [docs[2], docs[0]] and docs[2].metadata == {'original': 'c'}
    assert captured[0]['input']['query'] == 'question' and captured[0]['parameters']['top_n'] == 2
    assert ledger.report()['events'][0]['input_tokens'] == 123 and trace['input_tokens'] == 123
    client.close()


@pytest.mark.parametrize('items', [
    [{'index': 3, 'relevance_score': .9}], [{'index': -1, 'relevance_score': .9}],
    [{'index': True, 'relevance_score': .9}], [{'index': 0, 'relevance_score': '0.9'}],
    [{'index': 0, 'relevance_score': 1.1}], [],
])
def test_invalid_indices_types_scores_and_count_fail_explicitly(items):
    """错误序号、类型、分数或数量不得偷偷选错原文，交由检索层明确回退。"""
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'output': {'results': items}})))
    reranker = DashScopeReranker('https://test/rerank', 'placeholder', client=client)
    with pytest.raises(RerankError):
        reranker.rerank('q', documents('a'), 1)
    client.close()


def test_duplicate_indices_are_rejected():
    """返回多个相同序号会伪造多个证据，必须整体拒绝而不是重复返回。"""
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'output': {'results': [
        {'index': 0, 'relevance_score': .9}, {'index': 0, 'relevance_score': .8}]}})))
    with pytest.raises(RerankError):
        DashScopeReranker('https://test/rerank', 'placeholder', client=client).rerank('q', documents('a', 'b'), 2)
    client.close()


@pytest.mark.parametrize('status', [401, 403, 429, 500])
def test_http_errors_are_not_automatically_retried(status):
    """鉴权、额度、限流、服务错误每次仅发一条请求，避免无声重试消耗或长时间卡住。"""
    requests = []
    def handler(request):
        """计数请求并返回指定错误，不让测试连接真实网络。"""
        requests.append(request)
        return httpx.Response(status, json={'code': 'test-error'})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(RerankError):
        DashScopeReranker('https://test/rerank', 'placeholder', client=client).rerank('q', documents('a'))
    assert len(requests) == 1
    client.close()


def test_timeout_is_bounded_and_missing_usage_is_not_zero():
    """真实HTTP超时异常只传播一次；成功响应不报告usage时账本保留未知值。"""
    def timeout(request):
        """模拟网络等待超时，由httpx向上抛出标准超时类型。"""
        raise httpx.ReadTimeout('timeout', request=request)
    client = httpx.Client(transport=httpx.MockTransport(timeout))
    with pytest.raises(RerankError):
        DashScopeReranker('https://test/rerank', 'placeholder', client=client).rerank('q', documents('a'))
    client.close()
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'output': {'results': [{'index': 0, 'relevance_score': .5}]}})))
    ledger = UsageLedger()
    with usage_scope(ledger, 'missing'):
        DashScopeReranker('https://test/rerank', 'placeholder', client=client).rerank('q', documents('a'))
    assert ledger.report()['events'][0]['input_tokens'] is None
    client.close()


def test_endpoint_derives_from_existing_service_without_changing_host(monkeypatch):
    """默认在已有模型服务域名使用原生路径，不误拼成不支持的兼容模式接口。"""
    monkeypatch.delenv('RERANK_ENDPOINT', raising=False)
    monkeypatch.setenv('DASHSCOPE_BASE_URL', 'https://provider.example/compatible-mode/v1')
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'placeholder')
    instance = DashScopeReranker.from_settings({})
    assert instance.endpoint == 'https://provider.example/api/v1/services/rerank/text-rerank/text-rerank'
    instance.close()
