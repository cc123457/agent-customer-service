"""百炼文本重排：一次请求按问题与候选正文排序，失败交给检索层回退，不自动重试。"""
import os
import time
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from model.usage import record_usage


class RerankError(RuntimeError):
    """排序接口、响应结构或输入配置异常；错误消息不包含密钥和原始响应正文。"""


class RankedItem(BaseModel):
    """接口只决定候选序号及相对分数，不允许越界序号、布尔索引、NaN或无穷值。"""
    model_config = ConfigDict(strict=True, extra='ignore', allow_inf_nan=False)
    index: int = Field(ge=0)
    relevance_score: float = Field(ge=0, le=1)


class DashScopeReranker:
    def __init__(self, endpoint, api_key, model='qwen3-rerank', timeout=5.0, client=None):
        """保存原生排序地址、凭据和超时；client可注入HTTP替身，构造时不发请求。"""
        if not api_key or not endpoint or not 0 < timeout <= 60:
            raise RerankError('排序地址、凭据或超时配置无效')
        self.endpoint, self.api_key, self.model = endpoint, api_key, model
        self.timeout, self._owns_client = timeout, client is None
        self.client = client if client is not None else httpx.Client(timeout=timeout)

    @classmethod
    def from_settings(cls, settings):
        """由知识库首次重排调用；复用当前服务域名生成百炼原生地址，可用专用环境变量覆盖。"""
        endpoint = os.getenv('RERANK_ENDPOINT')
        if not endpoint:
            base = urlsplit(os.getenv('DASHSCOPE_BASE_URL') or 'https://dashscope.aliyuncs.com/compatible-mode/v1')
            if not base.scheme or not base.netloc:
                raise RerankError('模型服务地址无效')
            endpoint = f'{base.scheme}://{base.netloc}/api/v1/services/rerank/text-rerank/text-rerank'
        return cls(endpoint, os.getenv('RERANK_API_KEY') or os.getenv('DASHSCOPE_API_KEY'),
                   model=settings.get('model', 'qwen3-rerank'), timeout=settings.get('timeout_seconds', 5.0))

    def rerank(self, query, documents, top_n=3, *, trace=None):
        """对本次候选发一次请求并返回排序后的原Document；异常抛RerankError，不修改正文或原对象。"""
        if not documents:
            return []
        if not isinstance(query, str) or not query.strip() or type(top_n) is not int or top_n < 1:
            raise RerankError('排序问题或返回数量无效')
        if len(documents) > 200 or any(not isinstance(doc.page_content, str) or not doc.page_content.strip() for doc in documents):
            raise RerankError('候选数量超限或候选正文为空')
        count = min(top_n, len(documents))
        started = time.perf_counter()
        reported_usage = None
        try:
            response = self.client.post(self.endpoint,
                headers={'Authorization': 'Bearer ' + self.api_key}, timeout=self.timeout,
                json={'model': self.model, 'input': {'query': query, 'documents': [doc.page_content for doc in documents]},
                      'parameters': {'top_n': count, 'return_documents': False}})
            if trace is not None:
                trace['http_status'] = response.status_code
            response.raise_for_status()
            payload = response.json()
            usage = payload.get('usage') or {}
            count_tokens = next((usage[key] for key in ('prompt_tokens', 'total_tokens')
                                 if type(usage.get(key)) is int and usage[key] >= 0), None)
            reported_usage = {'input_tokens': count_tokens, 'output_tokens': 0}
            raw = payload.get('output', {}).get('results')
            if not isinstance(raw, list) or len(raw) != count:
                raise RerankError('排序结果数量或结构无效')
            items = [RankedItem.model_validate(row) for row in raw]
            indices = [item.index for item in items]
            if len(set(indices)) != len(indices) or any(index >= len(documents) for index in indices):
                raise RerankError('排序结果包含重复或越界序号')
            # 不假设服务一定有序；分数相同保留返回顺序，分数不是跨问题的置信度。
            items.sort(key=lambda item: item.relevance_score, reverse=True)
            record_usage(self.model, 'rerank', reported_usage)
            if trace is not None:
                trace.update(model=self.model, input_tokens=count_tokens, request_id=payload.get('request_id'),
                             scores=[item.relevance_score for item in items])
            return [documents[item.index] for item in items]
        except (httpx.HTTPError, ValueError, TypeError, AttributeError, RerankError) as error:
            record_usage(self.model, 'rerank', reported_usage, error=type(error).__name__)
            if isinstance(error, RerankError):
                raise
            raise RerankError('排序接口调用或响应校验失败') from error
        finally:
            if trace is not None:
                trace['seconds'] = time.perf_counter() - started

    def close(self):
        """评测或服务清理时释放自身连接池；外部注入的客户端由调用者负责关闭。"""
        if self._owns_client:
            self.client.close()
