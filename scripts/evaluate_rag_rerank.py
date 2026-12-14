"""第一轮重排对照：原RRF、深候选RRF与深候选重排，开发后一次运行冻结新80题。"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_rag_retrieval import FrozenVectors, fingerprints, report_group, sha, write_json
from evals.rag_retrieval_metrics import score


def protected_sources():
    """冻结实际业务、接口、评分和新题生成代码；不包含.env、输出目录或密钥。"""
    result=fingerprints()
    for name in ('scripts/evaluate_rag_rerank.py','evals/build_rag_rerank_holdout.py'):
        result[name]=sha(ROOT/name)
    return result


def development_cases(previous):
    """旧100题和已分析过的10题组合统一作为开发/回归，明确不再称新验收。"""
    cases=deepcopy(json.loads((ROOT/'evals/rag_knowledge/cases.json').read_text(encoding='utf-8'))['cases'])
    cases+=json.loads((Path(previous)/'multi-evidence-v1/cases.json').read_text(encoding='utf-8'))
    for case in cases:
        case['split']='dev'
    return cases


def main(argv=None):
    """显式区分开发和新题阶段；首个排序失败停止，回退不计重排成功，原记录与用量全部落盘。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('development','holdout'),required=True)
    parser.add_argument('--previous',required=True,help='上一轮完整工作目录，含已验证真实文档向量')
    parser.add_argument('--holdout',required=True,help='含cases.json/chunks.json的冻结新题目录')
    parser.add_argument('--freeze',required=True,help='调参前保存的新题指纹')
    parser.add_argument('--development-result',help='新题阶段必须读取已完成开发结果')
    parser.add_argument('--env-file',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args(argv)
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    previous=Path(args.previous).resolve()
    holdout=Path(args.holdout).resolve()
    freeze=json.loads(Path(args.freeze).read_text(encoding='utf-8'))
    assert sha(holdout/'cases.json')==freeze['cases_sha256'] and sha(holdout/'chunks.json')==freeze['chunks_sha256'],'新题或语料变化'
    if args.phase=='holdout':
        if not args.development_result:
            parser.error('新题验收必须指定开发结果')
        development=json.loads(Path(args.development_result).read_text(encoding='utf-8'))
        assert development['comparison_complete'] and development['development_acceptance'],'开发条件不满足，不运行新题挑分'
    dataset=json.loads((holdout/'cases.json').read_text(encoding='utf-8'))
    chunks=json.loads((holdout/'chunks.json').read_text(encoding='utf-8'))
    for item in dataset['sources']:
        assert sha(ROOT/'data'/item['name'])==item['sha256'],'原文资料变化'
    old=json.loads((previous/'live-v1/summary.json').read_text(encoding='utf-8'))
    assert old['comparison_complete'] and old['all_source_fingerprints_verified'] and old['dataset_unchanged']
    assert old['protocol']['model']=='text-embedding-v3' and old['protocol']['dimensions']==1024
    values=json.loads((previous/'live-v1/vectors.json').read_text(encoding='utf-8'))
    assert all(row['text'] in values for row in chunks),'冻结文档向量不完整'
    cases=development_cases(previous) if args.phase=='development' else dataset['cases']
    protocol={'phase':args.phase,'cases':len(cases),'source_fingerprints':protected_sources(),
        'holdout_freeze':freeze,'holdout_cases_sha256':sha(holdout/'cases.json'),
        'previous_vectors_sha256':sha(previous/'live-v1/vectors.json'),'embedding_model':'text-embedding-v3',
        'embedding_dimensions':1024,'rerank_model':'qwen3-rerank','candidate_k':20,'final_k':3,'rerank_timeout_seconds':5,
        'max_rerank_calls':120,'max_reported_rerank_input_tokens':1200000,
        'development_rule':'新方案的有答案Hit及事实组覆盖均不下降，且至少一项提升；所有调用真实重排成功。延迟及未知费用单列。',
        'scope':'同一文档与查询向量，真实Chroma/BM25/RRF及百炼原生排序；不调用回答模型。查询向量缓存复用，耗时不等于完整在线延迟。'}
    write_json(output/'protocol.json',protocol)
    write_json(output/'cases.json',cases)
    from dotenv import load_dotenv
    load_dotenv(args.env_file,override=True)
    from langchain_openai import OpenAIEmbeddings
    from langchain_core.documents import Document
    from model.usage import UsageLedger,MeteredEmbeddingClient,usage_scope
    from model.reranker import DashScopeReranker
    from rag.vector_store import VectorStoreService
    embedding=OpenAIEmbeddings(model='text-embedding-v3',dimensions=1024,
        api_key=os.getenv('DASHSCOPE_API_KEY'),base_url=os.getenv('DASHSCOPE_BASE_URL'),
        check_embedding_ctx_length=False,chunk_size=10,max_retries=0,request_timeout=25)
    embedding.client=MeteredEmbeddingClient(embedding.client,embedding.model)
    ledger=UsageLedger()
    missing=[case['query'] for case in cases if case['query'] not in values]
    try:
        for offset in range(0,len(missing),10):
            batch=missing[offset:offset+10]
            with usage_scope(ledger,'rerank_eval/query_embedding'):
                vectors=embedding.embed_documents(batch)
            values.update(zip(batch,vectors,strict=True))
            print(f'New query embeddings: {offset+len(batch)}/{len(missing)}',flush=True)
    except Exception as error:
        write_json(output/'summary.json',{'comparison_complete':False,'error_type':type(error).__name__,'usage':ledger.report()})
        return 1
    write_json(output/'query-vectors.json',{case['query']:values[case['query']] for case in cases})
    settings={'enabled':True,'model':'qwen3-rerank','timeout_seconds':5.0}
    reranker=DashScopeReranker.from_settings(settings)
    config=dict(dataset['chunk_config'],candidate_k=20,rerank=settings,collection_name='rerank_evaluation',
        persist_directory=str(output/'chroma'),md5_hex_store=str(output/'unused.md5'))
    service=VectorStoreService(embedding=FrozenVectors(embedding,values),config=config,reranker=reranker)
    service.vector_store.add_documents([Document(page_content=row['text'],metadata=row['metadata']) for row in chunks],ids=[row['id'] for row in chunks])
    service._get_bm25_retriever()
    records={'original_rrf':[],'wide_rrf':[],'rerank':[]}
    stopped=False
    try:
        for index,case in enumerate(cases):
            if index>=protocol['max_rerank_calls']:
                stopped=True
                break
            # 相同查询向量复用；两个RRF对照不调用排序API，避免污染方法定义。
            began=time.perf_counter()
            channels=service._retrieve_channels(case['query'],20)
            for arm,window in (('original_rrf',3),('wide_rrf',20)):
                docs=service._rrf_fusion([docs[:window] for docs in channels],top_n=3)
                row=score(case,[doc.metadata['eval_id'] for doc in docs])
                row.update(returned_texts=[doc.page_content for doc in docs],search_kernel_seconds=time.perf_counter()-began)
                records[arm].append(row)
            trace={}
            began=time.perf_counter()
            with usage_scope(ledger,'rerank_eval/text_rerank'):
                docs=service.hybrid_search(case['query'],trace=trace)
            row=score(case,[doc.metadata['eval_id'] for doc in docs])
            row.update(returned_texts=[doc.page_content for doc in docs],trace=trace,search_kernel_seconds=time.perf_counter()-began)
            records['rerank'].append(row)
            write_json(output/'records.json',records)
            write_json(output/'usage.json',ledger.report())
            print(f'Rerank {args.phase}: {index+1}/{len(cases)} [{trace.get("ranking")}]',flush=True)
            if trace.get('ranking')!='rerank':
                stopped=True
                break
            tokens=sum(event['input_tokens'] or 0 for event in ledger.report()['events'] if event['kind']=='rerank')
            if tokens>protocol['max_reported_rerank_input_tokens']:
                stopped=True
                break
    finally:
        reranker.close()
    scores={arm:report_group(rows) for arm,rows in records.items()}
    complete=not stopped and all(len(rows)==len(cases) and not any(row['error'] for row in rows) for rows in records.values())
    original,new=scores['original_rrf'],scores['rerank']
    acceptance=(complete and new['hit_at3']>=original['hit_at3'] and new['evidence_recall_at3']>=original['evidence_recall_at3']
                and (new['hit_at3']>original['hit_at3'] or new['evidence_recall_at3']>original['evidence_recall_at3']))
    summary={'phase':args.phase,'comparison_complete':complete,'development_acceptance':acceptance,
        'expected_cases':len(cases),'scores':scores,'usage':ledger.report(),'protocol':protocol,
        'source_fingerprints_verified':protected_sources()==protocol['source_fingerprints'],
        'holdout_unchanged':sha(holdout/'cases.json')==freeze['cases_sha256'],
        'limits':['开发阶段旧题已分析，非新题成绩。新题阶段80题在调参前冻结，只运行一次。',
                  '只做检索，不测最终回答/自动拒答；重排分数是请求内相对相关性，不是答案正确概率。',
                  '检索耗时包含真实排序HTTP但不含缓存复用的查询Embedding，亦不含回答模型。参考价格未知，实际账单未知。']}
    write_json(output/'summary.json',summary)
    print(json.dumps({'comparison_complete':complete,'development_acceptance':acceptance,
        'scores':{key:{name:row[name] for name in ('hit_at3','evidence_recall_at3','precision_at3','mrr_at3','complete_evidence_rate','search_kernel_p95_ms')} for key,row in scores.items()}},ensure_ascii=False,indent=2))
    return 0 if complete and summary['source_fingerprints_verified'] and summary['holdout_unchanged'] else 1


if __name__=='__main__':
    raise SystemExit(main())
