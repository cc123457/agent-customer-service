"""补充10道跨片段组合诊断：复用已验证文档向量，只向量化新问题，不混入原80题验收。"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_rag_retrieval import FrozenVectors, evaluate_cases, fingerprints, report_group, sha, write_json


def build_cases(dataset):
    """组合已有原文中的不同知识点，要求不存在单个chunk能同时覆盖全部事实；不按检索成绩选题。"""
    topics = {row['topic']: row for row in dataset['cases'] if row['answerable']}
    specifications = [
        ('filter_grade','child_lock','家里有人对灰尘过敏，还有会乱按按钮的孩子，滤网等级和防误触功能分别应该关注什么？'),
        ('under_bed','detergent_ratio','床底只有8厘米，选购资料建议机器高度多少以内？第一次加专用清洁液时，兑水比例又是多少？'),
        ('warranty_advice','empty_water','选购指南推荐整机和核心部件至少保修几年？支持缺水检测的机器没水后，还会继续扫地吗？'),
        ('dtof','timer','dToF导航的英文全称是什么？另外，在APP里怎样设置清扫时间、区域和频次？'),
        ('dust_bag_volume','wood_water','想少换集尘袋，选购指南建议袋子至少多少升？家里木地板拖地出水量选哪档？'),
        ('brush_types','bumper','资料比较滚刷和胶刷时说哪种容易缠毛？碰撞传感器报警时，防撞条回弹又该怎么检查？'),
        ('charge_contacts','room_params','充电触点接触不好要怎样清理？不同房间的吸力、出水量和清洁次数又在哪里分别设置？'),
        ('map_reflection','replace_power','房间镜子让地图乱了，反光物怎么处理？更换配件前，电源和型号分别要检查什么？'),
        ('pet_soil','silicone','机器沾到宠物粪便，先后用什么清理？平时密封圈和防撞条等硅胶配件多久用什么擦？'),
        ('lost_map','multi_floor','机器人重启后丢失地图该重新做什么？复式户型选购时建议至少保存几张地图？'),
    ]
    cases = []
    for index, (first, second, query) in enumerate(specifications):
        groups = deepcopy(topics[first]['evidence_groups'] + topics[second]['evidence_groups'])
        assert not set.intersection(*(set(group['chunk_ids']) for group in groups)), '组合题不能由同一片段包办'
        cases.append({'id': f'multi-{index:02d}', 'topic': first + '+' + second, 'category': '跨片段组合',
                      'split': 'diagnostic', 'query': query, 'answerable': True, 'evidence_groups': groups})
    return cases


def main(argv=None):
    """核对旧模型和向量文件后冻结10题，真实调用一次Embedding批次；API失败停止并保存已知用量。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--previous-run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--env-file', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    previous = Path(args.previous_run).resolve()
    dataset = json.loads(Path(args.dataset).read_text(encoding='utf-8'))
    old = json.loads((previous / 'summary.json').read_text(encoding='utf-8'))
    assert old['comparison_complete'] and old['all_source_fingerprints_verified'] and old['dataset_unchanged']
    cases = build_cases(dataset)
    write_json(output / 'cases.json', cases)
    protocol = {'model': old['protocol']['model'], 'dimensions': old['protocol']['dimensions'],
        'vectors_sha256': sha(previous / 'vectors.json'), 'cases_sha256': sha(output / 'cases.json'),
        'sources': dataset['sources'], 'fingerprints': fingerprints(), 'script_sha256': sha(__file__),
        'modes': ['bm25_3','vector_3','hybrid_3','hybrid_20'],
        'scope': '首轮验收后补的10题组合诊断；已有事实重新组合，非新增独立盲测，不合并原80题，不据此修改参数。'}
    write_json(output / 'protocol.json', protocol)
    from dotenv import load_dotenv
    load_dotenv(args.env_file, override=True)
    from langchain_openai import OpenAIEmbeddings
    from model.usage import MeteredEmbeddingClient, UsageLedger, usage_scope
    from rag.vector_store import VectorStoreService
    embedding = OpenAIEmbeddings(model=protocol['model'], dimensions=protocol['dimensions'],
        api_key=os.getenv('DASHSCOPE_API_KEY'), base_url=os.getenv('DASHSCOPE_BASE_URL'),
        check_embedding_ctx_length=False, chunk_size=10, max_retries=0, request_timeout=25)
    embedding.client = MeteredEmbeddingClient(embedding.client, embedding.model)
    ledger = UsageLedger()
    try:
        with usage_scope(ledger, 'product_rag/multi_evidence_queries'):
            vectors = embedding.embed_documents([case['query'] for case in cases])
    except Exception as error:
        write_json(output / 'summary.json', {'status': 'blocked', 'error_type': type(error).__name__, 'usage': ledger.report()})
        return 1
    values = json.loads((previous / 'vectors.json').read_text(encoding='utf-8'))
    values.update({case['query']: vector for case, vector in zip(cases, vectors, strict=True)})
    config = dict(dataset['chunk_config'])
    config.update(collection_name='product_rag_evaluation', persist_directory=str(previous / 'chroma'), md5_hex_store=str(output / 'unused.md5'))
    config['rerank'] = {'enabled': False}  # 历史诊断口径固定为RRF，重排效果由独立新入口测量。
    service = VectorStoreService(embedding=FrozenVectors(embedding, values), config=config)
    service._get_bm25_retriever()
    results = {f'{mode}_{depth}': evaluate_cases(service, cases, depth, mode)
               for mode, depth in [('bm25',3),('vector',3),('hybrid',3),('hybrid',20)]}
    write_json(output / 'records.json', results)
    summary = {'protocol': protocol, 'scores': {mode: report_group(rows) for mode, rows in results.items()},
        'usage': ledger.report(), 'fingerprints_verified': protocol['fingerprints'] == fingerprints(),
        'original_vectors_unchanged': protocol['vectors_sha256'] == sha(previous / 'vectors.json')}
    write_json(output / 'summary.json', summary)
    print(json.dumps({mode: {key: row[key] for key in ('hit_at3','evidence_recall_at3','complete_evidence_rate')} for mode,row in summary['scores'].items()}, ensure_ascii=False, indent=2))
    return 0 if summary['fingerprints_verified'] and summary['original_vectors_unchanged'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
