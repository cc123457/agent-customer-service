"""只对已有检索结果做证据标签勘误回算；不重跑模型、不改预测、不重新选候选深度。"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    """记录原始文件字节指纹，回算后再次检查，防止覆盖首轮或修改检索输出。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rescore(original_dataset, corrected_dataset, original_records):
    """仅允许同题同划分增加经复核的等价证据；删题、改问题或移除原证据均报错。"""
    from evals.rag_retrieval_metrics import score, aggregate
    before = {row['id']: row for row in original_dataset['cases']}
    after = {row['id']: row for row in corrected_dataset['cases']}
    assert before.keys() == after.keys(), '不能增加或删除验收题'
    corrections = []
    for identity, case in after.items():
        old = before[identity]
        assert all(case[key] == old[key] for key in ('id', 'topic', 'category', 'split', 'query', 'answerable')), '不能改写提问或划分'
        assert len(case['evidence_groups']) == len(old['evidence_groups']), '不能更改必要事实数量'
        for index, (group, previous) in enumerate(zip(case['evidence_groups'], old['evidence_groups'])):
            assert group['source'] == previous['source'] and group['quote'] == previous['quote'], '不能更改标准答案的原文锚点'
            assert set(previous['chunk_ids']).issubset(group['chunk_ids']), '不能移除已有证据'
            added = sorted(set(group['chunk_ids']) - set(previous['chunk_ids']))
            if added:
                corrections.append({'id': identity, 'topic': case['topic'], 'group': index, 'added_chunk_ids': added})
    results = {}
    for mode, rows in original_records.items():
        results[mode] = []
        for row in rows:
            updated = deepcopy(row)
            updated.update(score(after[row['id']], row['ranked_ids'], error=row['error']))
            results[mode].append(updated)
    return {'records': results, 'scores': {mode: aggregate(rows) for mode, rows in results.items()},
            'corrections': corrections, 'scope': '原冻结输出的标签勘误回算，非新增独立验收或重新调参；当前助手复核，非独立人评。'}


def main(argv=None):
    """读取两版标注与首轮records，在新目录保存回算；原始结果指纹必须保持不变。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-dataset', required=True)
    parser.add_argument('--corrected-dataset', required=True)
    parser.add_argument('--records', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    inputs = [args.original_dataset, args.corrected_dataset, args.records]
    hashes = {path: digest(path) for path in inputs}
    values = [json.loads(Path(path).read_text(encoding='utf-8')) for path in inputs]
    value = rescore(*values)
    value['input_sha256'] = hashes
    (output / 'reviewed-results.json').write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    assert all(digest(path) == expected for path, expected in hashes.items()), '首轮输入被修改'
    print(json.dumps(value['scores'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
