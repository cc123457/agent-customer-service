"""离线重建知识库：默认只预览；显式apply后验证整库，成功才生成ready.json，不切换服务配置。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.chunking import ingestion_profile
from rag.ingestion import prepare_file
from utils.config_handler import chroma_conf
from utils.file_handler import listdir_with_allowed_type
from utils.path_tool import get_abs_path


def write_json(path, value):
    """原子保存验收材料；写盘失败上抛，不能把未验收索引当成成功。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def validate_index(service, prepared):
    """核对整库ID/正文/元数据和清单，返回验收摘要；缺片段、多旧片段或不一致均报错。"""
    expected = {identity: doc for item in prepared for identity, doc in zip(item.ids, item.chunks)}
    data = service.vector_store.get(include=['documents', 'metadatas'])
    if set(data['ids']) != set(expected):
        raise ValueError('整库片段ID不匹配，可能有未完成写入或旧资料；禁止切换')
    for identity, text, metadata in zip(data['ids'], data['documents'], data['metadatas']):
        doc = expected[identity]
        if text != doc.page_content or metadata != doc.metadata:
            raise ValueError('库内正文/来源与准备结果不一致；禁止切换')
    completed = set(Path(service.md5_store).read_text(encoding='utf-8').splitlines())
    if completed != {item.file_hash for item in prepared}:
        raise ValueError('MD5清单不是当前整库成功集合；禁止切换')
    # BM25必须与新集合绑定，不能继续用旧进程的缓存。
    keyword = service._get_bm25_retriever()
    if keyword is None or len(keyword.docs) != len(expected):
        raise ValueError('BM25文档数量不符；禁止切换')
    return {'files': len(prepared), 'chunks': len(expected), 'bm25_documents': len(keyword.docs),
            'collection': service.vector_store._collection.name, 'embedding_space': service.space,
            'ingestion_profile': ingestion_profile(service.config), 'md5_store': service.md5_store}


def rebuild(config, files, *, apply=False, embedding=None):
    """准备全部资料后才写独立目标索引，返回完整报告；任一文件失败不生成ready，保留旧库。

    输入可注入同空间缓存Embedding用于离线迁移；普通CLI默认真实配置客户端。
    此函数不修改config/chroma.yml、不删除任何集合；已有不相容目标必须换目录重建。
    """
    prepared = [prepare_file(path, config) for path in files]
    if not prepared or any(not item.chunks for item in prepared):
        raise ValueError('没有完整可入库资料，禁止构建空索引')
    profile = ingestion_profile(config)
    paths = [str(Path(path).resolve()) for path in files]
    if len(set(paths)) != len(paths):
        raise ValueError('同一个文件重复出现在重建清单')
    report = {'applied': apply, 'ready': False, 'ingestion_profile': profile,
              'records': [item.report for item in prepared],
              'sources': {str(Path(path).resolve()): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in files}}
    if not apply:
        return report
    from rag.vector_store import VectorStoreService
    service = VectorStoreService(embedding=embedding, config=config)
    expected = {identity for item in prepared for identity in item.ids}
    existing = set(service.vector_store.get()['ids'])
    # 允许同版本未完成写入后重试；拒绝把不属于本次清单的旧块留在目标库。
    if not existing.issubset(expected):
        raise ValueError('目标集合含本次清单外片段，请使用新的独立目录，旧库保持原样')
    ready_path = Path(get_abs_path(config['persist_directory'])) / 'ready.json'
    if ready_path.exists():
        ready_path.unlink()  # 本次验收完成前不能沿用旧的ready标记；不删除数据。
    outcomes = service.load_document(files)
    report['outcomes'] = outcomes
    if any(row['status'] not in {'indexed', 'skipped'} for row in outcomes):
        raise RuntimeError('有文件入库失败，未生成ready，不得切换配置')
    report['verification'] = validate_index(service, prepared)
    if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in report['sources'].items()):
        raise ValueError('构建期间原资料改变，未生成ready')
    report['ready'] = True
    write_json(ready_path, {'ready': True, 'sources': report['sources'], **report['verification']})
    return report


def main(argv=None):
    """默认预览，可显式指定独立目录apply；模型费用来自实际入库，不自动切换运行中的服务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='*', help='省略时使用data目录中的PDF/TXT')
    parser.add_argument('--apply', action='store_true', help='确认离线构建并验证索引；不修改配置')
    parser.add_argument('--persist-directory', help='候选目录；省略使用配置目录，运行服务应先停机维护')
    parser.add_argument('--output', help='完整解析与验收JSON报告')
    args = parser.parse_args(argv)
    config = dict(chroma_conf)
    if args.persist_directory:
        target = Path(args.persist_directory).resolve()
        config.update(persist_directory=str(target), md5_hex_store=str(target/'files.md5'))
    files = args.files or sorted(listdir_with_allowed_type(get_abs_path(config['data_path']),
                                                          tuple(config['allow_knowledge_file_type'])))
    report = rebuild(config, files, apply=args.apply)
    if args.output:
        write_json(args.output, report)
    print(json.dumps({'applied': args.apply, 'ready': report['ready'], 'files': len(files),
                      'chunks': sum(row['chunks'] for row in report['records']), 'report': args.output}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
