"""仅清理已有Chroma集合的客户端；删除隐私数据不依赖模型密钥、额度或检索开关。"""
from pathlib import Path
from threading import Lock


class IndexCleanup:
    """生命周期服务使用，不创建向量集合，不生成向量；对象按进程缓存复用。"""

    def __init__(self, directory, prefix, partition=None):
        """只保存服务端目录与集合前缀，真正有删除任务且目录存在时才打开客户端。"""
        self.directory, self.prefix, self.partition = Path(directory), prefix, partition
        self.client = None
        self._init_lock = Lock()

    def remove_ids(self, user_id, identities):
        """跨旧模型集合按身份和记录ID清理；历史集合额外限制数据库分区。"""
        if not identities or not self.directory.exists():
            return
        if self.client is None:
            with self._init_lock:
                if self.client is None:
                    import chromadb
                    self.client = chromadb.PersistentClient(path=str(self.directory))
        for collection in self.client.list_collections():
            if not collection.name.startswith(self.prefix):
                continue
            target = self.client.get_collection(collection.name, embedding_function=None)
            if self.partition is not None:
                target.delete(where={"$and": [{"partition": self.partition}, {"user_id": user_id},
                                              {"turn_id": {"$in": list(identities)}}]})
            else:
                target.delete(ids=list(identities), where={"user_id": user_id})

    def close(self):
        """维护命令/服务退出时可释放客户端；未使用时没有句柄可关闭。"""
        if self.client is not None:
            self.client.close()
            self.client = None
