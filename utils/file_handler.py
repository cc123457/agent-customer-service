import os
import hashlib
from utils.logger_handler import logger
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader


def get_file_md5_hex(filepath: str):     # 获取文件的md5的十六进制字符串
    """计算整份文件的内容MD5；无法读取时返回None，调用方不得把None登记为成功。"""
    if not os.path.exists(filepath):
        logger.error(f"[md5计算]文件{filepath}不存在")
        return

    if not os.path.isfile(filepath):
        logger.error(f"[md5计算]路径{filepath}不是文件")
        return

    md5_obj = hashlib.md5()

    chunk_size = 4096       # 4KB分片，避免文件过大爆内存
    try:
        with open(filepath, "rb") as f:     # 必须二进制读取
            while chunk := f.read(chunk_size):
                md5_obj.update(chunk)

            """
            chunk = f.read(chunk_size)
            while chunk:
                
                md5_obj.update(chunk)
                chunk = f.read(chunk_size)
            """
            md5_hex = md5_obj.hexdigest()
            return md5_hex
    except Exception as e:
        logger.error(f"计算文件{filepath}md5失败，{str(e)}")
        return None


def listdir_with_allowed_type(path: str, allowed_types: tuple[str]):        # 返回文件夹内的文件列表（允许的文件后缀）
    """枚举目录第一层允许的文件，后缀忽略大小写；目录不存在时明确抛错。"""
    files = []

    if not os.path.isdir(path):
        logger.error(f"[listdir_with_allowed_type]{path}不是文件夹")
        raise NotADirectoryError(path)

    for f in os.listdir(path):
        if f.lower().endswith(tuple(suffix.lower() for suffix in allowed_types)) and os.path.isfile(os.path.join(path, f)):
            files.append(os.path.join(path, f))

    return tuple(files)


def pdf_loader(filepath: str, passwd=None, *, options=None) -> list[Document]:
    """共用PDF解析入口：文字层优先，必要时OCR；整文件失败抛异常，不返回半份成功结果。"""
    from utils.pdf_parser import options_from_config, parse_pdf
    if options is None:
        from utils.config_handler import chroma_conf
        options = options_from_config(chroma_conf)
    return parse_pdf(filepath, password=passwd, options=options).documents


def txt_loader(filepath: str) -> list[Document]:
    """读取UTF-8文本并保留来源信息；不切分、不向量化，读取失败向上传播。"""
    return TextLoader(filepath, encoding="utf-8").load()
