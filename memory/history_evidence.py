"""历史命中位置与预算内原文节选；所有位置均指SQL复核后的规范文本字符下标。"""
import re

from memory.batch_summary import prefix_within_budget
from memory.budget import estimate_tokens


def turn_text(turn):
    """索引、关键词定位和节选共用同一种拼接格式，防止三处下标含义不同。"""
    return "\n".join(row["role"] + ": " + row["content"] for row in turn["messages"])


def merge_spans(spans, length):
    """裁掉越界位置，合并重叠/相邻范围；输入不可信或正文变化时不能盲目切片。"""
    valid = sorted((max(0, int(start)), min(length, int(end))) for start, end in spans
                   if 0 <= start < end and start < length)
    merged = []
    for start, end in valid:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def lexical_spans(text, terms):
    """定位查询词并优先保留稀有词附近；避免重复的“设备”等泛词占满节选预算。"""
    spans = {}
    for term in dict.fromkeys(terms):
        if term:
            hits = list(re.finditer(re.escape(term), text, re.IGNORECASE))
            for hit in hits:
                # 这里只为选择原文窗口排序，不改BM25/RRF分数，也不生成任何新事实。
                key = (hit.start(), hit.end())
                spans[key] = spans.get(key, 0) + min(len(term), 12) / len(hits)
    return sorted(spans, key=lambda span: (-spans[span], span[0]))


def evidence_by_role(turn):
    """将整轮全局位置换为各消息内位置；旧指纹失配时重新定位关键词，拒用陈旧向量位置。"""
    from memory.history_index import turn_fingerprint
    text = turn_text(turn)
    # 关键词范围通常比向量块更精确，优先放入；正文被更正遮蔽后也可重新计算。
    precise = lexical_spans(text, turn.get("evidence_terms", ()))
    coarse = turn.get("evidence_spans", ()) if turn.get("evidence_fingerprint") == turn_fingerprint(turn) else ()
    result, offset = {}, 0
    for row in turn["messages"]:
        begin = offset + len(row["role"]) + 2
        end = begin + len(row["content"])
        result[row["role"]] = [(max(start, begin) - begin, min(stop, end) - begin)
                               for start, stop in [*precise, *coarse] if start < end and stop > begin]
        offset = end + 1
    return result


def excerpt(text, spans, budget):
    """在字节预算内选取命中附近原文，多处窗口合并；没有位置时才保留开头。"""
    if estimate_tokens(text) <= budget:
        return text
    if budget < 8:
        return ""
    if not spans:
        return prefix_within_budget(text, budget)
    selected, used = [], 0
    # 一处通常保留前后各约40字；宽向量块取中心，关键词小范围则完整保留。
    for start, end in spans:
        center = (start + end) // 2
        width = min(96, max(8, budget // 6))
        # 能放下整个命中块时优先完整保留，不能无条件只截取块的中心。
        window = ((start, end) if end - start > 96 and estimate_tokens(text[start:end]) <= budget
                  else (max(0, center - width), min(len(text), center + width)))
        proposed = merge_spans([*selected, window], len(text))
        body = "…".join(text[left:right] for left, right in proposed)
        if estimate_tokens(body) <= budget:
            selected, used = proposed, estimate_tokens(body)
        elif not selected:
            # 缩窗而不直接截窗口开头，确保靠近命中中心的内容仍然可见。
            for radius in range(width - 1, 0, -1):
                candidate = (max(0, center - radius), min(len(text), center + radius))
                if estimate_tokens(text[candidate[0]:candidate[1]]) <= budget:
                    selected = [candidate]
                    break
        if used >= budget - 12:
            break
    return "…".join(text[left:right] for left, right in selected)
