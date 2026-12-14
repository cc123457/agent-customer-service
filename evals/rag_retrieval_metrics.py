"""产品知识库检索计分：区分至少命中、必要证据覆盖、返回精确率和无答案候选。"""
import statistics


def score(case, ranked_ids, k=3, error=None):
    """对一个问题计分；等价chunk同属一组，异常算未命中，无答案题不混入召回分母。"""
    ranked = list(dict.fromkeys(ranked_ids))[:k] if not error else []
    groups = [set(row["chunk_ids"]) for row in case["evidence_groups"]]
    relevant = set().union(*groups) if groups else set()
    hits = [identity in relevant for identity in ranked]
    covered = sum(bool(group.intersection(ranked)) for group in groups)
    first = next((index for index, hit in enumerate(hits, 1) if hit), None)
    return {"id": case["id"], "topic": case["topic"], "split": case["split"], "category": case["category"],
        "answerable": case["answerable"], "ranked_ids": ranked, "error": error,
        "hit": bool(first), "evidence_recall": covered / len(groups) if groups else None,
        "complete_evidence": bool(groups) and covered == len(groups),
        "precision_at3": sum(hits) / k if groups else None,
        "reciprocal_rank": 1 / first if first else 0,
        "returned_on_negative": not groups and bool(ranked), "covered_groups": covered, "required_groups": len(groups)}


def aggregate(records):
    """保留所有正例和异常分母；正例求逐题宏平均，负例和类别单列，不伪造空样本分数。"""
    positive = [row for row in records if row["answerable"]]
    negative = [row for row in records if not row["answerable"]]
    return {"cases": len(records), "answerable": len(positive), "unanswerable": len(negative),
        "errors": sum(bool(row["error"]) for row in records),
        "hit_count": sum(row["hit"] for row in positive),
        "hit_at3": statistics.mean(row["hit"] for row in positive) if positive else None,
        "evidence_recall_at3": statistics.mean(row["evidence_recall"] for row in positive) if positive else None,
        "precision_at3": statistics.mean(row["precision_at3"] for row in positive) if positive else None,
        "mrr_at3": statistics.mean(row["reciprocal_rank"] for row in positive) if positive else None,
        "complete_evidence_count": sum(row["complete_evidence"] for row in positive),
        "complete_evidence_rate": statistics.mean(row["complete_evidence"] for row in positive) if positive else None,
        "negative_nonempty_count": sum(row["returned_on_negative"] for row in negative),
        "negative_nonempty_rate": statistics.mean(row["returned_on_negative"] for row in negative) if negative else None}


def select_depth(results):
    """只用调试集选候选深度；覆盖、完整证据、精确率、排序依次比较，同分选更小深度。"""
    return max(results, key=lambda depth: (results[depth]["evidence_recall_at3"],
        results[depth]["complete_evidence_rate"], results[depth]["precision_at3"], results[depth]["mrr_at3"], -depth))
