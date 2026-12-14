"""基准工具口径回归：真实种子库、失败分母及源码变化必须可追溯。"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from db.memory_repository import MemoryRepository
from db.memory_schema import conversations, messages, turns
from sqlalchemy import select, func


@pytest.fixture
def benchmark():
    """只导入标准库构成的基准工具，不启动服务器或外部模型。"""
    path = Path(__file__).resolve().parents[1] / "scripts/benchmark_chat_backend.py"
    spec = importlib.util.spec_from_file_location("chat_benchmark_test_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_users_with_ambiguous_numeric_suffix_do_not_collide(benchmark, tmp_path):
    """用户1第10轮与用户11第0轮不能生成相同ID，完整历史各归本人。"""
    repo = MemoryRepository("sqlite:///" + (tmp_path / "seed.db").as_posix())
    repo.initialize()
    benchmark.seed(repo, ["bench_1", "bench_11"], 20)
    with repo.engine.connect() as connection:
        assert connection.execute(select(func.count()).select_from(turns)).scalar_one() == 40
        assert connection.execute(select(func.count()).select_from(messages)).scalar_one() == 80
        assert connection.execute(select(func.count()).select_from(conversations)).scalar_one() == 2
    repo.engine.dispose()


def test_empty_latency_has_no_fake_zero_and_nearest_rank_is_defined(benchmark):
    """没有响应时不能伪造零P95；最近秩定义在小样本上可复现。"""
    assert benchmark.percentile([], .95) is None
    assert benchmark.percentile([1, 2, 3, 4], .95) == 4


def test_aggregate_preserves_failures_and_trial_median(benchmark, tmp_path):
    """失败不从分母移除，P95按各轮中位数统计且字段明确，不冒称合并样本P95。"""
    source = tmp_path / "source"
    (source / "services").mkdir(parents=True)
    (source / "services/example.py").write_text("value=1\n", encoding="utf-8")
    protocol = {"scenarios": ["normal"], "concurrency": [10],
        "sources": {"before": str(source), "current": str(source)},
        "fingerprints": {"before": benchmark.fingerprints(source), "current": benchmark.fingerprints(source)},
        "evaluator_sha256": hashlib.sha256(Path(benchmark.__file__).read_bytes()).hexdigest()}
    for index, p95 in enumerate([1, 9, 2]):
        row = {"arm": "current", "scenario": "normal", "concurrency": 10, "requests": 10, "success": 9,
            "p95_seconds": p95, "rps_including_between_wave_checks": 5, "summary_calls": 0,
            "peak_inflight_http_requests": 10, "summary_input_estimated_units": 0, "reply_input_estimated_units": 40,
            "injected_timeout_requests": 0, "failed_requests_with_injected_summary_timeout": 0,
            "committed_message_counts_at_timeout": [], "repeated_message_labels_after_timeout": 0,
            "archival_complete": True, "active_sql_leases": 0, "active_redis_leases": 0}
        benchmark.write_json(tmp_path / f"runs/r{index}/summary.json", row)
    result = benchmark.aggregate(tmp_path, protocol)
    assert result["groups"][0]["requests"] == 30
    assert result["groups"][0]["success"] == 27
    assert result["groups"][0]["failure_rate"] == pytest.approx(.1)
    assert result["groups"][0]["median_trial_p95_seconds"] == 2
    assert result["all_source_fingerprints_verified"]
    (source / "services/example.py").write_text("value=2\n", encoding="utf-8")
    assert not benchmark.aggregate(tmp_path, protocol)["all_source_fingerprints_verified"]


def test_existing_output_is_not_overwritten(benchmark, tmp_path):
    """重复指定正式结果目录时拒绝覆盖，保证首次失败或较差结果不会被静默替换。"""
    from types import SimpleNamespace
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("first result", encoding="utf-8")
    with pytest.raises(FileExistsError):
        benchmark.run(SimpleNamespace(output=str(output)))
    assert sentinel.read_text(encoding="utf-8") == "first result"


def test_benchmark_accounts_use_isolated_real_status_query(benchmark, tmp_path, monkeypatch):
    """新增鉴权后基准显式创建真实账号，不借用正式用户表，也不绕过状态SQL。"""
    import db.repository as account_module
    original = account_module.DB_PATH
    monkeypatch.setattr(account_module, "DB_PATH", original)
    database = benchmark.prepare_accounts(tmp_path, ["bench_1", "bench_2"])
    repository = account_module.RecordRepository()
    assert database.parent == tmp_path
    assert repository.get_user_status("bench_1") == "active"
    assert repository.get_user_status("unknown") is None
    with pytest.raises(FileExistsError):
        benchmark.prepare_accounts(tmp_path, ["bench_3"])
