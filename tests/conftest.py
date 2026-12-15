"""Shared pytest set-up.

Benchmarks (``tests/test_bench_*.py``, marked ``@pytest.mark.benchmark``) take
minutes on large data, so a plain ``pytest`` run skips them; ``pytest
--benchmark`` runs them too (design record, section 9.4).
"""

import pytest

# Lets tests run pytest on small example files (used to test the --benchmark flag).
pytest_plugins = ["pytester"]


def pytest_addoption(parser):
    parser.addoption(
        "--benchmark",
        action="store_true",
        default=False,
        help="also run the benchmarks (tests marked 'benchmark')",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--benchmark"):
        return
    skip = pytest.mark.skip(reason="benchmark: run with --benchmark")
    for item in items:
        if "benchmark" in item.keywords:
            item.add_marker(skip)


# ---------------------------------------------------------------------------
# Benchmark helpers (standard library timing; section 9.4)

import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

RESULTS = Path(__file__).parent / ".benchmarks" / "results.jsonl"


def bench_sizes(default=(5_000, 50_000, 400_000)):
    """Training sizes, overridable with FASTCHAID_BENCH_SIZES=5000,50000."""
    text = os.environ.get("FASTCHAID_BENCH_SIZES")
    return tuple(int(v) for v in text.split(",")) if text else default


def best_time(fn, repeat=3):
    """(best wall time in seconds, last result)."""
    best, result = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    return best, result


def record(**row):
    """Appends one result row (with machine facts) to tests/.benchmarks/results.jsonl
    and prints it."""
    import fastchaid
    row = {"benchmark": row.pop("benchmark"), **row,
           "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
           "python": platform.python_version(), "fastchaid": fastchaid.__version__,
           "time": time.strftime("%Y-%m-%d %H:%M")}
    RESULTS.parent.mkdir(exist_ok=True)
    with RESULTS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))
    return row


@pytest.fixture(scope="session")
def loans():
    import bench_data
    return bench_data.make_loans()
