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
