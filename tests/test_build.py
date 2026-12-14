"""Build step 0: the package installs, reports its version and its compiled part works."""

import sys
import sysconfig
import tomllib
from pathlib import Path

import pytest

import fastchaid
from fastchaid._native import _entry

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    with open(ROOT / "pyproject.toml", "rb") as f:
        declared = tomllib.load(f)["project"]["version"]
    assert fastchaid.__version__ == declared


def test_compiled_module_is_compiled():
    info = _entry.build_info()
    assert info["compiled"] is True


def test_compiled_module_is_an_extension():
    # A compiled extension (.so on Linux / macOS, .pyd on Windows), not a .py file.
    assert Path(_entry.__file__).suffix in {".so", ".pyd"}


@pytest.mark.skipif(
    not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="not a free-threaded Python"
)
def test_free_threaded_python_keeps_the_gil_off():
    # On a free-threaded build, importing a compiled module that is not declared
    # freethreading_compatible switches the GIL back on (design record, section 7).
    assert not sys._is_gil_enabled()


BENCH_TEST = """
import pytest

@pytest.mark.benchmark
def test_slow():
    pass

def test_fast():
    pass
"""


def test_benchmarks_skipped_by_default(pytester):
    pytester.makeconftest((ROOT / "tests" / "conftest.py").read_text(encoding="utf-8"))
    pytester.makeini("[pytest]\nmarkers =\n    benchmark: speed measurements\n")
    pytester.makepyfile(test_bench_example=BENCH_TEST)
    pytester.runpytest().assert_outcomes(passed=1, skipped=1)
    pytester.runpytest("--benchmark").assert_outcomes(passed=2)
