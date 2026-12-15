"""The examples in the documentation pages and in the docstrings run as
doctests (design record, section 9.5), so they cannot go stale."""

import doctest
import inspect
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = sorted(p for p in DOCS.rglob("*.md") if ">>>" in p.read_text(encoding="utf-8"))
FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_doc_page(page):
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    result = doctest.testfile(str(page), module_relative=False, optionflags=FLAGS,
                              verbose=False, report=True)
    assert result.failed == 0, f"{result.failed} example(s) failed in {page.name}"


def test_docstring_examples():
    import fastchaid._estimators
    import fastchaid.ensemble._base
    failed = 0
    for module in (fastchaid._estimators, fastchaid.ensemble._base):
        failed += doctest.testmod(module, optionflags=FLAGS, report=True).failed
    assert failed == 0


def test_every_parameter_is_documented():
    import fastchaid
    import fastchaid.ensemble as fce
    for cls in (fastchaid.CHAIDClassifier, fastchaid.CHAIDRegressor, fce.CHAIDClassifier,
                fce.CHAIDRegressor):
        doc = inspect.cleandoc(cls.__doc__)
        for name in cls().get_params():
            assert f"\n{name} : " in doc, f"{cls.__name__}: {name} is not documented"
        assert "Examples\n--------" in doc
