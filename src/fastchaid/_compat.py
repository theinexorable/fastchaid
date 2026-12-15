"""The only module that detects the optional packages pandas and scikit-learn
(design record, section 9.2, import rule 7)."""

try:  # pragma: no cover - depends on the environment
    import pandas as pd

    HAS_PANDAS = True
except ImportError:  # pragma: no cover
    pd = None
    HAS_PANDAS = False

try:  # pragma: no cover
    from sklearn.exceptions import NotFittedError as _SkNotFitted

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    _SkNotFitted = None
    HAS_SKLEARN = False


_bases = (ValueError, AttributeError) if _SkNotFitted is None else (_SkNotFitted,)


class NotFittedError(*_bases):
    """Raised when a fitted attribute or method is used before ``fit``.

    When scikit-learn is installed this is a subclass of its NotFittedError,
    so scikit-learn's own checks recognise it.
    """


def is_dataframe(obj):
    return HAS_PANDAS and isinstance(obj, pd.DataFrame)


def is_series(obj):
    return HAS_PANDAS and isinstance(obj, pd.Series)


def is_pandas(obj):
    return is_dataframe(obj) or is_series(obj)
