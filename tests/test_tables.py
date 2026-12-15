"""Build step 3: summary tables over a node's rows, and in-place regrouping."""

import numpy as np
import pytest

from fastchaid._native import _tables as t

CHUNK = t.FC_CHUNK_SIZE


def data(seed, n=5000, K=7, J=4):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, K, size=n).astype(np.uint16)
    y = rng.integers(0, J, size=n).astype(np.int32)
    f = rng.integers(1, 5, size=n).astype(float)
    cw = rng.uniform(0.1, 3.0, size=n)
    yv = rng.normal(10.0, 3.0, size=n)
    rows = rng.permutation(n).astype(np.intp)
    return x, y, f, cw, yv, rows


def counts(x, y, f, cw, rows, K, J, chunk=CHUNK, start=0, end=None, with_w=True):
    end = len(rows) if end is None else end
    n = np.zeros((K, J)); w = np.zeros((K, J)); tmp = np.zeros((2 * K, J))
    t._test_count_table(x, y, f, cw, rows, start, end, n, w, tmp, chunk, with_w)
    return n, w


def reference_counts(x, y, f, cw, rows, K, J):
    n = np.zeros((K, J)); w = np.zeros((K, J))
    fr = np.ones(len(x)) if f is None else f
    cr = np.ones(len(x)) if cw is None else cw
    np.add.at(n, (x[rows], y[rows]), fr[rows])
    np.add.at(w, (x[rows], y[rows]), (cr * fr)[rows])
    return n, w


@pytest.mark.parametrize("seed", range(5))
def test_counts_match_numpy(seed):
    x, y, f, cw, _, rows = data(seed)
    n, w = counts(x, y, f, cw, rows, 7, 4, chunk=512)
    rn, rw = reference_counts(x, y, f, cw, rows, 7, 4)
    np.testing.assert_array_equal(n, rn)                  # whole-number weights: exact
    np.testing.assert_allclose(w, rw, rtol=1e-13)


def test_counts_without_weights_and_without_w_table():
    x, y, _, _, _, rows = data(1)
    n, w = counts(x, y, None, None, rows, 7, 4, with_w=False)
    rn, _ = reference_counts(x, y, None, None, rows, 7, 4)
    np.testing.assert_array_equal(n, rn)
    assert not w.any()                                    # untouched


def test_segment_only():
    x, y, f, cw, _, rows = data(2)
    n, w = counts(x, y, f, cw, rows, 7, 4, chunk=300, start=1000, end=3500)
    rn, rw = reference_counts(x, y, f, cw, rows[1000:3500], 7, 4)
    np.testing.assert_array_equal(n, rn)
    np.testing.assert_allclose(w, rw, rtol=1e-13)


def test_whole_number_weights_identical_for_any_chunk_size():
    x, y, f, cw, _, rows = data(3)
    base = counts(x, y, f, None, rows, 7, 4, chunk=CHUNK)[0]
    for chunk in [1, 7, 100, 4096]:
        np.testing.assert_array_equal(counts(x, y, f, None, rows, 7, 4, chunk=chunk)[0], base)


def test_chunks_computed_in_any_order_give_the_same_bits():
    # What a thread pool does: chunks computed separately, in any order, then
    # added in chunk order. Must equal the sequential result bit for bit,
    # also with non-integer case weights.
    x, y, f, cw, _, rows = data(4)
    K, J, chunk = 7, 4, 333
    _, w_seq = counts(x, y, f, cw, rows, K, J, chunk=chunk)
    nc = t._test_n_chunks(0, len(rows), chunk)
    parts = {}
    for c in reversed(range(nc)):
        n = np.zeros((K, J)); w = np.zeros((K, J))
        t._test_count_chunk(x, y, f, cw, rows, 0, len(rows), c, chunk, n, w)
        parts[c] = w
    total = np.zeros((K, J))
    for c in range(nc):
        total += parts[c]
    assert np.array_equal(total, w_seq)


def test_n_chunks():
    assert t._test_n_chunks(0, 0, 10) == 0
    assert t._test_n_chunks(5, 6, 10) == 1
    assert t._test_n_chunks(0, 10, 10) == 1
    assert t._test_n_chunks(0, 11, 10) == 2


# --------------------------------------------------------------------------
# Regression moments


def moments(x, yv, f, cw, rows, K, chunk=CHUNK):
    out = np.zeros((4, K)); tmp = np.zeros((4, K))
    t._test_moment_table(x, yv, f, cw, rows, 0, len(rows), out, tmp, chunk)
    return out


def reference_moments(x, yv, f, cw, rows, K):
    out = np.zeros((4, K))
    fr = np.ones(len(x)) if f is None else f
    cr = np.ones(len(x)) if cw is None else cw
    for k in range(K):
        sel = rows[x[rows] == k]
        wf = (cr * fr)[sel]
        if wf.sum() == 0:
            continue
        mu = (wf * yv[sel]).sum() / wf.sum()
        out[:, k] = [wf.sum(), mu, (wf * (yv[sel] - mu) ** 2).sum(), fr[sel].sum()]
    return out


@pytest.mark.parametrize("chunk", [CHUNK, 1, 97, 1000])
def test_moments_match_numpy(chunk):
    x, _, f, cw, yv, rows = data(5)
    got = moments(x, yv, f, cw, rows, 7, chunk)
    np.testing.assert_allclose(got, reference_moments(x, yv, f, cw, rows, 7), rtol=1e-11)


def test_moments_unused_code_is_empty():
    x, _, f, cw, yv, rows = data(6, K=5)
    got = moments(x, yv, f, cw, rows, 7)                  # codes 5 and 6 never occur
    assert not got[:, 5:].any()


def test_moments_large_offset_keep_precision():
    x, _, f, cw, yv, rows = data(7)
    got = moments(x, yv + 1e9, f, cw, rows, 7, chunk=100)
    ref = reference_moments(x, yv, f, cw, rows, 7)
    np.testing.assert_allclose(got[2], ref[2], rtol=1e-6)   # M2 unaffected by the offset


# --------------------------------------------------------------------------
# In-place regrouping


def partition(rows, start, end, x, code_child, n_children):
    offsets = np.zeros(n_children + 1, dtype=np.intp)
    tmp = np.zeros(max(end - start, 1), dtype=np.intp)
    status = t._test_partition(rows, start, end, x, np.asarray(code_child, np.int32),
                               n_children, offsets, tmp)
    return status, offsets


def test_partition_is_stable_and_complete():
    x, *_ , rows = data(8, K=6)
    original = rows.copy()
    code_child = [2, 0, 1, 0, 2, 1]
    status, off = partition(rows, 500, 4500, x, code_child, 3)
    assert status == 0
    assert off[0] == 500 and off[-1] == 4500
    np.testing.assert_array_equal(rows[:500], original[:500])       # outside untouched
    np.testing.assert_array_equal(rows[4500:], original[4500:])
    seg = original[500:4500]
    child = np.asarray(code_child)[x[seg]]
    for c in range(3):
        np.testing.assert_array_equal(rows[off[c]:off[c + 1]], seg[child == c])  # stable


def test_partition_rejects_codes_without_child():
    x, *_ , rows = data(9, K=3)
    status, _ = partition(rows, 0, len(rows), x, [0, -1, 1], 2)
    assert status == -1


def test_partition_empty_segment():
    x, *_ , rows = data(10)
    status, off = partition(rows, 10, 10, x, [0] * 7, 1)
    assert status == 0 and list(off) == [10, 10]
