"""Kass (1980), Table 2: the predictor "Year of entry" (free, 4 categories) and
the matriculation board (4 classes), 669 students. Kass reports: no merging
gives X2 = 19.1 (9 df, p about 0.024); 1960 and 1961 merge first (X = 2.2,
3 df); then 1962 and 1963 (X = 3.0); the remaining 2 x 4 table has X2 = 13.7
on 3 df (significant at the 0.0035 level), which stops merging; with the
Bonferroni multiplier 7 (c = 4, r = 2) the adjusted significance is 0.024.
"""

import math

import numpy as np
import pytest
from scipy import stats

from fastchaid._native import _merge as M

TABLE_2A = np.array([[7, 39, 107, 17],      # 1960   Other, JMB, TUEC, NSC
                     [13, 34, 112, 17],     # 1961
                     [11, 30, 93, 26],      # 1962
                     [13, 34, 80, 36]],     # 1963
                    dtype=float)


def test_starting_table():
    stat, p, dof, _ = stats.chi2_contingency(TABLE_2A, correction=False)
    assert round(stat, 1) == 19.1 and dof == 9 and round(p, 3) == 0.024


def test_first_mergers_match_kass():
    pair = lambda a, b: stats.chi2_contingency(TABLE_2A[[a, b]], correction=False)[0]
    assert round(pair(0, 1), 1) == 2.2
    merged = np.vstack([TABLE_2A[0] + TABLE_2A[1], TABLE_2A[2], TABLE_2A[3]])
    assert round(stats.chi2_contingency(merged[[1, 2]], correction=False)[0], 1) == 3.0


@pytest.mark.parametrize("compat", ["kass", "spss"])
def test_final_grouping_and_adjusted_p(compat):
    res = M._test_merge(TABLE_2A, predictor="nominal", compat=compat)
    assert res["group_of"] == [0, 0, 1, 1]          # {1960, 1961}, {1962, 1963}
    assert round(res["stat"], 1) == 13.7 and res["df"] == 3
    assert math.exp(res["logp"]) < 0.0035
    assert math.exp(res["log_bonferroni"]) == pytest.approx(7.0)
    assert round(math.exp(res["adj_logp"]), 3) == pytest.approx(0.023, abs=0.0015)  # Kass: 0.024
