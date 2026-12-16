"""Slow, simple pure-Python reference implementation of CHAID, used only by the
tests (build plan, agreed decision 2). It follows the rules written in the
design record and in the comments of _merge.pyx, without sharing code with the
compiled implementation: p-values come from scipy (chi-square without case
weights, F test) or from the separately tested _stats functions (case weights,
row-effects model).
"""

import math
from itertools import combinations

import numpy as np
from scipy import stats

from fastchaid._native import _stats as S


# --------------------------------------------------------------------------
# Tests of a table of groups


def table_logp(rows, ctx, pairwise):
    """log p of the table whose rows are the given groups' statistics."""
    if ctx["target"] == "continuous":
        W = np.array([r[0] for r in rows]); mean = np.array([r[1] for r in rows])
        M2 = np.array([r[2] for r in rows]); N = np.array([r[3] for r in rows])
        res = S._test_anova(W, mean, M2, N)
        return res["logp"], res
    n = np.array([r[0] for r in rows], float)
    w = None if ctx["w"] is None else np.array([r[1] for r in rows], float)
    df_cols = ctx["df_cols"] if (pairwise and ctx["compat"] == "kass") else 0
    if ctx["target"] == "ordinal":
        res = S._test_row_effects(np.ascontiguousarray(n), ctx["scores"],
                                  None if w is None else np.ascontiguousarray(w),
                                  ctx["eps"], ctx["max_iter"])
        return res["logp"], res
    if w is None:
        # scipy on the rows / columns with data; df possibly from the node's classes
        keep_r = n.sum(axis=1) > 0
        keep_c = n.sum(axis=0) > 0
        sub = n[keep_r][:, keep_c]
        if sub.shape[0] < 2 or sub.shape[1] < 2:
            stat = 0.0
        else:
            lam = "pearson" if ctx["chi2"] == "pearson" else "log-likelihood"
            stat = stats.chi2_contingency(sub, correction=False, lambda_=lam)[0]
        cols = df_cols if df_cols > 0 else keep_c.sum()
        df = (keep_r.sum() - 1) * (cols - 1) if keep_r.sum() > 1 and cols > 1 else 0
        logp = S._test_chi2_logsf(stat, df) if df > 0 else 0.0
        return logp, {"stat": stat, "df": df, "logp": logp}
    res = S._test_chi2(np.ascontiguousarray(n), np.ascontiguousarray(w), ctx["chi2"],
                       df_cols, ctx["eps"], ctx["max_iter"])
    return res["logp"], res


def group_stats(codes, ctx):
    if ctx["target"] == "continuous":
        W = mean = M2 = N = 0.0
        for k in codes:
            Wk, mk, Mk, Nk = ctx["W"][k], ctx["mean"][k], ctx["M2"][k], ctx["N"][k]
            if Wk <= 0:
                N += Nk
                continue
            if W <= 0:
                W, mean, M2, N = Wk, mk, Mk, N + Nk
                continue
            d = mk - mean
            tot = W + Wk
            mean += d * Wk / tot
            M2 += Mk + d * d * W * Wk / tot
            W = tot
            N += Nk
        return (W, mean, M2, N)
    n = ctx["n"][list(codes)].sum(axis=0)
    w = None if ctx["w"] is None else ctx["w"][list(codes)].sum(axis=0)
    return (n, w)


def size(codes, ctx):
    if ctx["target"] == "continuous":
        return sum(ctx["N"][k] for k in codes)
    return ctx["n"][list(codes)].sum()


def pair_logp(a, b, ctx):
    return table_logp([group_stats(a, ctx), group_stats(b, ctx)], ctx, pairwise=True)[0]


# --------------------------------------------------------------------------
# Groups: lists of codes, ordered by their smallest non-missing code


def key(g, ctx):
    ordinal = [k for k in g if k != ctx["missing"]]
    return (min(ordinal) if ordinal else math.inf, min(g))


def ordered(groups, ctx):
    return sorted(groups, key=lambda g: key(g, ctx))


def float_only(g, ctx):
    return ctx["missing"] is not None and set(g) == {ctx["missing"]}


def eligible_pairs(groups, ctx):
    gs = ordered(groups, ctx)
    for i, j in combinations(range(len(gs)), 2):
        a, b = gs[i], gs[j]
        if ctx["predictor"] == "ordinal":
            adjacent = j == i + 1 and not float_only(b, ctx)
            floating = ctx["float_free"] and (float_only(a, ctx) or float_only(b, ctx))
            if not (adjacent or floating):
                continue
        yield a, b


def best_pair(groups, ctx):
    best = None
    for a, b in eligible_pairs(groups, ctx):
        lp = pair_logp(a, b, ctx)
        if best is None or lp > best[0]:
            best = (lp, a, b)
    return best


def merge(groups, a, b):
    out = [g for g in groups if g is not a and g is not b]
    out.append(sorted(a + b))
    return out


def full_logp(groups, ctx):
    gs = sorted(groups, key=min)
    return table_logp([group_stats(g, ctx) for g in gs], ctx, pairwise=False)


# --------------------------------------------------------------------------
# Bonferroni


def stirling2(n, k):
    return sum((-1) ** i * math.comb(k, i) * (k - i) ** n for i in range(k + 1)) // math.factorial(k)


def comb0(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def log_bonferroni(ctx, c, r):
    if ctx["predictor"] == "nominal":
        kind = "nominal"
    elif ctx["missing"] is not None:
        kind = "floating"
    else:
        kind = "ordinal"
    if ctx["method"] == "exhaustive":
        # SPSS as measured (openCHAID 0.2.0): 1 when nothing is merged;
        # nominal c(c^2-1)/6, ordinal and floating c(c-1)/2
        if r >= c or c <= 1:
            return 0.0
        if kind == "nominal":
            return math.log(c * (c * c - 1) / 6)
        return math.log(c * (c - 1) / 2)
    if kind == "nominal":
        return math.log(stirling2(c, r))
    if kind == "ordinal":
        return math.log(comb0(c - 1, r - 1))
    return math.log(comb0(c - 2, r - 2) + r * comb0(c - 2, r - 1))


def adjusted(logp, ctx, c, r):
    return min(0.0, logp + log_bonferroni(ctx, c, r))


# --------------------------------------------------------------------------
# Re-splitting (Kass step 3)


def binary_splits(g, ctx):
    codes = sorted(k for k in g if k != ctx["missing"])
    has_miss = ctx["missing"] in g
    if ctx["predictor"] == "ordinal":
        for s in range(1, len(codes)):
            if has_miss:
                yield codes[:s] + [ctx["missing"]], codes[s:]
                yield codes[:s], codes[s:] + [ctx["missing"]]
            else:
                yield codes[:s], codes[s:]
        if has_miss and codes:
            yield codes, [ctx["missing"]]
        return
    codes = sorted(g)
    if len(codes) <= ctx["exact_split_limit"]:
        first, rest = codes[0], codes[1:]
        for mask in range(1, 2 ** len(rest)):
            right = [rest[i] for i in range(len(rest)) if mask >> i & 1]
            left = [first] + [rest[i] for i in range(len(rest)) if not mask >> i & 1]
            yield left, right
        return
    raise NotImplementedError("heuristic splits are not part of the reference")


def try_resplit(groups, g, ctx):
    if len(g) < 3:
        return groups, False
    best = None
    for left, right in binary_splits(g, ctx):
        lp = pair_logp(left, right, ctx)
        if best is None or lp < best[0]:
            best = (lp, left, right)
    if best is None or best[0] > math.log(ctx["alpha_split_merge"]):
        return groups, False
    rest = [h for h in groups if h is not g]
    return rest + [sorted(best[1]), sorted(best[2])], True


# --------------------------------------------------------------------------
# Merging one predictor


def merge_predictor(n=None, w=None, W=None, mean=None, M2=None, N=None, *,
                    predictor="nominal", missing_code=-1, target="nominal", chi2="pearson",
                    scores=None, method="chaid", compat="kass", alpha_merge=0.05,
                    resplit=False, alpha_split_merge=0.049, min_child=0.0, df_cols=0,
                    exact_split_limit=12, eps=1e-3, max_iter=100):
    ctx = dict(n=None if n is None else np.asarray(n, float),
               w=None if w is None else np.asarray(w, float),
               W=W, mean=mean, M2=M2, N=N, predictor=predictor, target=target, chi2=chi2,
               method=method, compat=compat, alpha_split_merge=alpha_split_merge,
               df_cols=df_cols, exact_split_limit=exact_split_limit, eps=eps,
               max_iter=max_iter)
    if target == "continuous":
        K = len(W)
        has = [W[k] > 0 and N[k] > 0 for k in range(K)]
    else:
        K = ctx["n"].shape[0]
        has = list(ctx["n"].sum(axis=1) > 0)
        J = ctx["n"].shape[1]
        ctx["scores"] = list(scores) if scores is not None else [j + 1.0 for j in range(J)]
    ctx["missing"] = (missing_code if (predictor == "ordinal" and 0 <= missing_code < K
                                       and has[missing_code]) else None)
    ctx["float_free"] = predictor == "ordinal" and compat == "kass"
    c = sum(has)
    set_aside = ctx["missing"] is not None and compat == "spss"
    groups = [[k] for k in range(K) if has[k] and not (set_aside and k == ctx["missing"])]

    if method == "exhaustive":
        best = None
        while True:
            if len(groups) >= 2:
                lp = full_logp(groups, ctx)[0]
                if best is None or lp < best[0]:
                    best = (lp, [list(g) for g in groups])
            if len(groups) <= 2:
                break
            bp = best_pair(groups, ctx)
            if bp is None:
                break
            groups = merge(groups, bp[1], bp[2])
        if best is not None:
            groups = best[1]
    else:
        log_alpha = math.log(alpha_merge) if alpha_merge > 0 else -math.inf
        for _ in range(50 * K + 50):
            if len(groups) <= 2:
                break
            bp = best_pair(groups, ctx)
            if bp is None or not bp[0] > log_alpha:
                break
            groups = merge(groups, bp[1], bp[2])
            new = groups[-1]
            if resplit:
                if compat == "spss":
                    groups, _ = try_resplit(groups, new, ctx)
                else:
                    for g in ordered(groups, ctx):
                        groups, done = try_resplit(groups, g, ctx)
                        if done:
                            break

    if set_aside:
        miss = [ctx["missing"]]
        if groups:
            best = None
            for g in ordered(groups, ctx):
                lp = pair_logp(miss, g, ctx)
                if best is None or lp > best[0]:
                    best = (lp, g)
            separate = adjusted(full_logp(groups + [miss], ctx)[0], ctx, c, len(groups) + 1)
            joined_groups = merge(groups, best[1], miss)
            joined = adjusted(full_logp(joined_groups, ctx)[0], ctx, c, len(groups))
            groups = groups + [miss] if separate < joined else joined_groups
        else:
            groups = [miss]

    if min_child > 0:
        while len(groups) > 1:
            gs = ordered(groups, ctx)
            small = None
            for i, g in enumerate(gs):
                if size(g, ctx) < min_child and (small is None or size(g, ctx) < size(gs[small], ctx)):
                    small = i
            if small is None:
                break
            g = gs[small]
            best = None
            for j, h in enumerate(gs):
                if j == small:
                    continue
                if predictor == "ordinal" and abs(j - small) != 1:
                    if not (float_only(g, ctx) or float_only(h, ctx)):
                        continue
                lp = pair_logp(g, h, ctx)
                if best is None or lp > best[0]:
                    best = (lp, h)
            if best is None:
                break
            groups = merge(groups, g, best[1])

    groups = sorted(groups, key=min)
    group_of = [-1] * K
    for i, g in enumerate(groups):
        for k in g:
            group_of[k] = i
    out = {"group_of": group_of, "n_groups": len(groups), "n_categories": c}
    if len(groups) < 2:
        out.update(logp=0.0, adj_logp=0.0)
        return out
    lp, res = full_logp(groups, ctx)
    out.update(logp=lp, stat=res["stat"], log_bonferroni=log_bonferroni(ctx, c, len(groups)),
               adj_logp=adjusted(lp, ctx, c, len(groups)))
    return out


# --------------------------------------------------------------------------
# Whole trees (build step 6): breadth-first growing with Kass step 4 and the
# SPSS stopping rules, as described in _grow.pyx.


def split_map(group_of, kind, missing_code):
    out = list(group_of)
    if kind != 1:
        return out
    mc = missing_code if 0 <= missing_code < len(out) else len(out)
    for k in range(mc):
        if group_of[k] >= 0:
            continue
        lower = [group_of[i] for i in range(k - 1, -1, -1) if group_of[i] >= 0]
        upper = [group_of[i] for i in range(k + 1, mc) if group_of[i] >= 0]
        out[k] = lower[0] if lower else (upper[0] if upper else -1)
    return out


def grow_tree(codes, n_codes, kind, missing_code, y, f=None, cw=None, rows=None, *,
              target="nominal", n_classes=2, chi2="pearson", scores=None, eps=1e-3,
              max_iter=100, method="chaid", compat="kass", alpha_merge=0.05,
              resplit=False, alpha_split_merge=0.049, alpha_split=0.05,
              min_parent=100.0, min_child=50.0, max_depth=5, max_nodes=1000,
              exact_split_limit=12, use_predictor=None):
    """Returns a list of node dicts in breadth-first order."""
    codes = np.asarray(codes)
    P, n = codes.shape
    f = np.ones(n) if f is None else np.asarray(f, float)
    rows = np.arange(n) if rows is None else np.asarray(rows)
    cont = target == "continuous"
    J = 1 if cont else n_classes
    log_alpha = math.log(alpha_split) if alpha_split > 0 else -math.inf
    nodes = [dict(parent=-1, depth=0, rows=rows)]
    i = 0
    while i < len(nodes):
        node = nodes[i]
        r = node["rows"]
        fr = f[r]
        if cont:
            yr = np.asarray(y, float)[r]
            wf = fr * (1.0 if cw is None else np.asarray(cw, float)[r])
            W = wf.sum()
            mean = (wf * yr).sum() / W if W > 0 else 0.0
            M2 = (wf * (yr - mean) ** 2).sum()
            node["value"] = [W, mean, M2, fr.sum()]
            size, present = fr.sum(), (2 if M2 > 0 else 1)
        else:
            yr = np.asarray(y)[r]
            cnt = np.bincount(yr, weights=fr, minlength=J)
            node["value"] = list(cnt)
            size, present = cnt.sum(), int((cnt > 0).sum())
        node.update(feature=-1, children=[], map=None, split=None)
        reason = "split"
        if max_depth is not None and node["depth"] >= max_depth:
            reason = "max_depth"
        elif size < min_parent:
            reason = "min_parent"
        elif present <= 1:
            reason = "pure"
        elif max_nodes is not None and len(nodes) + 2 > max_nodes:
            reason = "max_nodes"
        best = None
        if reason == "split":
            for p in range(P):
                if use_predictor is not None and not use_predictor[p]:
                    continue
                K = n_codes[p]
                x = codes[p][r]
                if cont:
                    Wk = np.zeros(K); mk = np.zeros(K); M2k = np.zeros(K); Nk = np.zeros(K)
                    for k in range(K):
                        sel = x == k
                        if not sel.any():
                            continue
                        wk = wf[sel]
                        Wk[k] = wk.sum()
                        Nk[k] = fr[sel].sum()
                        mk[k] = (wk * yr[sel]).sum() / Wk[k]
                        M2k[k] = (wk * (yr[sel] - mk[k]) ** 2).sum()
                    if ((Wk > 0) & (Nk > 0)).sum() < 2:
                        continue
                    res = merge_predictor(W=Wk, mean=mk, M2=M2k, N=Nk, target="continuous",
                                          predictor="ordinal" if kind[p] == 1 else "nominal",
                                          missing_code=missing_code[p], method=method,
                                          compat=compat, alpha_merge=alpha_merge,
                                          resplit=resplit, alpha_split_merge=alpha_split_merge,
                                          min_child=min_child, exact_split_limit=exact_split_limit)
                else:
                    nt = np.zeros((K, J))
                    np.add.at(nt, (x, yr), fr)
                    wt = None
                    if cw is not None:
                        wt = np.zeros((K, J))
                        np.add.at(wt, (x, yr), fr * np.asarray(cw, float)[r])
                    if (nt.sum(axis=1) > 0).sum() < 2:
                        continue
                    res = merge_predictor(n=nt, w=wt, target=target, chi2=chi2, scores=scores,
                                          predictor="ordinal" if kind[p] == 1 else "nominal",
                                          missing_code=missing_code[p], method=method,
                                          compat=compat, alpha_merge=alpha_merge,
                                          resplit=resplit, alpha_split_merge=alpha_split_merge,
                                          min_child=min_child, df_cols=present,
                                          exact_split_limit=exact_split_limit, eps=eps,
                                          max_iter=max_iter)
                if res["n_groups"] < 2:
                    continue
                if (best is None or res["adj_logp"] < best[1]["adj_logp"]
                        or (res["adj_logp"] == best[1]["adj_logp"]
                            and res["logp"] < best[1]["logp"])):
                    best = (p, res)
            if best is None:
                reason = "no_predictor"
            elif not best[1]["adj_logp"] <= log_alpha:
                reason = "not_significant"
            elif max_nodes is not None and len(nodes) + best[1]["n_groups"] > max_nodes:
                reason = "max_nodes"
        node["reason"] = reason
        if reason == "split":
            p, res = best
            m = split_map(res["group_of"], kind[p], missing_code[p])
            x = codes[p][r]
            node.update(feature=p, map=m, split=res)
            for g in range(res["n_groups"]):
                child_rows = r[np.array([m[k] == g for k in x], dtype=bool)] if len(r) else r
                node["children"].append(len(nodes))
                nodes.append(dict(parent=i, depth=node["depth"] + 1, rows=child_rows))
        i += 1
    return nodes
