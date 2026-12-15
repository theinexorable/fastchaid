/*
 * _distributions.h: p-values and counting functions for CHAID, in plain C.
 *
 * Design record, section 5 and 9.3: all p-values are computed in log space, so
 * they stay exact far into the tail, where a p-value such as 1e-400 is no
 * longer representable as a double (scipy's logsf returns -inf there).
 *
 *   fc_lgamma(x)                log Gamma(x), x > 0
 *   fc_lbeta(a, b)              log Beta(a, b), a, b > 0
 *   fc_lchoose(n, k)            log C(n, k), -inf when k < 0 or k > n
 *   fc_chi2_logsf(x, df)        log P(chi-square with df degrees of freedom > x)
 *   fc_f_logsf(f, d1, d2)       log P(F with (d1, d2) degrees of freedom > f)
 *   fc_log_stirling2(n, k)      log S(n, k), Stirling number of the second kind
 *   fc_log_bonferroni(kind, c, r)
 *                               log of Kass's (1980) Bonferroni multiplier for
 *                               merging c categories into r groups
 *
 * Every function is pure: no global or static state (safe for threads and for
 * free-threaded Python, design record, section 7). Invalid arguments give NaN.
 *
 * Methods: the incomplete gamma and beta functions use a power series or a
 * continued fraction (modified Lentz algorithm), with the log of the prefactor
 * computed separately (Press et al., Numerical Recipes, 3rd ed., 6.2 and 6.4).
 * log Gamma and log Beta use the Stirling series with its Bernoulli correction
 * terms, and for log Beta the large-argument forms used by R's nmath library,
 * which avoid cancellation when one argument is very large (e.g. the F test's
 * within-groups degrees of freedom on 400,000 rows).
 */
#ifndef FASTCHAID_DISTRIBUTIONS_H
#define FASTCHAID_DISTRIBUTIONS_H

#include <float.h>
#include <math.h>
#include <stdlib.h>

#if defined(_MSC_VER) && !defined(__cplusplus)
#define FC_INLINE static __inline
#else
#define FC_INLINE static inline
#endif

#define FC_LN_SQRT_2PI 0.918938533204672741780329736406 /* log(sqrt(2 pi)) */
#define FC_LN2 0.693147180559945309417232121458
#define FC_TINY 1e-300   /* guard against division by zero in Lentz's method */
#define FC_MAXIT 200000  /* continued fraction / series iteration limit */

/* Predictor kinds for fc_log_bonferroni. */
enum { FC_NOMINAL = 0, FC_ORDINAL = 1, FC_FLOATING = 2 };

/* ------------------------------------------------------------------------ */
/* Helpers                                                                  */

/* log(exp(a) + exp(b)) without overflow. */
FC_INLINE double fc_logaddexp(double a, double b)
{
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return (a > b) ? a + log1p(exp(b - a)) : b + log1p(exp(a - b));
}

/* log(1 - exp(z)) for z <= 0, accurate for z near 0 and for z very negative. */
FC_INLINE double fc_log1mexp(double z)
{
    if (z > 0.0 || isnan(z)) return NAN;
    return (z > -FC_LN2) ? log(-expm1(z)) : log1p(-exp(z));
}

/* ------------------------------------------------------------------------ */
/* Gamma and Beta functions                                                 */

/* Stirling correction lgamma(x) - [(x - 1/2) log x - x + log sqrt(2 pi)],
 * from the Bernoulli-number series; accurate to about 1e-17 for x >= 10. */
FC_INLINE double fc_lgamma_corr(double x)
{
    double x2 = 1.0 / (x * x);
    return (1.0 / 12.0
            + x2 * (-1.0 / 360.0
            + x2 * (1.0 / 1260.0
            + x2 * (-1.0 / 1680.0
            + x2 * (1.0 / 1188.0
            + x2 * (-691.0 / 360360.0
            + x2 * (1.0 / 156.0
            + x2 * (-3617.0 / 122400.0)))))))) / x;
}

/* log Gamma(x) for x > 0 (lgamma from <math.h> is avoided: on some systems it
 * writes the global variable signgam, which is not thread-safe). */
FC_INLINE double fc_lgamma(double x)
{
    double prod = 1.0, y = x;
    if (isnan(x) || x < 0.0) return NAN;
    if (x == 0.0) return INFINITY;
    if (isinf(x)) return INFINITY;
    while (y < 10.0) { /* Gamma(x) = Gamma(x + n) / (x (x+1) ... (x+n-1)) */
        prod *= y;
        y += 1.0;
    }
    return (y - 0.5) * log(y) - y + FC_LN_SQRT_2PI + fc_lgamma_corr(y) - log(prod);
}

/* log Beta(a, b) for a, b > 0. */
FC_INLINE double fc_lbeta(double a, double b)
{
    double p = (a < b) ? a : b, q = (a < b) ? b : a, corr;
    if (isnan(a) || isnan(b) || p < 0.0) return NAN;
    if (p == 0.0) return INFINITY;
    if (isinf(q)) return -INFINITY;
    if (p >= 10.0) {
        corr = fc_lgamma_corr(p) + fc_lgamma_corr(q) - fc_lgamma_corr(p + q);
        return -0.5 * log(q) + FC_LN_SQRT_2PI + corr
               + (p - 0.5) * log(p / (p + q)) + q * log1p(-p / (p + q));
    }
    if (q >= 10.0) {
        corr = fc_lgamma_corr(q) - fc_lgamma_corr(p + q);
        return fc_lgamma(p) + corr + p - p * log(p + q)
               + (q - 0.5) * log1p(-p / (p + q));
    }
    return fc_lgamma(p) + fc_lgamma(q) - fc_lgamma(p + q);
}

/* log C(n, k) for whole numbers n >= 0 (given as doubles). */
FC_INLINE double fc_lchoose(double n, double k)
{
    if (isnan(n) || isnan(k) || n < 0.0) return NAN;
    if (k < 0.0 || k > n) return -INFINITY;
    if (k == 0.0 || k == n) return 0.0;
    if (k > n - k) k = n - k;
    /* C(n, k) = 1 / ((n + 1) Beta(n - k + 1, k + 1)) */
    return -log(n + 1.0) - fc_lbeta(n - k + 1.0, k + 1.0);
}

/* ------------------------------------------------------------------------ */
/* Chi-square distribution                                                  */

/* log(1 + t) - t, accurate also for small t (no cancellation). */
FC_INLINE double fc_log1pmx(double t)
{
    double term, sum;
    int n;
    if (fabs(t) > 0.25) return log1p(t) - t;
    /* -t^2/2 + t^3/3 - t^4/4 + ... = -sum_{n >= 2} (-t)^n / n */
    sum = 0.0;
    term = -t;
    for (n = 2; n < 200; n++) {
        term *= -t; /* (-t)^n */
        sum -= term / n;
        if (fabs(term / n) <= fabs(sum) * 1e-17) break;
    }
    return sum;
}

/* log(x^a e^-x / Gamma(a)), the prefactor of the incomplete gamma function.
 * For large a it is written as a (log(1 + t) - t) + ..., t = (x - a) / a, which
 * avoids subtracting large, nearly equal numbers (Temme's method). */
FC_INLINE double fc_gamma_lprefactor(double a, double x)
{
    if (a < 10.0) return a * log(x) - x - fc_lgamma(a);
    return a * fc_log1pmx((x - a) / a) + 0.5 * log(a) - FC_LN_SQRT_2PI - fc_lgamma_corr(a);
}

/* log Q(a, x): the regularized upper incomplete gamma function. */
FC_INLINE double fc_gamma_logq(double a, double x)
{
    double lpre, sum, del, ap, b, c, d, h, an;
    int i;
    if (isnan(a) || isnan(x) || !(a > 0.0) || isinf(a)) return NAN;
    if (x <= 0.0) return 0.0;
    if (isinf(x)) return -INFINITY;
    lpre = fc_gamma_lprefactor(a, x); /* log(x^a e^-x / Gamma(a)) */
    if (x < a + 1.0) {
        /* power series for the lower function P(a, x); then Q = 1 - P */
        ap = a;
        sum = del = 1.0 / a;
        for (i = 0; i < FC_MAXIT; i++) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (fabs(del) <= fabs(sum) * DBL_EPSILON) break;
        }
        if (i == FC_MAXIT) return NAN;
        return fc_log1mexp(lpre + log(sum));
    }
    /* continued fraction for Q(a, x) (modified Lentz) */
    b = x + 1.0 - a;
    c = 1.0 / FC_TINY;
    d = 1.0 / b;
    h = d;
    for (i = 1; i < FC_MAXIT; i++) {
        an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (fabs(d) < FC_TINY) d = FC_TINY;
        c = b + an / c;
        if (fabs(c) < FC_TINY) c = FC_TINY;
        d = 1.0 / d;
        del = d * c;
        h *= del;
        if (fabs(del - 1.0) <= 2.0 * DBL_EPSILON) break;
    }
    if (i == FC_MAXIT) return NAN;
    return lpre + log(h);
}

/* log P(X > x) for X ~ chi-square(df), df > 0. */
FC_INLINE double fc_chi2_logsf(double x, double df)
{
    if (isnan(df) || !(df > 0.0)) return NAN;
    return fc_gamma_logq(0.5 * df, 0.5 * x);
}

/* ------------------------------------------------------------------------ */
/* F distribution                                                           */

/* Continued fraction of the incomplete beta function (modified Lentz). */
FC_INLINE double fc_beta_cf(double a, double b, double x)
{
    double qab = a + b, qap = a + 1.0, qam = a - 1.0, c = 1.0, d, h, aa, del;
    int m, m2;
    d = 1.0 - qab * x / qap;
    if (fabs(d) < FC_TINY) d = FC_TINY;
    d = 1.0 / d;
    h = d;
    for (m = 1; m <= FC_MAXIT; m++) {
        m2 = 2 * m;
        aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (fabs(d) < FC_TINY) d = FC_TINY;
        c = 1.0 + aa / c;
        if (fabs(c) < FC_TINY) c = FC_TINY;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (fabs(d) < FC_TINY) d = FC_TINY;
        c = 1.0 + aa / c;
        if (fabs(c) < FC_TINY) c = FC_TINY;
        d = 1.0 / d;
        del = d * c;
        h *= del;
        if (fabs(del - 1.0) <= 2.0 * DBL_EPSILON) return h;
    }
    return NAN;
}

/* Double-double arithmetic (a value is hi + lo, about 32 significant digits;
 * Dekker 1971, Knuth TAOCP vol. 2, 4.2.2), used by the incomplete beta
 * continued fraction when x is close to 1: there x = 1 - y is not exactly
 * representable as a double, and with a large first parameter (e.g. the F
 * test's within-groups degrees of freedom) the continued fraction magnifies
 * that rounding, and its own, by up to the parameter's size. Written without
 * fused multiply-add, so it gives the same result on every compiler. */
typedef struct { double hi, lo; } fc_dd;

FC_INLINE fc_dd fc_dd_make(double hi, double lo) { fc_dd r; r.hi = hi; r.lo = lo; return r; }

FC_INLINE fc_dd fc_two_sum(double a, double b)
{
    double s = a + b, bb = s - a;
    return fc_dd_make(s, (a - (s - bb)) + (b - bb));
}

FC_INLINE fc_dd fc_quick_two_sum(double a, double b)
{
    double s = a + b;
    return fc_dd_make(s, b - (s - a));
}

FC_INLINE void fc_split(double a, double *hi, double *lo)
{
    double t = 134217729.0 * a; /* 2^27 + 1 */
    *hi = t - (t - a);
    *lo = a - *hi;
}

FC_INLINE fc_dd fc_two_prod(double a, double b)
{
    double p = a * b, ah, al, bh, bl;
    fc_split(a, &ah, &al);
    fc_split(b, &bh, &bl);
    return fc_dd_make(p, ((ah * bh - p) + ah * bl + al * bh) + al * bl);
}

FC_INLINE fc_dd fc_dd_add(fc_dd x, fc_dd y)
{
    fc_dd s = fc_two_sum(x.hi, y.hi), t = fc_two_sum(x.lo, y.lo);
    s.lo += t.hi;
    s = fc_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return fc_quick_two_sum(s.hi, s.lo);
}

FC_INLINE fc_dd fc_dd_mul(fc_dd x, fc_dd y)
{
    fc_dd p = fc_two_prod(x.hi, y.hi);
    p.lo += x.hi * y.lo + x.lo * y.hi;
    return fc_quick_two_sum(p.hi, p.lo);
}

FC_INLINE fc_dd fc_dd_mul_d(fc_dd x, double b)
{
    fc_dd p = fc_two_prod(x.hi, b);
    p.lo += x.lo * b;
    return fc_quick_two_sum(p.hi, p.lo);
}

FC_INLINE fc_dd fc_dd_div(fc_dd x, fc_dd y)
{
    double q1 = x.hi / y.hi, q2, q3;
    fc_dd r = fc_dd_add(x, fc_dd_mul_d(y, -q1));
    q2 = r.hi / y.hi;
    r = fc_dd_add(r, fc_dd_mul_d(y, -q2));
    q3 = r.hi / y.hi;
    return fc_dd_add(fc_quick_two_sum(q1, q2), fc_dd_make(q3, 0.0));
}

/* Guard against division by zero in Lentz's method (double-double version). */
FC_INLINE fc_dd fc_dd_guard(fc_dd v)
{
    return (fabs(v.hi) < FC_TINY) ? fc_dd_make(FC_TINY, 0.0) : v;
}

/* log of the incomplete beta continued fraction fc_beta_cf(a, b, x) with
 * x = 1 - y, in double-double arithmetic. NaN if it does not converge. */
FC_INLINE double fc_beta_cf_log_dd(double a, double b, double y)
{
    fc_dd one = fc_dd_make(1.0, 0.0), x = fc_two_sum(1.0, -y);
    fc_dd qab = fc_two_sum(a, b), qap = fc_two_sum(a, 1.0), qam = fc_two_sum(a, -1.0);
    fc_dd c = one, d, h, aa, del;
    double m2, dev;
    int m;
    d = fc_dd_add(one, fc_dd_mul_d(fc_dd_div(fc_dd_mul(qab, x), qap), -1.0));
    d = fc_dd_div(one, fc_dd_guard(d));
    h = d;
    for (m = 1; m <= FC_MAXIT; m++) {
        m2 = 2.0 * m;
        /* aa = m (b - m) x / ((a - 1 + 2m) (a + 2m)) */
        aa = fc_dd_div(fc_dd_mul(fc_two_prod((double)m, 1.0), fc_dd_mul(fc_two_sum(b, -(double)m), x)),
                       fc_dd_mul(fc_dd_add(qam, fc_dd_make(m2, 0.0)), fc_two_sum(a, m2)));
        d = fc_dd_div(one, fc_dd_guard(fc_dd_add(one, fc_dd_mul(aa, d))));
        c = fc_dd_guard(fc_dd_add(one, fc_dd_div(aa, c)));
        h = fc_dd_mul(h, fc_dd_mul(d, c));
        /* aa = -(a + m) (a + b + m) x / ((a + 2m) (a + 1 + 2m)) */
        aa = fc_dd_mul_d(fc_dd_div(fc_dd_mul(fc_dd_mul(fc_two_sum(a, (double)m),
                                                       fc_dd_add(qab, fc_dd_make((double)m, 0.0))), x),
                                   fc_dd_mul(fc_two_sum(a, m2), fc_dd_add(qap, fc_dd_make(m2, 0.0)))),
                         -1.0);
        d = fc_dd_div(one, fc_dd_guard(fc_dd_add(one, fc_dd_mul(aa, d))));
        c = fc_dd_guard(fc_dd_add(one, fc_dd_div(aa, c)));
        del = fc_dd_mul(d, c);
        h = fc_dd_mul(h, del);
        dev = (del.hi - 1.0) + del.lo;
        if (fabs(dev) <= 1e-22) return log(h.hi) + log1p(h.lo / h.hi);
    }
    return NAN;
}

/* log(x^a y^b / Beta(a, b)), the prefactor of the incomplete beta function,
 * with y = 1 - x. tx = (x - x0) / x0 and ty = (y - y0) / y0 are the relative
 * distances from x0 = a / (a + b) and y0 = b / (a + b); the caller computes them
 * exactly from its own inputs. When a or b is large, writing the prefactor
 * through log(1 + t) - t (Temme's method) avoids subtracting large, nearly
 * equal numbers. */
/* p (log(z / z0) - t) with t = (z - z0) / z0: through log(1 + t) - t when t is
 * small, and from z itself when z is far below z0 (t near -1), where 1 + t
 * would lose its digits. */
FC_INLINE double fc_scaled_log1pmx(double p, double z, double z0, double t)
{
    if (fabs(t) <= 0.5) return p * fc_log1pmx(t);
    return p * (log(z / z0) - t);
}

FC_INLINE double fc_beta_lprefactor(double a, double b, double x, double y,
                                    double tx, double ty)
{
    double s = a + b;
    if (a >= 10.0 && b >= 10.0)
        return fc_scaled_log1pmx(a, x, a / s, tx) + fc_scaled_log1pmx(b, y, b / s, ty)
               + 0.5 * log(a * (b / s))
               - FC_LN_SQRT_2PI
               - (fc_lgamma_corr(a) + fc_lgamma_corr(b) - fc_lgamma_corr(s));
    if (a >= 10.0) /* b small */
        return fc_scaled_log1pmx(a, x, a / s, tx) - s * y + b * log(s * y) + 0.5 * log1p(-b / s)
               - fc_lgamma(b) - fc_lgamma_corr(a) + fc_lgamma_corr(s);
    if (b >= 10.0) /* a small */
        return fc_scaled_log1pmx(b, y, b / s, ty) - s * x + a * log(s * x) + 0.5 * log1p(-a / s)
               - fc_lgamma(a) - fc_lgamma_corr(b) + fc_lgamma_corr(s);
    return a * ((x < 0.5) ? log(x) : log1p(-y))
           + b * ((y < 0.5) ? log(y) : log1p(-x)) - fc_lbeta(a, b);
}

/* log I_x(a, b): the regularized incomplete beta function, with y = 1 - x and
 * tx, ty as for fc_beta_lprefactor. */
FC_INLINE double fc_beta_logi(double a, double b, double x, double y,
                              double tx, double ty)
{
    double lpre;
    if (x <= 0.0) return -INFINITY;
    if (y <= 0.0) return 0.0;
    lpre = fc_beta_lprefactor(a, b, x, y, tx, ty);
    if (x > 0.5 && a > 200.0) {
        /* x close to 1 with a large first parameter: a continued fraction in x
         * would magnify the rounding of x = 1 - y by up to a. While the result
         * is not small, the complement 1 - I_y(b, a), computed from y, is
         * exact and fast; in the tail, the double-double version keeps
         * x = 1 - y exact. For large a, I_x(a, b) is close to Q(b, y (a + b)),
         * which decides cheaply whether the result is small. */
        if (fc_gamma_logq(b, y * (a + b)) > -FC_LN2 - 1.6094379124341003) /* > 0.1 */
            return fc_log1mexp(lpre + log(fc_beta_cf(b, a, y)) - log(b));
        return lpre + fc_beta_cf_log_dd(a, b, y) - log(a);
    }
    if (x < (a + 1.0) / (a + b + 2.0))
        return lpre + log(fc_beta_cf(a, b, x)) - log(a);
    /* symmetry: I_x(a, b) = 1 - I_y(b, a) */
    return fc_log1mexp(lpre + log(fc_beta_cf(b, a, y)) - log(b));
}

/* log P(X > f) for X ~ F(d1, d2), d1, d2 > 0. */
FC_INLINE double fc_f_logsf(double f, double d1, double d2)
{
    double den;
    if (isnan(f) || isnan(d1) || isnan(d2) || !(d1 > 0.0) || !(d2 > 0.0)
        || isinf(d1) || isinf(d2)) return NAN;
    if (f <= 0.0) return 0.0;
    if (isinf(f)) return -INFINITY;
    den = d2 + d1 * f;
    /* P(F > f) = I_x(d2/2, d1/2) with x = d2 / (d2 + d1 f); relative to
     * x0 = d2 / (d2 + d1): tx = d1 (1 - f) / den, ty = d2 (f - 1) / den. */
    return fc_beta_logi(0.5 * d2, 0.5 * d1, d2 / den, d1 * f / den,
                        d1 * (1.0 - f) / den, d2 * (f - 1.0) / den);
}

/* ------------------------------------------------------------------------ */
/* Counting functions for the Bonferroni adjustment                         */

/* log S(n, k), the Stirling number of the second kind (ways to split n labelled
 * items into k non-empty groups); -inf when S(n, k) = 0. */
FC_INLINE double fc_log_stirling2(int n, int k)
{
    double *row, lt, sum, term, lr;
    int i, j, jmax;
    if (n < 0 || k < 0) return NAN;
    if (k > n) return -INFINITY;
    if (k == n || k == 1) return 0.0;
    if (k == 0) return -INFINITY; /* n > 0 */
    /* When n is large compared with k, the explicit formula
     *   S(n, k) = k^n / k! * sum_i (-1)^i C(k, i) (1 - i/k)^n
     * has quickly shrinking terms and a sum close to 1: use it. */
    lt = log((double)k) + n * log1p(-1.0 / k); /* log of the i = 1 term */
    if (lt < log(0.25)) {
        sum = 1.0;
        for (i = 1; i < k; i++) {
            term = exp(fc_lchoose((double)k, (double)i) + n * log1p(-(double)i / k));
            sum += (i % 2) ? -term : term;
            if (term <= 1e-17 * sum) break;
        }
        return n * log((double)k) - fc_lgamma(k + 1.0) + log(sum);
    }
    /* Otherwise the recurrence S(i, j) = j S(i-1, j) + S(i-1, j-1), whose terms
     * are all positive, in log space (O(n k) operations). */
    row = (double *)malloc((size_t)(k + 1) * sizeof(double));
    if (row == NULL) return NAN;
    row[0] = 0.0; /* S(0, 0) = 1 */
    for (j = 1; j <= k; j++) row[j] = -INFINITY;
    for (i = 1; i <= n; i++) {
        jmax = (i < k) ? i : k;
        for (j = jmax; j >= 1; j--)
            row[j] = fc_logaddexp(log((double)j) + row[j], row[j - 1]);
        row[0] = -INFINITY; /* S(i, 0) = 0 for i >= 1 */
    }
    lr = row[k];
    free(row);
    return lr;
}

/* log of Kass's (1980) Bonferroni multiplier: the number of ways c categories
 * can be merged into r groups, for the predictor kind:
 *   FC_NOMINAL  (free):       S(c, r)
 *   FC_ORDINAL  (monotonic):  C(c - 1, r - 1)
 *   FC_FLOATING (ordinal with a missing-value category that may join any
 *                group; c counts that category):
 *                             C(c - 2, r - 2) + r C(c - 2, r - 1)
 * Returns NaN when r < 1, r > c, or the kind is unknown. */
FC_INLINE double fc_log_bonferroni(int kind, int c, int r)
{
    if (c < 1 || r < 1 || r > c) return NAN;
    switch (kind) {
    case FC_NOMINAL:
        return fc_log_stirling2(c, r);
    case FC_ORDINAL:
        return fc_lchoose(c - 1.0, r - 1.0);
    case FC_FLOATING:
        if (c < 2) return NAN;
        return fc_logaddexp(fc_lchoose(c - 2.0, r - 2.0),
                            log((double)r) + fc_lchoose(c - 2.0, r - 1.0));
    default:
        return NAN;
    }
}

#endif /* FASTCHAID_DISTRIBUTIONS_H */
