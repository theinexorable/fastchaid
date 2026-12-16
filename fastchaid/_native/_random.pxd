# Random numbers for ensembles (design record, section 10.4): one independent
# stream per tree or boosting round, derived from the estimator's seed, so the
# same seed gives the same ensemble on any machine and for any n_jobs.
# Generator: xoshiro256** (Blackman & Vigna 2018), seeded through splitmix64.

from libc.stdint cimport uint64_t

ctypedef struct fc_rng:
    uint64_t s[4]

# Stream `stream` of the generator family with base seed `seed`.
cdef void fc_rng_seed(fc_rng *rng, uint64_t seed, uint64_t stream) noexcept nogil
cdef uint64_t fc_rng_next(fc_rng *rng) noexcept nogil
# Uniform on [0, 1) with 53 random bits.
cdef double fc_rng_uniform(fc_rng *rng) noexcept nogil
# Uniform integer in [0, bound), bound >= 1, without bias (Lemire 2019).
cdef uint64_t fc_rng_bounded(fc_rng *rng, uint64_t bound) noexcept nogil
# Bootstrap replicate as frequency weights: `draws` records drawn with
# replacement, row i with probability f[i] / sum(f) (all equal if f is NULL);
# out[i] = how often row i was drawn. `cum` has room for n doubles.
cdef void fc_bootstrap_counts(fc_rng *rng, const double *f, Py_ssize_t n,
                              Py_ssize_t draws, double *out, double *cum) noexcept nogil
# k distinct integers from 0..p-1, in increasing order (k <= p); `tmp` has
# room for p ints.
cdef void fc_choose_subset(fc_rng *rng, int p, int k, int *out, int *tmp) noexcept nogil
