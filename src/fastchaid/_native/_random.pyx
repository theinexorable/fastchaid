# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
#
# Random numbers for ensembles (see _random.pxd). Functions whose names start
# with _test_ are used by the test suite only.

from libc.stdint cimport uint64_t

cdef extern from *:
    """
    /* 64 x 64 -> high 64 bits of the 128-bit product (for Lemire's method). */
    #if defined(_MSC_VER) && defined(_M_X64)
    #include <intrin.h>
    static unsigned long long fc_mulhi64(unsigned long long a, unsigned long long b,
                                         unsigned long long *lo)
    { unsigned long long hi; *lo = _umul128(a, b, &hi); return hi; }
    #elif defined(__SIZEOF_INT128__)
    static unsigned long long fc_mulhi64(unsigned long long a, unsigned long long b,
                                         unsigned long long *lo)
    { unsigned __int128 p = (unsigned __int128)a * b; *lo = (unsigned long long)p;
      return (unsigned long long)(p >> 64); }
    #else
    static unsigned long long fc_mulhi64(unsigned long long a, unsigned long long b,
                                         unsigned long long *lo)
    {
        unsigned long long a0 = a & 0xffffffffULL, a1 = a >> 32;
        unsigned long long b0 = b & 0xffffffffULL, b1 = b >> 32;
        unsigned long long p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
        unsigned long long mid = (p00 >> 32) + (p01 & 0xffffffffULL) + (p10 & 0xffffffffULL);
        *lo = (mid << 32) | (p00 & 0xffffffffULL);
        return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    }
    #endif
    """
    unsigned long long fc_mulhi64(unsigned long long a, unsigned long long b,
                                  unsigned long long *lo) nogil


cdef inline uint64_t _rotl(uint64_t x, int k) noexcept nogil:
    return (x << k) | (x >> (64 - k))


cdef inline uint64_t _splitmix64(uint64_t *x) noexcept nogil:
    cdef uint64_t z
    x[0] += <uint64_t>0x9E3779B97F4A7C15ULL
    z = x[0]
    z = (z ^ (z >> 30)) * <uint64_t>0xBF58476D1CE4E5B9ULL
    z = (z ^ (z >> 27)) * <uint64_t>0x94D049BB133111EBULL
    return z ^ (z >> 31)


cdef void fc_rng_seed(fc_rng *rng, uint64_t seed, uint64_t stream) noexcept nogil:
    # Mix seed and stream through splitmix64 so nearby seeds / streams give
    # unrelated states.
    cdef uint64_t x = seed
    cdef uint64_t h = _splitmix64(&x)
    cdef uint64_t y = h ^ (stream * <uint64_t>0xD1B54A32D192ED03ULL + <uint64_t>0x8CB92BA72F3D8DD7ULL)
    cdef int i
    for i in range(4):
        rng.s[i] = _splitmix64(&y)
    if rng.s[0] == 0 and rng.s[1] == 0 and rng.s[2] == 0 and rng.s[3] == 0:
        rng.s[0] = 1


cdef uint64_t fc_rng_next(fc_rng *rng) noexcept nogil:
    cdef uint64_t *s = rng.s
    cdef uint64_t result = _rotl(s[1] * 5, 7) * 9
    cdef uint64_t t = s[1] << 17
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = _rotl(s[3], 45)
    return result


cdef double fc_rng_uniform(fc_rng *rng) noexcept nogil:
    return <double>(fc_rng_next(rng) >> 11) * (1.0 / 9007199254740992.0)


cdef uint64_t fc_rng_bounded(fc_rng *rng, uint64_t bound) noexcept nogil:
    cdef unsigned long long lo, hi, threshold
    hi = fc_mulhi64(fc_rng_next(rng), bound, &lo)
    if lo < bound:
        threshold = (<uint64_t>0 - bound) % bound
        while lo < threshold:
            hi = fc_mulhi64(fc_rng_next(rng), bound, &lo)
    return hi


cdef void fc_bootstrap_counts(fc_rng *rng, const double *f, Py_ssize_t n,
                              Py_ssize_t draws, double *out, double *cum) noexcept nogil:
    cdef Py_ssize_t i, lo, hi, mid, d
    cdef double total = 0.0, u
    for i in range(n):
        out[i] = 0.0
    if n <= 0:
        return
    if f == NULL:
        for d in range(draws):
            out[fc_rng_bounded(rng, <uint64_t>n)] += 1.0
        return
    for i in range(n):
        total += f[i] if f[i] > 0.0 else 0.0
        cum[i] = total
    if total <= 0.0:
        return
    for d in range(draws):
        u = fc_rng_uniform(rng) * total
        lo = 0                             # first i with cum[i] > u
        hi = n - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cum[mid] > u:
                hi = mid
            else:
                lo = mid + 1
        out[lo] += 1.0


cdef void fc_choose_subset(fc_rng *rng, int p, int k, int *out, int *tmp) noexcept nogil:
    cdef int i, j, t, v
    for i in range(p):
        tmp[i] = i
    for i in range(k):                     # partial Fisher-Yates
        j = i + <int>fc_rng_bounded(rng, <uint64_t>(p - i))
        t = tmp[i]
        tmp[i] = tmp[j]
        tmp[j] = t
    for i in range(k):                     # insertion sort of the k chosen
        v = tmp[i]
        j = i - 1
        while j >= 0 and out[j] > v:
            out[j + 1] = out[j]
            j -= 1
        out[j + 1] = v


# ---------------------------------------------------------------------------
# Test functions (tests only)

def _test_stream(uint64_t seed, uint64_t stream, Py_ssize_t count):
    cdef fc_rng rng
    fc_rng_seed(&rng, seed, stream)
    return [fc_rng_next(&rng) for _ in range(count)]


def _test_uniform(uint64_t seed, uint64_t stream, double[::1] out):
    cdef fc_rng rng
    cdef Py_ssize_t i
    fc_rng_seed(&rng, seed, stream)
    for i in range(out.shape[0]):
        out[i] = fc_rng_uniform(&rng)


def _test_bounded(uint64_t seed, uint64_t stream, uint64_t bound, Py_ssize_t count):
    cdef fc_rng rng
    fc_rng_seed(&rng, seed, stream)
    return [fc_rng_bounded(&rng, bound) for _ in range(count)]


def _test_bootstrap(uint64_t seed, uint64_t stream, f, Py_ssize_t n, Py_ssize_t draws,
                    double[::1] out, double[::1] cum):
    cdef fc_rng rng
    cdef const double[::1] fv
    cdef const double *fp = NULL
    if f is not None:
        fv = f
        fp = &fv[0]
    fc_rng_seed(&rng, seed, stream)
    fc_bootstrap_counts(&rng, fp, n, draws, &out[0], &cum[0])


def _test_subset(uint64_t seed, uint64_t stream, int p, int k, int[::1] out, int[::1] tmp):
    cdef fc_rng rng
    fc_rng_seed(&rng, seed, stream)
    fc_choose_subset(&rng, p, k, &out[0], &tmp[0])
