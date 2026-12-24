/*
 * Fair scalar C baseline for deluair/creditloss-silicon.
 * Compiled with: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror
 *
 * Implements the EXACT same binary protocol (CLM1/CLMO/CLMP), exit codes (0..7),
 * TOCTOU-free aliasing guard (O_WRONLY|O_CREAT -> fstat64 -> compare (dev,ino)
 * -> ftruncate(0) -> write -> checked close), private input copy via read(),
 * post-compute finiteness guard, SplitMix64 + Xoshiro256** PRNG, Box-Muller
 * Gaussian draws, Vasicek ASRF + 32-pt Gauss-Legendre ES/UL, Multi-Factor
 * Gaussian Copula MC + Pass-2 Euler RC, Glasserman-Li (2005) Two-Step IS,
 * and ARM64 CNTVCT_EL0 / CNTFRQ_EL0 nanosecond timing.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN    0x314D4C43u
#define MAGIC_OUT   0x4F4D4C43u
#define MAGIC_PROBE 0x504D4C43u
#define VERSION_1   1u

#define FLAG_VASICEK 1u
#define FLAG_MC      2u
#define FLAG_IS      4u

#define MAX_OBLIGORS 100000u
#define MAX_FACTORS  8u
#define MAX_MC       2000000u
#define MAX_IS       2000000u
#define MAX_PROBE    1000000u

#define GOLDEN_GAMMA 0x9E3779B97F4A7C15ULL
#define STAGE_TAG_MC 0ULL
#define STAGE_TAG_IS 0xD1B54A32D192ED03ULL
#define TRIG_MAX_PROBE 524288.0
#define TWO_PI       6.283185307179586476925286766559
#define INV_SQRT2    0.70710678118654752440084436210485
#define INV_SQRT2PI  0.39894228040143267793994605993438

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t n_obligors;
    uint32_t n_factors;
    uint32_t n_mc;
    uint32_t n_is;
    uint32_t pad0;
    uint64_t seed;
    double alpha_99;
    double alpha_999;
    double is_threshold;
    double is_mu[8];
} InHeader;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t n_obligors;
    uint32_t n_factors;
    uint32_t n_mc;
    uint32_t n_is;
    uint32_t pad0;
    uint64_t ns_vasicek;
    uint64_t ns_mc;
    uint64_t ns_is;
    uint64_t ns_total;
    double f[32];
} OutHeader;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t op_id;
    uint32_t count;
    uint64_t ns_elapsed;
    uint64_t pad;
} ProbeHeader;

typedef struct {
    double L;
    double W;
} LWPair;

/* 16 positive nodes & weights of 32-point Gauss-Legendre on [-1, 1] */
static const double GL32_POS_X[16] = {
    0.048307665687738316235, 0.144471961582796493485,
    0.239287362252137074545, 0.331868602282127649780,
    0.421351276130635345364, 0.506899908932229390024,
    0.587715757240762329041, 0.663044266930215200975,
    0.732182118740289680387, 0.794483795967942406963,
    0.849367613732569970134, 0.896321155766052123965,
    0.934906075937739689171, 0.964762255587506430774,
    0.985611511545268335400, 0.997263861849481563545
};

static const double GL32_POS_W[16] = {
    0.096540088514727800565, 0.095638720079274859419,
    0.093844399080804565639, 0.091173878695763884713,
    0.087652093004403811143, 0.083311924226946755222,
    0.078193895787070306472, 0.072345794108848506225,
    0.065822222776361846838, 0.058684093478535547145,
    0.050998059262376176196, 0.042835898022226680657,
    0.034273862913021433103, 0.025392065309262059456,
    0.016274394730905670605, 0.007018610009470096600
};

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static inline uint64_t ticks_to_ns(uint64_t dt, uint64_t freq) {
    return (dt / freq) * 1000000000ULL + ((dt % freq) * 1000000000ULL) / freq;
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline double bits_to_f64(uint64_t b) {
    double d;
    memcpy(&d, &b, sizeof(d));
    return d;
}

static inline double norm_cdf(double z) {
    return 0.5 * erfc(-z * INV_SQRT2);
}

/* Acklam rational approximation + 1 Halley step (< 1 ULP) */
static double norm_ppf(double p) {
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    const double plo = 0.02425;
    double x;
    int upper = (p > 0.5);
    double pm = upper ? (1.0 - p) : p;
    if (pm < plo) {
        double q = sqrt(-2.0 * log(pm));
        x = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    } else {
        double q = pm - 0.5;
        double r = q * q;
        x = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
            (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    }
    /* One cancellation-free Halley refinement step on lower tail pm <= 0.5 */
    double e;
    if (pm >= 0.25) {
        /* Near 0.5: avoid 1.0 - erf cancellation via 0.5*erf(x/sqrt(2)) - (pm - 0.5) */
        e = 0.5 * erf(x * INV_SQRT2) - (pm - 0.5);
    } else {
        e = 0.5 * erfc(-x * INV_SQRT2) - pm;
    }
    double u = e * sqrt(TWO_PI) * exp(0.5 * x * x);
    x -= u / (1.0 + 0.5 * x * u);
    return upper ? -x : x;
}

static inline void xoshiro_seed(uint64_t s[4], uint64_t seed, uint64_t stage_tag, uint64_t idx) {
    uint64_t sm = seed ^ stage_tag ^ (idx * GOLDEN_GAMMA);
    for (int w = 0; w < 4; ++w) {
        sm += GOLDEN_GAMMA;
        uint64_t z = sm;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        s[w] = z ^ (z >> 31);
    }
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t xoshiro_next(uint64_t s[4]) {
    const uint64_t res = rotl64(s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return res;
}

static inline void box_muller_pair(uint64_t s[4], double *z0, double *z1) {
    uint64_t r1 = xoshiro_next(s);
    uint64_t r2 = xoshiro_next(s);
    double u1 = 2.0 - bits_to_f64(0x3FF0000000000000ULL | (r1 >> 12));
    double u2 = bits_to_f64(0x3FF0000000000000ULL | (r2 >> 12)) - 1.0;
    double rad = sqrt(-2.0 * log(u1));
    double ang = TWO_PI * u2;
    *z0 = rad * cos(ang);
    *z1 = rad * sin(ang);
}

static double quickselect_f64(double *arr, size_t n, size_t k) {
    size_t lo = 0, hi = n - 1;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        double pivot = arr[mid];
        size_t i = lo, j = hi;
        while (i <= j) {
            while (arr[i] < pivot) i++;
            while (arr[j] > pivot) j--;
            if (i <= j) {
                double tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
                i++;
                if (j == 0) break;
                j--;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return arr[k];
}

static int cmp_lw_desc(const void *a, const void *b) {
    const LWPair *pa = (const LWPair *)a;
    const LWPair *pb = (const LWPair *)b;
    if (pa->L > pb->L) return -1;
    if (pa->L < pb->L) return 1;
    return 0;
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < n) {
        ssize_t w = write(fd, p + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static int write_checked_output(int in_fd, const struct stat *st_in, const char *out_path,
                                const void *out_buf, size_t out_size) {
    /* Rule #1: O_WRONLY | O_CREAT (NO O_TRUNC!), fstat, aliasing check, then ftruncate(0) */
    int out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) return 7;
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        (void)close(out_fd);
        return 7;
    }
    if (st_out.st_dev == st_in->st_dev && st_out.st_ino == st_in->st_ino) {
        (void)close(out_fd);
        return 3;
    }
    if (ftruncate(out_fd, 0) != 0) {
        (void)close(out_fd);
        return 7;
    }
    if (write_all(out_fd, out_buf, out_size) != 0) {
        (void)close(out_fd);
        return 7;
    }
    if (close(out_fd) != 0) {
        return 7;
    }
    (void)in_fd;
    return 0;
}

static int run_probe(int in_fd, const struct stat *st_in, const char *out_path,
                     const uint8_t *in_buf, size_t in_size) {
    if (in_size < sizeof(ProbeHeader)) return 4;
    ProbeHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (hdr.version != VERSION_1 || hdr.op_id > 5u || hdr.count == 0u || hdr.count > MAX_PROBE ||
        hdr.ns_elapsed != 0ULL || hdr.pad != 0ULL) {
        return 4;
    }
    size_t expected = sizeof(ProbeHeader) + (size_t)hdr.count * sizeof(double);
    if (in_size != expected) return 4;

    const double *x = (const double *)(in_buf + sizeof(ProbeHeader));
    for (uint32_t i = 0; i < hdr.count; ++i) {
        if (!is_finite_f64(x[i])) return 5;
        if (hdr.op_id == 0u && x[i] <= 0.0) return 6;
        if (hdr.op_id == 1u && x[i] > 709.782712893384) return 6;
        if ((hdr.op_id == 2u || hdr.op_id == 3u) && fabs(x[i]) > TRIG_MAX_PROBE) return 6;
        if (hdr.op_id == 5u && (x[i] <= 0.0 || x[i] >= 1.0)) return 6;
    }

    uint8_t *out_buf = (uint8_t *)malloc(expected);
    if (!out_buf) return 7;
    double *y = (double *)(out_buf + sizeof(ProbeHeader));
    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();
    for (uint32_t i = 0; i < hdr.count; ++i) {
        switch (hdr.op_id) {
            case 0u: y[i] = log(x[i]); break;
            case 1u: y[i] = exp(x[i]); break;
            case 2u: y[i] = cos(x[i]); break;
            case 3u: y[i] = sin(x[i]); break;
            case 4u: y[i] = norm_cdf(x[i]); break;
            case 5u: y[i] = norm_ppf(x[i]); break;
            default: free(out_buf); return 4;
        }
    }
    uint64_t t1 = read_cntvct();
    for (uint32_t i = 0; i < hdr.count; ++i) {
        if (!is_finite_f64(y[i])) {
            free(out_buf);
            return 6;
        }
    }

    ProbeHeader ohdr = hdr;
    ohdr.ns_elapsed = ticks_to_ns(t1 - t0, freq);
    ohdr.pad = 0ULL;
    memcpy(out_buf, &ohdr, sizeof(ohdr));

    int rc = write_checked_output(in_fd, st_in, out_path, out_buf, expected);
    free(out_buf);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 2;
    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) {
        (void)close(in_fd);
        return 2;
    }
    if (st_in.st_size < 0 || (uint64_t)st_in.st_size > (256ULL * 1024ULL * 1024ULL)) {
        (void)close(in_fd);
        return 2;
    }
    size_t in_size = (size_t)st_in.st_size;
    if (in_size < 32) {
        (void)close(in_fd);
        return 4;
    }

    /* Rule #2: Read into private anonymous memory (eliminates mutable-mmap TOCTOU/SIGBUS) */
    uint8_t *in_buf = (uint8_t *)mmap(NULL, in_size, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) {
        (void)close(in_fd);
        return 2;
    }
    size_t got = 0;
    while (got < in_size) {
        ssize_t r = read(in_fd, in_buf + got, in_size - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            munmap(in_buf, in_size);
            (void)close(in_fd);
            return 2;
        }
        if (r == 0) {
            munmap(in_buf, in_size);
            (void)close(in_fd);
            return 2;
        }
        got += (size_t)r;
    }

    uint32_t magic;
    memcpy(&magic, in_buf, 4);
    if (magic == MAGIC_PROBE) {
        int rc = run_probe(in_fd, &st_in, argv[2], in_buf, in_size);
        munmap(in_buf, in_size);
        if (close(in_fd) != 0 && rc == 0) rc = 2;
        return rc;
    }
    if (magic != MAGIC_IN || in_size < sizeof(InHeader)) {
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 4;
    }

    InHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (hdr.version != VERSION_1 || hdr.flags == 0u || (hdr.flags & ~7u) != 0u ||
        hdr.n_obligors == 0u || hdr.n_obligors > MAX_OBLIGORS ||
        hdr.n_factors == 0u || hdr.n_factors > MAX_FACTORS ||
        hdr.n_mc > MAX_MC || hdr.n_is > MAX_IS || hdr.pad0 != 0u) {
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 4;
    }
    if ((hdr.flags & FLAG_MC) && (hdr.n_mc < 16u || (hdr.n_mc & 7u) != 0u)) {
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 4;
    }
    if ((hdr.flags & FLAG_IS) && (hdr.n_is < 16u || (hdr.n_is & 7u) != 0u)) {
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 4;
    }

    const size_t N = hdr.n_obligors;
    const size_t K = hdr.n_factors;
    const size_t expected_in = sizeof(InHeader) + (3u + K) * N * sizeof(double);
    if (in_size != expected_in) {
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 4;
    }

    /* Validate header floats */
    if (!is_finite_f64(hdr.alpha_99) || !is_finite_f64(hdr.alpha_999) ||
        !is_finite_f64(hdr.is_threshold)) {
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 5;
    }
    for (size_t k = 0; k < 8; ++k) {
        if (!is_finite_f64(hdr.is_mu[k])) {
            munmap(in_buf, in_size);
            (void)close(in_fd);
            return 5;
        }
        if (k >= K) {
            uint64_t mbits;
            memcpy(&mbits, &hdr.is_mu[k], sizeof(mbits));
            if (mbits != 0ULL) {
                munmap(in_buf, in_size);
                (void)close(in_fd);
                return 4;
            }
        }
        if (k < K && fabs(hdr.is_mu[k]) > 12.0) {
            munmap(in_buf, in_size);
            (void)close(in_fd);
            return 6;
        }
    }
    if (hdr.alpha_99 <= 0.5 || hdr.alpha_99 >= 0.99999 ||
        hdr.alpha_999 <= hdr.alpha_99 || hdr.alpha_999 >= 0.999999) {
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 6;
    }

    const double *ead = (const double *)(in_buf + sizeof(InHeader));
    const double *lgd = ead + N;
    const double *pd  = lgd + N;
    const double *loadings = pd + N;

    /* Validate all payload inputs */
    for (size_t i = 0; i < (3u + K) * N; ++i) {
        if (!is_finite_f64(ead[i])) {
            munmap(in_buf, in_size);
            (void)close(in_fd);
            return 5;
        }
    }

    double *c = (double *)malloc(N * sizeof(double));
    double *d_vec = (double *)malloc(N * sizeof(double));
    double *sqrt_rho = (double *)malloc(N * sizeof(double));
    double *b_vec = (double *)malloc(N * sizeof(double));
    double *d_over_b = (double *)malloc(N * sizeof(double));
    double *a_tilde = (double *)malloc(K * N * sizeof(double));
    if (!c || !d_vec || !sqrt_rho || !b_vec || !d_over_b || !a_tilde) {
        free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 7;
    }

    double total_ead = 0.0, total_el_cap = 0.0, c_max = 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (ead[i] <= 0.0 || lgd[i] <= 0.0 || lgd[i] > 1.0 ||
            pd[i] <= 1e-12 || pd[i] >= 1.0 - 1e-12) {
            free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
            munmap(in_buf, in_size);
            (void)close(in_fd);
            return 6;
        }
        double rho_i = 0.0;
        for (size_t k = 0; k < K; ++k) {
            double ak = loadings[k * N + i];
            rho_i += ak * ak;
        }
        if (rho_i <= 0.0 || rho_i >= 1.0) {
            free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
            munmap(in_buf, in_size);
            (void)close(in_fd);
            return 6;
        }
        c[i] = ead[i] * lgd[i];
        total_ead += ead[i];
        total_el_cap += c[i];
        if (c[i] > c_max) c_max = c[i];
        sqrt_rho[i] = sqrt(rho_i);
        b_vec[i] = sqrt(1.0 - rho_i);
    }
    if (!is_finite_f64(total_ead) || !is_finite_f64(total_el_cap)) {
        free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 6;
    }
    if ((hdr.flags & (FLAG_MC | FLAG_IS)) &&
        (hdr.is_threshold <= 0.0 || hdr.is_threshold >= total_el_cap)) {
        free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 6;
    }

    size_t out_size = sizeof(OutHeader) + 6u * N * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_size);
    double *L_raw  = (hdr.flags & FLAG_MC) ? (double *)malloc(hdr.n_mc * sizeof(double)) : NULL;
    double *L_work = (hdr.flags & FLAG_MC) ? (double *)malloc(hdr.n_mc * sizeof(double)) : NULL;
    double *p_cond = (hdr.flags & FLAG_IS) ? (double *)malloc(N * sizeof(double)) : NULL;
    double *q_cond = (hdr.flags & FLAG_IS) ? (double *)malloc(N * sizeof(double)) : NULL;
    uint8_t *defs  = (hdr.flags & FLAG_IS) ? (uint8_t *)malloc(N) : NULL;
    LWPair *pairs  = (hdr.flags & FLAG_IS) ? (LWPair *)malloc(hdr.n_is * sizeof(LWPair)) : NULL;
    if (!out_buf ||
        ((hdr.flags & FLAG_MC) && (!L_raw || !L_work)) ||
        ((hdr.flags & FLAG_IS) && (!p_cond || !q_cond || !defs || !pairs))) {
        free(L_raw); free(L_work); free(p_cond); free(q_cond); free(defs); free(pairs);
        free(out_buf);
        free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
        munmap(in_buf, in_size);
        (void)close(in_fd);
        return 7;
    }

    /* Pre-touch scratch & output pages symmetrically before timing (matches ARM64!) */
    memset(out_buf, 0, out_size);
    if (hdr.flags & FLAG_MC) {
        memset(L_raw, 0, hdr.n_mc * sizeof(double));
        memset(L_work, 0, hdr.n_mc * sizeof(double));
    }
    if (hdr.flags & FLAG_IS) {
        memset(p_cond, 0, N * sizeof(double));
        memset(q_cond, 0, N * sizeof(double));
        memset(defs, 0, N);
        memset(pairs, 0, hdr.n_is * sizeof(LWPair));
    }

    OutHeader *oh = (OutHeader *)out_buf;
    double *vas_el_i      = (double *)(out_buf + sizeof(OutHeader));
    double *vas_var999_i  = vas_el_i + N;
    double *vas_es999_i   = vas_var999_i + N;
    double *mc_rc_es99_i  = vas_es999_i + N;
    double *mc_rc_es999_i = mc_rc_es99_i + N;
    double *is_rc_tail_i  = mc_rc_es999_i + N;

    uint64_t freq = read_cntfrq();
    uint64_t t_total_0 = read_cntvct();

    /* Precompute d_i, d_i/b_i, a_{i,k}/b_i (obligor-major for cache locality) */
    for (size_t i = 0; i < N; ++i) {
        d_vec[i] = norm_ppf(pd[i]);
        double inv_b = 1.0 / b_vec[i];
        d_over_b[i] = d_vec[i] * inv_b;
        for (size_t k = 0; k < K; ++k) {
            a_tilde[i * K + k] = loadings[k * N + i] * inv_b;
        }
    }

    /* --- Stage 1: Exact Analytic Vasicek ASRF + 32-pt GL ES & 64-pt GL UL --- */
    uint64_t t_s1_0 = read_cntvct();
    double vas_el = 0.0, vas_ul = 0.0, vas_var_99 = 0.0, vas_var_999 = 0.0;
    double vas_es_99 = 0.0, vas_es_999 = 0.0;

    if (hdr.flags & FLAG_VASICEK) {
        double z99 = norm_ppf(hdr.alpha_99);
        double z999 = norm_ppf(hdr.alpha_999);
        double half_w = 4.25;
        double inv_tail99 = 1.0 / (1.0 - hdr.alpha_99);
        double inv_tail999 = 1.0 / (1.0 - hdr.alpha_999);

        double zq99[32], wq99[32], zq999[32], wq999[32];
        for (int q = 0; q < 16; ++q) {
            double x = GL32_POS_X[q], w = GL32_POS_W[q];
            double z99_p  = (z99 + half_w) + half_w * x;
            double z99_m  = (z99 + half_w) - half_w * x;
            zq99[2*q]     = z99_m;
            wq99[2*q]     = half_w * w * INV_SQRT2PI * exp(-0.5 * z99_m * z99_m) * inv_tail99;
            zq99[2*q + 1] = z99_p;
            wq99[2*q + 1] = half_w * w * INV_SQRT2PI * exp(-0.5 * z99_p * z99_p) * inv_tail99;

            double z999_p  = (z999 + half_w) + half_w * x;
            double z999_m  = (z999 + half_w) - half_w * x;
            zq999[2*q]     = z999_m;
            wq999[2*q]     = half_w * w * INV_SQRT2PI * exp(-0.5 * z999_m * z999_m) * inv_tail999;
            zq999[2*q + 1] = z999_p;
            wq999[2*q + 1] = half_w * w * INV_SQRT2PI * exp(-0.5 * z999_p * z999_p) * inv_tail999;
        }

        for (size_t i = 0; i < N; ++i) {
            double sr_over_b = sqrt_rho[i] / b_vec[i];
            vas_el_i[i] = c[i] * pd[i];
            vas_el += vas_el_i[i];

            vas_var_99 += c[i] * norm_cdf(d_over_b[i] + sr_over_b * z99);
            vas_var999_i[i] = c[i] * norm_cdf(d_over_b[i] + sr_over_b * z999);
            vas_var_999 += vas_var999_i[i];

            double es99_p = 0.0, es999_p = 0.0;
            for (int q = 0; q < 32; ++q) {
                es99_p  += wq99[q]  * norm_cdf(d_over_b[i] + sr_over_b * zq99[q]);
                es999_p += wq999[q] * norm_cdf(d_over_b[i] + sr_over_b * zq999[q]);
            }
            vas_es_99 += c[i] * es99_p;
            vas_es999_i[i] = c[i] * es999_p;
            vas_es_999 += vas_es999_i[i];
        }

        /* 64-pt composite Gauss-Legendre on [-8.5, 0] U [0, 8.5] for exact ASRF UL */
        double e_l2 = 0.0;
        for (int half = 0; half < 2; ++half) {
            double ctr = (half == 0) ? -half_w : half_w;
            for (int q = 0; q < 16; ++q) {
                double xs[2] = { ctr - half_w * GL32_POS_X[q], ctr + half_w * GL32_POS_X[q] };
                for (int sgn = 0; sgn < 2; ++sgn) {
                    double z = xs[sgn];
                    double w = half_w * GL32_POS_W[q] * INV_SQRT2PI * exp(-0.5 * z * z);
                    double Lz = 0.0;
                    for (size_t i = 0; i < N; ++i) {
                        Lz += c[i] * norm_cdf(d_over_b[i] + (sqrt_rho[i] / b_vec[i]) * z);
                    }
                    e_l2 += w * Lz * Lz;
                }
            }
        }
        double var_vas = e_l2 - vas_el * vas_el;
        vas_ul = (var_vas > 0.0) ? sqrt(var_vas) : 0.0;
    }
    uint64_t t_s1_1 = read_cntvct();

    /* --- Stage 2: Multi-Factor Gaussian Copula Crude MC + Pass-2 Euler RC --- */
    uint64_t t_s2_0 = read_cntvct();
    double mc_el = 0.0, mc_ul = 0.0, mc_var_99 = 0.0, mc_var_999 = 0.0;
    double mc_es_99 = 0.0, mc_es_999 = 0.0;
    double mc_tail_prob_x = 0.0, mc_tail_se_x = 0.0, mc_tail_es_x = 0.0;
    double mc_es99_rc_sum = 0.0, mc_es999_rc_sum = 0.0;

    if (hdr.flags & FLAG_MC) {
        const size_t M = hdr.n_mc;
        double sum_L = 0.0, sum_L2 = 0.0, sum_Lx = 0.0;
        uint64_t n_x = 0;
        double Z[8];

        for (size_t m = 0; m < M; ++m) {
            uint64_t st[4];
            xoshiro_seed(st, hdr.seed, STAGE_TAG_MC, (uint64_t)m);
            for (size_t k = 0; k < K; k += 2) {
                double z0, z1;
                box_muller_pair(st, &z0, &z1);
                Z[k] = z0;
                if (k + 1 < K) Z[k + 1] = z1;
            }
            double loss = 0.0;
            for (size_t i = 0; i < N; i += 2) {
                double e0, e1;
                box_muller_pair(st, &e0, &e1);
                double dot0 = 0.0;
                const double *at0 = a_tilde + i * K;
                for (size_t k = 0; k < K; ++k) dot0 += at0[k] * Z[k];
                if (e0 <= d_over_b[i] - dot0) loss += c[i];
                if (i + 1 < N) {
                    double dot1 = 0.0;
                    const double *at1 = a_tilde + (i + 1) * K;
                    for (size_t k = 0; k < K; ++k) dot1 += at1[k] * Z[k];
                    if (e1 <= d_over_b[i + 1] - dot1) loss += c[i + 1];
                }
            }
            L_raw[m] = loss;
            L_work[m] = loss;
            sum_L += loss;
            sum_L2 += loss * loss;
            if (loss > hdr.is_threshold) {
                n_x++;
                sum_Lx += loss;
            }
        }

        mc_el = sum_L / (double)M;
        double v_mc = (sum_L2 / (double)M) - mc_el * mc_el;
        mc_ul = (v_mc > 0.0) ? sqrt(v_mc) : 0.0;

        size_t k99 = (size_t)(hdr.alpha_99 * (double)M);
        if (k99 >= M) k99 = M - 1;
        size_t k999 = (size_t)(hdr.alpha_999 * (double)M);
        if (k999 >= M) k999 = M - 1;
        mc_var_99 = quickselect_f64(L_work, M, k99);
        mc_var_999 = quickselect_f64(L_work, M, k999);

        mc_tail_prob_x = (double)n_x / (double)M;
        mc_tail_se_x = sqrt(mc_tail_prob_x * (1.0 - mc_tail_prob_x) / (double)M);
        mc_tail_es_x = (n_x > 0) ? (sum_Lx / (double)n_x) : 0.0;

        /* Exact Acerbi-Tasche (2002) discrete ES & boundary-prorated Euler RC */
        uint64_t n99_gt = 0, n99_eq = 0, n999_gt = 0, n999_eq = 0;
        double sum_gt99 = 0.0, sum_gt999 = 0.0;
        for (size_t m = 0; m < M; ++m) {
            double lm = L_raw[m];
            if (lm > mc_var_99) { n99_gt++; sum_gt99 += lm; }
            else if (lm == mc_var_99) { n99_eq++; }
            if (lm > mc_var_999) { n999_gt++; sum_gt999 += lm; }
            else if (lm == mc_var_999) { n999_eq++; }
        }
        double rem99 = (double)M * (1.0 - hdr.alpha_99) - (double)n99_gt;
        if (rem99 < 0.0) rem99 = 0.0;
        if (rem99 > (double)n99_eq) rem99 = (double)n99_eq;
        double theta99 = (n99_eq > 0) ? (rem99 / (double)n99_eq) : 0.0;
        double eff99 = (double)n99_gt + rem99;
        mc_es_99 = (eff99 > 0.0) ? ((sum_gt99 + rem99 * mc_var_99) / eff99) : 0.0;

        double rem999 = (double)M * (1.0 - hdr.alpha_999) - (double)n999_gt;
        if (rem999 < 0.0) rem999 = 0.0;
        if (rem999 > (double)n999_eq) rem999 = (double)n999_eq;
        double theta999 = (n999_eq > 0) ? (rem999 / (double)n999_eq) : 0.0;
        double eff999 = (double)n999_gt + rem999;
        mc_es_999 = (eff999 > 0.0) ? ((sum_gt999 + rem999 * mc_var_999) / eff999) : 0.0;

        /* Pass 2: replay ONLY tail scenarios L_raw[m] >= mc_var_99 with exact boundary weights */
        for (size_t m = 0; m < M; ++m) {
            double lm = L_raw[m];
            if (lm < mc_var_99) continue;
            double w99 = (lm > mc_var_99) ? 1.0 : theta99;
            double w999 = (lm > mc_var_999) ? 1.0 : ((lm == mc_var_999) ? theta999 : 0.0);
            uint64_t st[4];
            xoshiro_seed(st, hdr.seed, STAGE_TAG_MC, (uint64_t)m);
            for (size_t k = 0; k < K; k += 2) {
                double z0, z1;
                box_muller_pair(st, &z0, &z1);
                Z[k] = z0;
                if (k + 1 < K) Z[k + 1] = z1;
            }
            for (size_t i = 0; i < N; i += 2) {
                double e0, e1;
                box_muller_pair(st, &e0, &e1);
                double dot0 = 0.0;
                const double *at0 = a_tilde + i * K;
                for (size_t k = 0; k < K; ++k) dot0 += at0[k] * Z[k];
                if (e0 <= d_over_b[i] - dot0) {
                    mc_rc_es99_i[i] += c[i] * w99;
                    if (w999 > 0.0) mc_rc_es999_i[i] += c[i] * w999;
                }
                if (i + 1 < N) {
                    double dot1 = 0.0;
                    const double *at1 = a_tilde + (i + 1) * K;
                    for (size_t k = 0; k < K; ++k) dot1 += at1[k] * Z[k];
                    if (e1 <= d_over_b[i + 1] - dot1) {
                        mc_rc_es99_i[i + 1] += c[i + 1] * w99;
                        if (w999 > 0.0) mc_rc_es999_i[i + 1] += c[i + 1] * w999;
                    }
                }
            }
        }
        for (size_t i = 0; i < N; ++i) {
            if (eff99 > 0.0) mc_rc_es99_i[i] /= eff99;
            if (eff999 > 0.0) mc_rc_es999_i[i] /= eff999;
            mc_es99_rc_sum += mc_rc_es99_i[i];
            mc_es999_rc_sum += mc_rc_es999_i[i];
        }
    }
    uint64_t t_s2_1 = read_cntvct();

    /* --- Stage 3: Glasserman-Li (2005) Two-Step Importance Sampling --- */
    uint64_t t_s3_0 = read_cntvct();
    double is_tail_prob_x = 0.0, is_tail_se_x = 0.0, is_tail_es_x = 0.0;
    double is_vrf = 0.0, is_ess = 0.0, is_mean_theta = 0.0, is_hit_rate = 0.0;
    double is_var_99 = 0.0, is_var_999 = 0.0, is_es_99 = 0.0, is_es_999 = 0.0;
    double is_tail_es_rc_sum = 0.0;

    if (hdr.flags & FLAG_IS) {
        const size_t Mis = hdr.n_is;

        double half_mu2 = 0.0;
        for (size_t k = 0; k < K; ++k) half_mu2 += 0.5 * hdr.is_mu[k] * hdr.is_mu[k];
        double theta_max = 50.0 / (c_max > 1e-12 ? c_max : 1e-12);
        double sum_w_hit = 0.0, sum_w2_hit = 0.0, sum_wl_hit = 0.0, sum_theta = 0.0;
        uint64_t n_hits = 0;
        double Z[8];

        for (size_t m = 0; m < Mis; ++m) {
            uint64_t st[4];
            xoshiro_seed(st, hdr.seed, STAGE_TAG_IS, (uint64_t)m);
            for (size_t k = 0; k < K; k += 2) {
                double z0, z1;
                box_muller_pair(st, &z0, &z1);
                Z[k] = z0 + hdr.is_mu[k];
                if (k + 1 < K) Z[k + 1] = z1 + hdr.is_mu[k + 1];
            }
            double log_wz = half_mu2;
            for (size_t k = 0; k < K; ++k) log_wz -= hdr.is_mu[k] * Z[k];

            double mu_l = 0.0;
            for (size_t i = 0; i < N; ++i) {
                double dot = 0.0;
                const double *at = a_tilde + i * K;
                for (size_t k = 0; k < K; ++k) dot += at[k] * Z[k];
                double pi = norm_cdf(d_over_b[i] - dot);
                p_cond[i] = pi;
                mu_l += c[i] * pi;
            }

            double theta = 0.0, psi = 0.0;
            if (mu_l < hdr.is_threshold) {
                for (int it = 0; it < 12; ++it) {
                    double d1 = 0.0, d2 = 0.0;
                    for (size_t i = 0; i < N; ++i) {
                        double ec = exp(theta * c[i]);
                        double pi = p_cond[i];
                        double qi = (pi * ec) / (1.0 + pi * (ec - 1.0));
                        q_cond[i] = qi;
                        double cqi = c[i] * qi;
                        d1 += cqi;
                        d2 += cqi * c[i] * (1.0 - qi);
                    }
                    double err = d1 - hdr.is_threshold;
                    if (fabs(err) <= 1e-10 * hdr.is_threshold) break;
                    if (d2 <= 1e-30) break;
                    double tnew = theta - err / d2;
                    if (tnew < 0.0) tnew = 0.5 * theta;
                    else if (tnew > theta_max) tnew = theta_max;
                    theta = tnew;
                }
                for (size_t i = 0; i < N; ++i) {
                    double ec = exp(theta * c[i]);
                    double pi = p_cond[i];
                    double den = 1.0 + pi * (ec - 1.0);
                    q_cond[i] = (pi * ec) / den;
                    psi += log(den);
                }
            } else {
                memcpy(q_cond, p_cond, N * sizeof(double));
            }
            sum_theta += theta;

            double loss = 0.0;
            for (size_t i = 0; i < N; ++i) {
                uint64_t r = xoshiro_next(st);
                double u = bits_to_f64(0x3FF0000000000000ULL | (r >> 12)) - 1.0;
                if (u < q_cond[i]) {
                    defs[i] = 1;
                    loss += c[i];
                } else {
                    defs[i] = 0;
                }
            }
            double w_m = exp(log_wz - theta * loss + psi);
            pairs[m].L = loss;
            pairs[m].W = w_m;
            if (loss > hdr.is_threshold) {
                n_hits++;
                sum_w_hit += w_m;
                sum_w2_hit += w_m * w_m;
                sum_wl_hit += w_m * loss;
                for (size_t i = 0; i < N; ++i) {
                    if (defs[i]) is_rc_tail_i[i] += w_m * c[i];
                }
            }
        }

        is_tail_prob_x = sum_w_hit / (double)Mis;
        double var_y = (sum_w2_hit / (double)Mis) - is_tail_prob_x * is_tail_prob_x;
        if (var_y < 0.0) var_y = 0.0;
        is_tail_se_x = sqrt(var_y / (double)Mis);
        if (sum_w_hit > 0.0) {
            is_tail_es_x = sum_wl_hit / sum_w_hit;
            for (size_t i = 0; i < N; ++i) {
                is_rc_tail_i[i] /= sum_w_hit;
                is_tail_es_rc_sum += is_rc_tail_i[i];
            }
            is_ess = (sum_w_hit * sum_w_hit) / (sum_w2_hit > 1e-300 ? sum_w2_hit : 1e-300);
        }
        if (is_tail_se_x > 0.0 && is_tail_prob_x > 0.0 && is_tail_prob_x < 1.0) {
            double crude_var = is_tail_prob_x * (1.0 - is_tail_prob_x) / (double)Mis;
            is_vrf = crude_var / (is_tail_se_x * is_tail_se_x);
        }
        is_mean_theta = sum_theta / (double)Mis;
        is_hit_rate = (double)n_hits / (double)Mis;

        /* Exact Acerbi-Tasche (2002) weighted IS VaR & boundary-prorated ES */
        qsort(pairs, Mis, sizeof(LWPair), cmp_lw_desc);
        double alphas[2] = {hdr.alpha_99, hdr.alpha_999};
        double vars[2] = {0.0, 0.0}, ess[2] = {0.0, 0.0};
        for (int qi = 0; qi < 2; ++qi) {
            double target_w = (double)Mis * (1.0 - alphas[qi]);
            double cum_w = 0.0;
            size_t idx = Mis - 1;
            for (size_t j = 0; j < Mis; ++j) {
                cum_w += pairs[j].W;
                if (cum_w >= target_w) { idx = j; break; }
            }
            double var_val = pairs[idx].L;
            double w_gt = 0.0, wl_gt = 0.0, w_eq = 0.0;
            for (size_t j = 0; j < Mis; ++j) {
                if (pairs[j].L < var_val) break;
                if (pairs[j].L > var_val) {
                    w_gt += pairs[j].W;
                    wl_gt += pairs[j].W * pairs[j].L;
                } else {
                    w_eq += pairs[j].W;
                }
            }
            double rem_w = target_w - w_gt;
            if (rem_w < 0.0) rem_w = 0.0;
            if (rem_w > w_eq) rem_w = w_eq;
            double eff_w = w_gt + rem_w;
            vars[qi] = var_val;
            ess[qi] = (eff_w > 0.0) ? ((wl_gt + var_val * rem_w) / eff_w) : var_val;
        }
        is_var_99 = vars[0]; is_es_99 = ess[0];
        is_var_999 = vars[1]; is_es_999 = ess[1];
    }
    uint64_t t_s3_1 = read_cntvct();
    uint64_t t_total_1 = read_cntvct();

    oh->magic = MAGIC_OUT;
    oh->version = VERSION_1;
    oh->flags = hdr.flags;
    oh->n_obligors = hdr.n_obligors;
    oh->n_factors = hdr.n_factors;
    oh->n_mc = hdr.n_mc;
    oh->n_is = hdr.n_is;
    oh->pad0 = 0u;
    oh->ns_vasicek = ticks_to_ns(t_s1_1 - t_s1_0, freq);
    oh->ns_mc      = ticks_to_ns(t_s2_1 - t_s2_0, freq);
    oh->ns_is      = ticks_to_ns(t_s3_1 - t_s3_0, freq);
    oh->ns_total   = ticks_to_ns(t_total_1 - t_total_0, freq);

    oh->f[0] = vas_el;       oh->f[1] = vas_ul;
    oh->f[2] = vas_var_99;   oh->f[3] = vas_var_999;
    oh->f[4] = vas_es_99;    oh->f[5] = vas_es_999;
    oh->f[6] = mc_el;        oh->f[7] = mc_ul;
    oh->f[8] = mc_var_99;    oh->f[9] = mc_var_999;
    oh->f[10] = mc_es_99;    oh->f[11] = mc_es_999;
    oh->f[12] = mc_tail_prob_x; oh->f[13] = mc_tail_se_x; oh->f[14] = mc_tail_es_x;
    oh->f[15] = is_tail_prob_x; oh->f[16] = is_tail_se_x; oh->f[17] = is_tail_es_x;
    oh->f[18] = is_vrf;         oh->f[19] = is_ess;
    oh->f[20] = is_mean_theta;  oh->f[21] = is_hit_rate;
    oh->f[22] = is_var_99;      oh->f[23] = is_var_999;
    oh->f[24] = is_es_99;       oh->f[25] = is_es_999;
    oh->f[26] = total_ead;      oh->f[27] = total_el_cap;
    oh->f[28] = ((hdr.flags & FLAG_VASICEK) && (hdr.flags & FLAG_MC)) ? (mc_var_999 - vas_var_999) : 0.0;
    oh->f[29] = mc_es99_rc_sum;
    oh->f[30] = mc_es999_rc_sum;
    oh->f[31] = is_tail_es_rc_sum;

    /* Rule #3: Post-Compute Output Finiteness Guard on ALL scalars & arrays */
    for (int i = 0; i < 32; ++i) {
        if (!is_finite_f64(oh->f[i])) {
            free(L_raw); free(L_work); free(p_cond); free(q_cond); free(defs); free(pairs);
            free(out_buf);
            free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
            munmap(in_buf, in_size); (void)close(in_fd);
            return 6;
        }
    }
    const double *out_arr = (const double *)(out_buf + sizeof(OutHeader));
    for (size_t i = 0; i < 6u * N; ++i) {
        if (!is_finite_f64(out_arr[i])) {
            free(L_raw); free(L_work); free(p_cond); free(q_cond); free(defs); free(pairs);
            free(out_buf);
            free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
            munmap(in_buf, in_size); (void)close(in_fd);
            return 6;
        }
    }

    int rc = write_checked_output(in_fd, &st_in, argv[2], out_buf, out_size);
    free(L_raw); free(L_work); free(p_cond); free(q_cond); free(defs); free(pairs);
    free(out_buf);
    free(c); free(d_vec); free(sqrt_rho); free(b_vec); free(d_over_b); free(a_tilde);
    munmap(in_buf, in_size);
    if (close(in_fd) != 0 && rc == 0) rc = 2;
    return rc;
}
