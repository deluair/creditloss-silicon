/*
 * Fair explicit ARM64+NEON intrinsics C baseline for deluair/creditloss-silicon.
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror
 *
 * Strict IEEE-754 (no -ffast-math), zero inline assembly for compute (only
 * CNTVCT_EL0 / CNTFRQ_EL0 hardware timer reads matching the ARM64 binary).
 * Uses <arm_neon.h> FP64 NEON (.2d) vectorized Estrin log, split-k exp,
 * Estrin sincos, Cody erfc/Phi, GPR Xoshiro256** (running on integer ALU ports
 * in parallel with NEON Box-Muller without LLVM mul.<2 x i64> scalarization),
 * factored per-stage functions with restrict pointers, and by-value inlined
 * multi-vector NEON helpers to eliminate AAPCS64 Q-register stack spills.
 */

#include <arm_neon.h>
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

#define FORCE_INLINE static inline __attribute__((always_inline))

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

typedef struct {
    uint64_t s0, s1, s2, s3;
} Xo1;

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

FORCE_INLINE uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

FORCE_INLINE uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

FORCE_INLINE uint64_t ticks_to_ns(uint64_t dt, uint64_t freq) {
    return (dt / freq) * 1000000000ULL + ((dt % freq) * 1000000000ULL) / freq;
}

FORCE_INLINE int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

/* --- Pure-C GPR Xoshiro256** (executes on integer ports in parallel with NEON FP64) --- */

FORCE_INLINE uint64_t splitmix64_next(uint64_t *sm) {
    *sm += GOLDEN_GAMMA;
    uint64_t z = *sm;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

FORCE_INLINE void xo1_seed(Xo1 *st, uint64_t seed, uint64_t tag, uint64_t idx) {
    uint64_t sm = seed ^ tag ^ (idx * GOLDEN_GAMMA);
    st->s0 = splitmix64_next(&sm);
    st->s1 = splitmix64_next(&sm);
    st->s2 = splitmix64_next(&sm);
    st->s3 = splitmix64_next(&sm);
}

FORCE_INLINE uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

FORCE_INLINE uint64_t xo1_next(Xo1 *st) {
    uint64_t s1 = st->s1;
    uint64_t res = rotl64(s1 * 5ULL, 7) * 9ULL;
    uint64_t t = s1 << 17;
    st->s2 ^= st->s0;
    st->s3 ^= s1;
    st->s1 ^= st->s2;
    st->s0 ^= st->s3;
    st->s2 ^= t;
    st->s3 = rotl64(st->s3, 45);
    return res;
}

/* --- Vectorized NEON FP64 Transcendentals (Estrin, Subnormal-Safe, Split-k) --- */

FORCE_INLINE float64x2_t neon_log_2d(float64x2_t x) {
    const float64x2_t dbl_min = vdupq_n_f64(2.22507385850720138309e-308);
    const float64x2_t two54   = vdupq_n_f64(18014398509481984.0);
    uint64x2_t sub_mask = vcltq_f64(x, dbl_min);
    float64x2_t x_adj = vbslq_f64(sub_mask, vmulq_f64(x, two54), x);

    int64x2_t bits = vreinterpretq_s64_f64(x_adj);
    int64x2_t e = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(vreinterpretq_u64_s64(bits), 52)),
                            vdupq_n_s64(1023));
    int64x2_t sub_adj = vandq_s64(vreinterpretq_s64_u64(sub_mask), vdupq_n_s64(54));
    e = vsubq_s64(e, sub_adj);

    uint64x2_t mant_bits = vorrq_u64(
        vandq_u64(vreinterpretq_u64_s64(bits), vdupq_n_u64(0x000FFFFFFFFFFFFFULL)),
        vdupq_n_u64(0x3FF0000000000000ULL));
    float64x2_t m = vreinterpretq_f64_u64(mant_bits);

    uint64x2_t gt_sq2 = vcgeq_f64(m, vdupq_n_f64(1.41421356237309504880));
    m = vbslq_f64(gt_sq2, vmulq_f64(m, vdupq_n_f64(0.5)), m);
    e = vsubq_s64(e, vreinterpretq_s64_u64(gt_sq2));

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t u = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t u2 = vmulq_f64(u, u);
    float64x2_t u4 = vmulq_f64(u2, u2);
    float64x2_t u8 = vmulq_f64(u4, u4);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), u2, vdupq_n_f64(1.0 / 5.0));
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), u2, vdupq_n_f64(1.0 / 9.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), u2, vdupq_n_f64(1.0 / 13.0));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), u2, vdupq_n_f64(1.0 / 17.0));
    float64x2_t p8  = vdupq_n_f64(1.0 / 19.0);

    float64x2_t q0 = vfmaq_f64(p01, u4, p23);
    float64x2_t q1 = vfmaq_f64(p45, u4, p67);
    float64x2_t q2 = vfmaq_f64(q1, u8, p8);
    float64x2_t poly_tail = vfmaq_f64(q0, u8, q2);

    float64x2_t ef = vcvtq_f64_s64(e);
    float64x2_t t = vmulq_f64(vdupq_n_f64(2.0), u);
    float64x2_t res = vfmaq_f64(t, vmulq_f64(t, u2), poly_tail);
    res = vfmaq_f64(res, ef, vdupq_n_f64(1.90821492927058770002e-10));
    res = vfmaq_f64(res, ef, vdupq_n_f64(0.693147180369123816490));
    return res;
}

/* 2x-interleaved normal-only log (for guaranteed normal inputs >= 1.0, overlaps both fdiv.2d) */
FORCE_INLINE float64x2x2_t neon_log_norm_2x(float64x2_t xa, float64x2_t xb) {
    uint64x2_t ua_b = vreinterpretq_u64_f64(xa), ub_b = vreinterpretq_u64_f64(xb);
    int64x2_t bias = vdupq_n_s64(1023);
    int64x2_t ea = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(ua_b, 52)), bias);
    int64x2_t eb = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(ub_b, 52)), bias);
    uint64x2_t mmask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    uint64x2_t one_bits = vdupq_n_u64(0x3FF0000000000000ULL);
    float64x2_t ma = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(ua_b, mmask), one_bits));
    float64x2_t mb = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(ub_b, mmask), one_bits));

    float64x2_t sq2 = vdupq_n_f64(1.41421356237309504880), half = vdupq_n_f64(0.5);
    uint64x2_t ga = vcgeq_f64(ma, sq2), gb = vcgeq_f64(mb, sq2);
    ma = vbslq_f64(ga, vmulq_f64(ma, half), ma);
    mb = vbslq_f64(gb, vmulq_f64(mb, half), mb);
    ea = vsubq_s64(ea, vreinterpretq_s64_u64(ga));
    eb = vsubq_s64(eb, vreinterpretq_s64_u64(gb));

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t ua = vdivq_f64(vsubq_f64(ma, one), vaddq_f64(ma, one));
    float64x2_t ub = vdivq_f64(vsubq_f64(mb, one), vaddq_f64(mb, one));
    float64x2_t efa = vcvtq_f64_s64(ea), efb = vcvtq_f64_s64(eb);

    float64x2_t ua2 = vmulq_f64(ua, ua), ub2 = vmulq_f64(ub, ub);
    float64x2_t ua4 = vmulq_f64(ua2, ua2), ub4 = vmulq_f64(ub2, ub2);
    float64x2_t ua8 = vmulq_f64(ua4, ua4), ub8 = vmulq_f64(ub4, ub4);

    float64x2_t c3 = vdupq_n_f64(1.0 / 3.0), c5 = vdupq_n_f64(1.0 / 5.0);
    float64x2_t c7 = vdupq_n_f64(1.0 / 7.0), c9 = vdupq_n_f64(1.0 / 9.0);
    float64x2_t c11 = vdupq_n_f64(1.0 / 11.0), c13 = vdupq_n_f64(1.0 / 13.0);
    float64x2_t c15 = vdupq_n_f64(1.0 / 15.0), c17 = vdupq_n_f64(1.0 / 17.0), c19 = vdupq_n_f64(1.0 / 19.0);

    float64x2_t q0a = vfmaq_f64(vfmaq_f64(c3, ua2, c5), ua4, vfmaq_f64(c7, ua2, c9));
    float64x2_t q0b = vfmaq_f64(vfmaq_f64(c3, ub2, c5), ub4, vfmaq_f64(c7, ub2, c9));
    float64x2_t q1a = vfmaq_f64(vfmaq_f64(c11, ua2, c13), ua4, vfmaq_f64(c15, ua2, c17));
    float64x2_t q1b = vfmaq_f64(vfmaq_f64(c11, ub2, c13), ub4, vfmaq_f64(c15, ub2, c17));
    float64x2_t pa = vfmaq_f64(q0a, ua8, vfmaq_f64(q1a, ua8, c19));
    float64x2_t pb = vfmaq_f64(q0b, ub8, vfmaq_f64(q1b, ub8, c19));

    float64x2_t two = vdupq_n_f64(2.0);
    float64x2_t ta = vmulq_f64(two, ua), tb = vmulq_f64(two, ub);
    float64x2_t l2l = vdupq_n_f64(1.90821492927058770002e-10);
    float64x2_t l2h = vdupq_n_f64(0.693147180369123816490);
    float64x2_t ra = vfmaq_f64(vfmaq_f64(vfmaq_f64(ta, vmulq_f64(ta, ua2), pa), efa, l2l), efa, l2h);
    float64x2_t rb = vfmaq_f64(vfmaq_f64(vfmaq_f64(tb, vmulq_f64(tb, ub2), pb), efb, l2l), efb, l2h);
    float64x2x2_t out = {{ra, rb}};
    return out;
}

FORCE_INLINE float64x2x2_t neon_exp_2x(float64x2_t xa, float64x2_t xb) {
    const float64x2_t xmin = vdupq_n_f64(-745.1332191019412);
    uint64x2_t acta = vcgeq_f64(xa, xmin), actb = vcgeq_f64(xb, xmin);
    float64x2_t xca = vmaxq_f64(xa, xmin), xcb = vmaxq_f64(xb, xmin);

    float64x2_t iln2 = vdupq_n_f64(1.44269504088896340736);
    float64x2_t kfa = vrndnq_f64(vmulq_f64(xca, iln2));
    float64x2_t kfb = vrndnq_f64(vmulq_f64(xcb, iln2));

    float64x2_t l2h = vdupq_n_f64(0.693147180369123816490);
    float64x2_t l2l = vdupq_n_f64(1.90821492927058770002e-10);
    float64x2_t ra = vfmsq_f64(vfmsq_f64(xca, kfa, l2h), kfa, l2l);
    float64x2_t rb = vfmsq_f64(vfmsq_f64(xcb, kfb, l2h), kfb, l2l);

    float64x2_t ra2 = vmulq_f64(ra, ra), rb2 = vmulq_f64(rb, rb);
    float64x2_t ra4 = vmulq_f64(ra2, ra2), rb4 = vmulq_f64(rb2, rb2);
    float64x2_t ra8 = vmulq_f64(ra4, ra4), rb8 = vmulq_f64(rb4, rb4);

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t c2 = vdupq_n_f64(0.5), c3 = vdupq_n_f64(1.0 / 6.0);
    float64x2_t c4 = vdupq_n_f64(1.0 / 24.0), c5 = vdupq_n_f64(1.0 / 120.0);
    float64x2_t c6 = vdupq_n_f64(1.0 / 720.0), c7 = vdupq_n_f64(1.0 / 5040.0);
    float64x2_t c8 = vdupq_n_f64(1.0 / 40320.0), c9 = vdupq_n_f64(1.0 / 362880.0);
    float64x2_t c10 = vdupq_n_f64(1.0 / 3628800.0), c11 = vdupq_n_f64(1.0 / 39916800.0);
    float64x2_t c12 = vdupq_n_f64(1.0 / 479001600.0), c13 = vdupq_n_f64(1.0 / 6227020800.0);

    float64x2_t q0a = vfmaq_f64(vaddq_f64(one, ra), ra2, vfmaq_f64(c2, ra, c3));
    float64x2_t q0b = vfmaq_f64(vaddq_f64(one, rb), rb2, vfmaq_f64(c2, rb, c3));
    float64x2_t q1a = vfmaq_f64(vfmaq_f64(c4, ra, c5), ra2, vfmaq_f64(c6, ra, c7));
    float64x2_t q1b = vfmaq_f64(vfmaq_f64(c4, rb, c5), rb2, vfmaq_f64(c6, rb, c7));
    float64x2_t q2a = vfmaq_f64(vfmaq_f64(c8, ra, c9), ra2, vfmaq_f64(c10, ra, c11));
    float64x2_t q2b = vfmaq_f64(vfmaq_f64(c8, rb, c9), rb2, vfmaq_f64(c10, rb, c11));
    float64x2_t loa = vfmaq_f64(q0a, ra4, q1a), lob = vfmaq_f64(q0b, rb4, q1b);
    float64x2_t hia = vfmaq_f64(q2a, ra4, vfmaq_f64(c12, ra, c13));
    float64x2_t hib = vfmaq_f64(q2b, rb4, vfmaq_f64(c12, rb, c13));
    float64x2_t pa = vfmaq_f64(loa, ra8, hia), pb = vfmaq_f64(lob, rb8, hib);

    int64x2_t ka = vcvtq_s64_f64(kfa), kb = vcvtq_s64_f64(kfb);
    int64x2_t ka1 = vshrq_n_s64(ka, 1), kb1 = vshrq_n_s64(kb, 1);
    int64x2_t ka2 = vsubq_s64(ka, ka1), kb2 = vsubq_s64(kb, kb1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t sa1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(ka1, bias), 52));
    float64x2_t sb1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(kb1, bias), 52));
    float64x2_t sa2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(ka2, bias), 52));
    float64x2_t sb2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(kb2, bias), 52));

    float64x2_t resa = vmulq_f64(vmulq_f64(pa, sa1), sa2);
    float64x2_t resb = vmulq_f64(vmulq_f64(pb, sb1), sb2);
    float64x2x2_t out = {{
        vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(resa), acta)),
        vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(resb), actb))
    }};
    return out;
}

FORCE_INLINE float64x2_t neon_exp_2d(float64x2_t x) {
    const float64x2_t xmin = vdupq_n_f64(-745.1332191019412);
    uint64x2_t active = vcgeq_f64(x, xmin);
    float64x2_t xc = vmaxq_f64(x, xmin);

    float64x2_t kf = vrndnq_f64(vmulq_f64(xc, vdupq_n_f64(1.44269504088896340736)));
    float64x2_t r = vfmsq_f64(xc, kf, vdupq_n_f64(0.693147180369123816490));
    r = vfmsq_f64(r, kf, vdupq_n_f64(1.90821492927058770002e-10));

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t e01 = vaddq_f64(one, r);
    float64x2_t e23 = vfmaq_f64(vdupq_n_f64(0.5), r, vdupq_n_f64(1.0 / 6.0));
    float64x2_t e45 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, vdupq_n_f64(1.0 / 120.0));
    float64x2_t e67 = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), r, vdupq_n_f64(1.0 / 5040.0));
    float64x2_t e89 = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r, vdupq_n_f64(1.0 / 362880.0));
    float64x2_t eab = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), r, vdupq_n_f64(1.0 / 39916800.0));
    float64x2_t ecd = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r, vdupq_n_f64(1.0 / 6227020800.0));

    float64x2_t q0 = vfmaq_f64(e01, r2, e23);
    float64x2_t q1 = vfmaq_f64(e45, r2, e67);
    float64x2_t q2 = vfmaq_f64(e89, r2, eab);
    float64x2_t lo = vfmaq_f64(q0, r4, q1);
    float64x2_t hi = vfmaq_f64(q2, r4, ecd);
    float64x2_t poly = vfmaq_f64(lo, r8, hi);

    int64x2_t k = vcvtq_s64_f64(kf);
    int64x2_t k1 = vshrq_n_s64(k, 1);
    int64x2_t k2 = vsubq_s64(k, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));

    float64x2_t res = vmulq_f64(vmulq_f64(poly, s1), s2);
    return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(res), active));
}

FORCE_INLINE float64x2x2_t neon_sincos_2d(float64x2_t theta) {
    float64x2_t kf = vrndnq_f64(vmulq_f64(theta, vdupq_n_f64(0.636619772367581343076)));
    float64x2_t r = vfmsq_f64(theta, kf, vdupq_n_f64(1.5707963267341256));
    r = vfmsq_f64(r, kf, vdupq_n_f64(6.077100506303966e-11));
    r = vfmsq_f64(r, kf, vdupq_n_f64(2.0222662487959506e-21));

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t s01 = vfmaq_f64(vdupq_n_f64(1.0), r2, vdupq_n_f64(-1.0 / 6.0));
    float64x2_t s23 = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r2, vdupq_n_f64(-1.0 / 5040.0));
    float64x2_t s45 = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), r2, vdupq_n_f64(-1.0 / 39916800.0));
    float64x2_t s67 = vfmaq_f64(vdupq_n_f64(1.0 / 6227020800.0), r2, vdupq_n_f64(-1.0 / 1307674368000.0));
    float64x2_t sr = vmulq_f64(r, vfmaq_f64(vfmaq_f64(s01, r4, s23), r8, vfmaq_f64(s45, r4, s67)));

    float64x2_t c01 = vfmaq_f64(vdupq_n_f64(1.0), r2, vdupq_n_f64(-0.5));
    float64x2_t c23 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r2, vdupq_n_f64(-1.0 / 720.0));
    float64x2_t c45 = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r2, vdupq_n_f64(-1.0 / 3628800.0));
    float64x2_t c67 = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r2, vdupq_n_f64(-1.0 / 87178291200.0));
    float64x2_t cr = vfmaq_f64(vfmaq_f64(c01, r4, c23), r8, vfmaq_f64(c45, r4, c67));
    cr = vfmaq_f64(cr, vmulq_f64(r8, r8), vdupq_n_f64(1.0 / 20922789888000.0));

    int64x2_t ki = vcvtq_s64_f64(kf);
    uint64x2_t swap_m = vtstq_u64(vreinterpretq_u64_s64(ki), vdupq_n_u64(1ULL));
    uint64x2_t sign_bit = vdupq_n_u64(0x8000000000000000ULL);
    uint64x2_t sin_neg = vandq_u64(vtstq_u64(vreinterpretq_u64_s64(ki), vdupq_n_u64(2ULL)), sign_bit);
    uint64x2_t cos_neg = vandq_u64(
        vtstq_u64(vreinterpretq_u64_s64(vaddq_s64(ki, vdupq_n_s64(1))), vdupq_n_u64(2ULL)), sign_bit);

    float64x2_t sv = vbslq_f64(swap_m, cr, sr);
    float64x2_t cv = vbslq_f64(swap_m, sr, cr);
    float64x2x2_t out = {{
        vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cv), cos_neg)),
        vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sv), sin_neg))
    }};
    return out;
}

FORCE_INLINE float64x2_t neon_erfc_r1_2d(float64x2_t x) {
    float64x2_t x2 = vmulq_f64(x, x);
    float64x2_t num = vdupq_n_f64(1.85777706184603153e-01);
    num = vfmaq_f64(vdupq_n_f64(3.16112374387056560e+00), num, x2);
    num = vfmaq_f64(vdupq_n_f64(1.13864154151050156e+02), num, x2);
    num = vfmaq_f64(vdupq_n_f64(3.77485237685302021e+02), num, x2);
    num = vfmaq_f64(vdupq_n_f64(3.20937758913846947e+03), num, x2);
    float64x2_t den = vaddq_f64(x2, vdupq_n_f64(2.36012909523441209e+01));
    den = vfmaq_f64(vdupq_n_f64(2.44024637934444173e+02), den, x2);
    den = vfmaq_f64(vdupq_n_f64(1.28261652607737228e+03), den, x2);
    den = vfmaq_f64(vdupq_n_f64(2.84423683343917062e+03), den, x2);
    return vsubq_f64(vdupq_n_f64(1.0), vmulq_f64(x, vdivq_f64(num, den)));
}

FORCE_INLINE float64x2_t neon_erfc_r2_2d(float64x2_t x) {
    float64x2_t num = vdupq_n_f64(2.15311535474403846e-08);
    num = vfmaq_f64(vdupq_n_f64(5.64188496988670089e-01), num, x);
    num = vfmaq_f64(vdupq_n_f64(8.88314979438837594e+00), num, x);
    num = vfmaq_f64(vdupq_n_f64(6.61191906371416295e+01), num, x);
    num = vfmaq_f64(vdupq_n_f64(2.98635138197400131e+02), num, x);
    num = vfmaq_f64(vdupq_n_f64(8.81952221241769090e+02), num, x);
    num = vfmaq_f64(vdupq_n_f64(1.71204761263407058e+03), num, x);
    num = vfmaq_f64(vdupq_n_f64(2.05107837782607147e+03), num, x);
    num = vfmaq_f64(vdupq_n_f64(1.23033935479799725e+03), num, x);

    float64x2_t den = vaddq_f64(x, vdupq_n_f64(1.57449261107098347e+01));
    den = vfmaq_f64(vdupq_n_f64(1.17693950891312499e+02), den, x);
    den = vfmaq_f64(vdupq_n_f64(5.37181101862009858e+02), den, x);
    den = vfmaq_f64(vdupq_n_f64(1.62138957456669019e+03), den, x);
    den = vfmaq_f64(vdupq_n_f64(3.29079923573345963e+03), den, x);
    den = vfmaq_f64(vdupq_n_f64(4.36261909014324716e+03), den, x);
    den = vfmaq_f64(vdupq_n_f64(3.43936767414372164e+03), den, x);
    den = vfmaq_f64(vdupq_n_f64(1.23033935480374942e+03), den, x);

    float64x2_t rat = vdivq_f64(num, den);
    float64x2_t ysq = vmulq_f64(vrndq_f64(vmulq_f64(x, vdupq_n_f64(16.0))), vdupq_n_f64(0.0625));
    float64x2_t del = vmulq_f64(vsubq_f64(x, ysq), vaddq_f64(x, ysq));
    float64x2x2_t e = neon_exp_2x(vnegq_f64(vmulq_f64(ysq, ysq)), vnegq_f64(del));
    return vmulq_f64(vmulq_f64(e.val[0], e.val[1]), rat);
}

FORCE_INLINE float64x2_t neon_erfc_r3_2d(float64x2_t x) {
    float64x2_t xc = vmaxq_f64(x, vdupq_n_f64(4.0));
    float64x2_t z = vdivq_f64(vdupq_n_f64(1.0), vmulq_f64(xc, xc));
    float64x2_t num = vdupq_n_f64(1.63153871373020978e-02);
    num = vfmaq_f64(vdupq_n_f64(3.05326634961232344e-01), num, z);
    num = vfmaq_f64(vdupq_n_f64(3.60344899949804439e-01), num, z);
    num = vfmaq_f64(vdupq_n_f64(1.25781726111229246e-01), num, z);
    num = vfmaq_f64(vdupq_n_f64(1.60837851487422766e-02), num, z);
    num = vfmaq_f64(vdupq_n_f64(6.58749161529837803e-04), num, z);
    float64x2_t den = vaddq_f64(z, vdupq_n_f64(2.56852019228982242e+00));
    den = vfmaq_f64(vdupq_n_f64(1.87295284992346047e+00), den, z);
    den = vfmaq_f64(vdupq_n_f64(5.27905102951428412e-01), den, z);
    den = vfmaq_f64(vdupq_n_f64(6.05183413124413191e-02), den, z);
    den = vfmaq_f64(vdupq_n_f64(2.33520497626869185e-03), den, z);
    float64x2_t rat = vsubq_f64(vdupq_n_f64(0.56418958354775628695), vmulq_f64(z, vdivq_f64(num, den)));
    float64x2_t ysq = vmulq_f64(vrndq_f64(vmulq_f64(xc, vdupq_n_f64(16.0))), vdupq_n_f64(0.0625));
    float64x2_t del = vmulq_f64(vsubq_f64(xc, ysq), vaddq_f64(xc, ysq));
    float64x2x2_t e = neon_exp_2x(vnegq_f64(vmulq_f64(ysq, ysq)), vnegq_f64(del));
    float64x2_t res_r3 = vdivq_f64(vmulq_f64(vmulq_f64(e.val[0], e.val[1]), rat), xc);
    uint64x2_t ok = vcleq_f64(xc, vdupq_n_f64(27.2));
    return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(res_r3), ok));
}

/* Matches ARM64 emit_vec_erfc_pos: skips Region 2 whenever neither lane is in Region 2 */
static inline float64x2_t neon_erfc_pos_2d(float64x2_t x) {
    uint64x2_t m_r1 = vcleq_f64(x, vdupq_n_f64(0.46875));
    uint64x2_t m_r3 = vcgtq_f64(x, vdupq_n_f64(4.0));
    uint64x2_t any_r1_r3 = vorrq_u64(m_r1, m_r3);
    uint64_t a0 = vgetq_lane_u64(any_r1_r3, 0), a1 = vgetq_lane_u64(any_r1_r3, 1);

    if ((a0 | a1) == 0ULL) {
        return neon_erfc_r2_2d(x);
    }
    uint64_t r1_0 = vgetq_lane_u64(m_r1, 0), r1_1 = vgetq_lane_u64(m_r1, 1);
    if ((r1_0 & r1_1) != 0ULL) {
        return neon_erfc_r1_2d(x);
    }

    float64x2_t res = vdupq_n_f64(0.0);
    if ((r1_0 | r1_1) != 0ULL) {
        res = neon_erfc_r1_2d(x);
    }
    if ((a0 & a1) == 0ULL) {
        res = vbslq_f64(m_r1, res, neon_erfc_r2_2d(x));
    }
    if ((vgetq_lane_u64(m_r3, 0) | vgetq_lane_u64(m_r3, 1)) != 0ULL) {
        res = vbslq_f64(m_r3, neon_erfc_r3_2d(x), res);
    }
    return res;
}

FORCE_INLINE float64x2_t neon_phi_2d(float64x2_t z) {
    float64x2_t ax = vabsq_f64(vmulq_f64(z, vdupq_n_f64(INV_SQRT2)));
    float64x2_t h = vmulq_f64(vdupq_n_f64(0.5), neon_erfc_pos_2d(ax));
    uint64x2_t pos = vcgeq_f64(z, vdupq_n_f64(0.0));
    return vbslq_f64(pos, vsubq_f64(vdupq_n_f64(1.0), h), h);
}

/* 4-obligor (2x .2d) Phi fast path: overlaps Region-2 rational + dual fdiv + exp when all 4 lanes in R2 */
FORCE_INLINE float64x2x2_t neon_phi_2x(float64x2_t za, float64x2_t zb) {
    float64x2_t isq2 = vdupq_n_f64(INV_SQRT2);
    float64x2_t xa = vabsq_f64(vmulq_f64(za, isq2));
    float64x2_t xb = vabsq_f64(vmulq_f64(zb, isq2));
    float64x2_t t1 = vdupq_n_f64(0.46875), t2 = vdupq_n_f64(4.0);
    uint64x2_t out_a = vorrq_u64(vcleq_f64(xa, t1), vcgtq_f64(xa, t2));
    uint64x2_t out_b = vorrq_u64(vcleq_f64(xb, t1), vcgtq_f64(xb, t2));
    uint64x2_t out_all = vorrq_u64(out_a, out_b);

    float64x2_t ea, eb;
    if ((vgetq_lane_u64(out_all, 0) | vgetq_lane_u64(out_all, 1)) == 0ULL) {
        float64x2_t p8 = vdupq_n_f64(2.15311535474403846e-08);
        float64x2_t p0 = vdupq_n_f64(5.64188496988670089e-01);
        float64x2_t p1 = vdupq_n_f64(8.88314979438837594e+00);
        float64x2_t p2 = vdupq_n_f64(6.61191906371416295e+01);
        float64x2_t p3 = vdupq_n_f64(2.98635138197400131e+02);
        float64x2_t p4 = vdupq_n_f64(8.81952221241769090e+02);
        float64x2_t p5 = vdupq_n_f64(1.71204761263407058e+03);
        float64x2_t p6 = vdupq_n_f64(2.05107837782607147e+03);
        float64x2_t p7 = vdupq_n_f64(1.23033935479799725e+03);

        float64x2_t na = vfmaq_f64(p0, p8, xa), nb = vfmaq_f64(p0, p8, xb);
        na = vfmaq_f64(p1, na, xa); nb = vfmaq_f64(p1, nb, xb);
        na = vfmaq_f64(p2, na, xa); nb = vfmaq_f64(p2, nb, xb);
        na = vfmaq_f64(p3, na, xa); nb = vfmaq_f64(p3, nb, xb);
        na = vfmaq_f64(p4, na, xa); nb = vfmaq_f64(p4, nb, xb);
        na = vfmaq_f64(p5, na, xa); nb = vfmaq_f64(p5, nb, xb);
        na = vfmaq_f64(p6, na, xa); nb = vfmaq_f64(p6, nb, xb);
        na = vfmaq_f64(p7, na, xa); nb = vfmaq_f64(p7, nb, xb);

        float64x2_t q0 = vdupq_n_f64(1.57449261107098347e+01);
        float64x2_t q1 = vdupq_n_f64(1.17693950891312499e+02);
        float64x2_t q2 = vdupq_n_f64(5.37181101862009858e+02);
        float64x2_t q3 = vdupq_n_f64(1.62138957456669019e+03);
        float64x2_t q4 = vdupq_n_f64(3.29079923573345963e+03);
        float64x2_t q5 = vdupq_n_f64(4.36261909014324716e+03);
        float64x2_t q6 = vdupq_n_f64(3.43936767414372164e+03);
        float64x2_t q7 = vdupq_n_f64(1.23033935480374942e+03);

        float64x2_t da = vaddq_f64(xa, q0), db = vaddq_f64(xb, q0);
        da = vfmaq_f64(q1, da, xa); db = vfmaq_f64(q1, db, xb);
        da = vfmaq_f64(q2, da, xa); db = vfmaq_f64(q2, db, xb);
        da = vfmaq_f64(q3, da, xa); db = vfmaq_f64(q3, db, xb);
        da = vfmaq_f64(q4, da, xa); db = vfmaq_f64(q4, db, xb);
        da = vfmaq_f64(q5, da, xa); db = vfmaq_f64(q5, db, xb);
        da = vfmaq_f64(q6, da, xa); db = vfmaq_f64(q6, db, xb);
        da = vfmaq_f64(q7, da, xa); db = vfmaq_f64(q7, db, xb);

        float64x2_t rata = vdivq_f64(na, da), ratb = vdivq_f64(nb, db);
        float64x2_t s16 = vdupq_n_f64(16.0), i16 = vdupq_n_f64(0.0625);
        float64x2_t ysqa = vmulq_f64(vrndq_f64(vmulq_f64(xa, s16)), i16);
        float64x2_t ysqb = vmulq_f64(vrndq_f64(vmulq_f64(xb, s16)), i16);
        float64x2_t dela = vmulq_f64(vsubq_f64(xa, ysqa), vaddq_f64(xa, ysqa));
        float64x2_t delb = vmulq_f64(vsubq_f64(xb, ysqb), vaddq_f64(xb, ysqb));
        float64x2x2_t exa = neon_exp_2x(vnegq_f64(vmulq_f64(ysqa, ysqa)), vnegq_f64(dela));
        float64x2x2_t exb = neon_exp_2x(vnegq_f64(vmulq_f64(ysqb, ysqb)), vnegq_f64(delb));
        ea = vmulq_f64(vmulq_f64(exa.val[0], exa.val[1]), rata);
        eb = vmulq_f64(vmulq_f64(exb.val[0], exb.val[1]), ratb);
    } else {
        ea = neon_erfc_pos_2d(xa);
        eb = neon_erfc_pos_2d(xb);
    }

    float64x2_t half = vdupq_n_f64(0.5), one = vdupq_n_f64(1.0), zero = vdupq_n_f64(0.0);
    float64x2_t ha = vmulq_f64(half, ea), hb = vmulq_f64(half, eb);
    uint64x2_t pa = vcgeq_f64(za, zero), pb = vcgeq_f64(zb, zero);
    float64x2x2_t out = {{
        vbslq_f64(pa, vsubq_f64(one, ha), ha),
        vbslq_f64(pb, vsubq_f64(one, hb), hb)
    }};
    return out;
}

static inline float64x2_t neon_phi_inv_2d(float64x2_t p) {
    static const double pc[15] = {
        2.5066282746310007, 2.6249349909537325, 5.772533538616466,
        15.667608961064932, 47.035788024239125, 149.82971696746384,
        496.2812436559208, 1689.365442529294, 5896.948624399793,
        19996.401498612726, 91673.99024987723, -17328.722770964832,
        4139273.3999760225, -18302245.349825058, 91138036.03140059
    };
    static const double mp[7] = {
        -0.8871465590188761, -6.876030980440683, -1.7094616632190627,
        76.86639519578026, 112.86513892553911, -55.81613964343198,
        -56.88112753197714
    };
    static const double mq[7] = {
        1.0, 11.938621802570005, 45.02297209127762, 44.31049773292531,
        -49.37359505315269, -57.99839943837472, 8.243916326333903
    };

    float64x2_t q = vsubq_f64(p, vdupq_n_f64(0.5));
    uint64x2_t cmask = vcleq_f64(vabsq_f64(q), vdupq_n_f64(0.25));
    uint64_t cm0 = vgetq_lane_u64(cmask, 0), cm1 = vgetq_lane_u64(cmask, 1);

    float64x2_t x_cent = vdupq_n_f64(0.0);
    if ((cm0 | cm1) != 0ULL) {
        float64x2_t u = vmulq_f64(q, q);
        float64x2_t acc = vdupq_n_f64(pc[14]);
        for (int j = 13; j >= 1; --j) acc = vfmaq_f64(vdupq_n_f64(pc[j]), acc, u);
        x_cent = vfmaq_f64(vmulq_f64(q, vdupq_n_f64(pc[0])), vmulq_f64(q, u), acc);
        if ((cm0 & cm1) != 0ULL) return x_cent;
    }

    uint64x2_t upper = vcgtq_f64(p, vdupq_n_f64(0.5));
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t pm = vbslq_f64(upper, vsubq_f64(one, p), p);

    uint64x2_t mmask = vcgeq_f64(pm, vdupq_n_f64(0.15));
    uint64_t mm0 = vgetq_lane_u64(mmask, 0), mm1 = vgetq_lane_u64(mmask, 1);
    float64x2_t x_mid = vdupq_n_f64(0.0);
    if ((mm0 | mm1) != 0ULL) {
        float64x2_t t = vsubq_f64(pm, vdupq_n_f64(0.1875));
        float64x2_t nm = vdupq_n_f64(mp[6]), dm = vdupq_n_f64(mq[6]);
        for (int j = 5; j >= 0; --j) {
            nm = vfmaq_f64(vdupq_n_f64(mp[j]), nm, t);
            dm = vfmaq_f64(vdupq_n_f64(mq[j]), dm, t);
        }
        x_mid = vdivq_f64(nm, dm);
        if ((mm0 & mm1) != 0ULL) {
            float64x2_t xm_s = vbslq_f64(upper, vnegq_f64(x_mid), x_mid);
            return vbslq_f64(cmask, x_cent, xm_s);
        }
    }

    uint64x2_t tail = vcltq_f64(pm, vdupq_n_f64(0.02425));
    float64x2_t q_c = vsubq_f64(pm, vdupq_n_f64(0.5));
    float64x2_t r = vmulq_f64(q_c, q_c);
    float64x2_t nc = vdupq_n_f64(-3.969683028665376e+01);
    nc = vfmaq_f64(vdupq_n_f64(2.209460984245205e+02), nc, r);
    nc = vfmaq_f64(vdupq_n_f64(-2.759285104469687e+02), nc, r);
    nc = vfmaq_f64(vdupq_n_f64(1.383577518672690e+02), nc, r);
    nc = vfmaq_f64(vdupq_n_f64(-3.066479806614716e+01), nc, r);
    nc = vfmaq_f64(vdupq_n_f64(2.506628277459239e+00), nc, r);
    float64x2_t dc = vdupq_n_f64(-5.447609879822406e+01);
    dc = vfmaq_f64(vdupq_n_f64(1.615858368580409e+02), dc, r);
    dc = vfmaq_f64(vdupq_n_f64(-1.556989798598866e+02), dc, r);
    dc = vfmaq_f64(vdupq_n_f64(6.680131188771972e+01), dc, r);
    dc = vfmaq_f64(vdupq_n_f64(-1.328068155288572e+01), dc, r);
    dc = vfmaq_f64(one, dc, r);
    float64x2_t x = vdivq_f64(vmulq_f64(nc, q_c), dc);

    if ((vgetq_lane_u64(tail, 0) | vgetq_lane_u64(tail, 1)) != 0ULL) {
        float64x2_t qt = vsqrtq_f64(vmulq_f64(vdupq_n_f64(-2.0), neon_log_2d(pm)));
        float64x2_t nt = vdupq_n_f64(-7.784894002430293e-03);
        nt = vfmaq_f64(vdupq_n_f64(-3.223964580411365e-01), nt, qt);
        nt = vfmaq_f64(vdupq_n_f64(-2.400758277161838e+00), nt, qt);
        nt = vfmaq_f64(vdupq_n_f64(-2.549732539343734e+00), nt, qt);
        nt = vfmaq_f64(vdupq_n_f64(4.374664141464968e+00), nt, qt);
        nt = vfmaq_f64(vdupq_n_f64(2.938163982698783e+00), nt, qt);
        float64x2_t dt = vdupq_n_f64(7.784695709041462e-03);
        dt = vfmaq_f64(vdupq_n_f64(3.224671290700398e-01), dt, qt);
        dt = vfmaq_f64(vdupq_n_f64(2.445134137142996e+00), dt, qt);
        dt = vfmaq_f64(vdupq_n_f64(3.754408661907416e+00), dt, qt);
        dt = vfmaq_f64(one, dt, qt);
        x = vbslq_f64(tail, vdivq_f64(nt, dt), x);
    }
    float64x2_t e = vsubq_f64(neon_phi_2d(x), pm);
    float64x2_t u = vmulq_f64(vmulq_f64(e, vdupq_n_f64(2.50662827463100050242)),
                              neon_exp_2d(vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(x, x))));
    x = vsubq_f64(x, vdivq_f64(u, vfmaq_f64(one, vdupq_n_f64(0.5), vmulq_f64(x, u))));
    if ((mm0 | mm1) != 0ULL) x = vbslq_f64(mmask, x_mid, x);
    float64x2_t res = vbslq_f64(upper, vnegq_f64(x), x);
    if ((cm0 | cm1) != 0ULL) res = vbslq_f64(cmask, x_cent, res);
    return res;
}

/* --- Fused GPR Xoshiro256** + NEON Estrin Box-Muller (returns by value in v0..v3) --- */

FORCE_INLINE float64x2x2_t neon_bm_pair_1x(Xo1 * restrict s0, Xo1 * restrict s1) {
    uint64_t r1_0 = xo1_next(s0), r1_1 = xo1_next(s1);
    uint64_t r2_0 = xo1_next(s0), r2_1 = xo1_next(s1);
    const uint64_t one_b = 0x3FF0000000000000ULL;
    uint64x2_t b1 = {one_b | (r1_0 >> 12), one_b | (r1_1 >> 12)};
    uint64x2_t b2 = {one_b | (r2_0 >> 12), one_b | (r2_1 >> 12)};
    float64x2_t u1 = vsubq_f64(vdupq_n_f64(2.0), vreinterpretq_f64_u64(b1));
    float64x2_t u2 = vsubq_f64(vreinterpretq_f64_u64(b2), vdupq_n_f64(1.0));
    float64x2_t rad = vsqrtq_f64(vmulq_f64(vdupq_n_f64(-2.0), neon_log_2d(u1)));
    float64x2_t ang = vmulq_f64(vdupq_n_f64(TWO_PI), u2);
    float64x2x2_t cs = neon_sincos_2d(ang);
    float64x2x2_t out = {{vmulq_f64(rad, cs.val[0]), vmulq_f64(rad, cs.val[1])}};
    return out;
}

FORCE_INLINE float64x2x4_t neon_bm_pair_2x(Xo1 * restrict s0, Xo1 * restrict s1,
                                           Xo1 * restrict s2, Xo1 * restrict s3) {
    const uint64_t one_b = 0x3FF0000000000000ULL;
    uint64_t a10 = one_b | (xo1_next(s0) >> 12);
    uint64_t a11 = one_b | (xo1_next(s1) >> 12);
    uint64_t b10 = one_b | (xo1_next(s2) >> 12);
    uint64_t b11 = one_b | (xo1_next(s3) >> 12);
    uint64_t a20 = one_b | (xo1_next(s0) >> 12);
    uint64_t a21 = one_b | (xo1_next(s1) >> 12);
    uint64_t b20 = one_b | (xo1_next(s2) >> 12);
    uint64_t b21 = one_b | (xo1_next(s3) >> 12);

    float64x2_t two = vdupq_n_f64(2.0), one = vdupq_n_f64(1.0);
    float64x2_t u1a = vsubq_f64(two, vreinterpretq_f64_u64((uint64x2_t){a10, a11}));
    float64x2_t u1b = vsubq_f64(two, vreinterpretq_f64_u64((uint64x2_t){b10, b11}));
    float64x2_t u2a = vsubq_f64(vreinterpretq_f64_u64((uint64x2_t){a20, a21}), one);
    float64x2_t u2b = vsubq_f64(vreinterpretq_f64_u64((uint64x2_t){b20, b21}), one);

    /* Fast normal-only 2x-interleaved log (u1 >= 2^-52 is always normal) */
    uint64x2_t one_bits = vdupq_n_u64(0x3FF0000000000000ULL);
    int64x2_t bias = vdupq_n_s64(1023);
    int64x2_t ea = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(vreinterpretq_u64_f64(u1a), 52)), bias);
    int64x2_t eb = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(vreinterpretq_u64_f64(u1b), 52)), bias);
    uint64x2_t mmask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    float64x2_t ma = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(vreinterpretq_u64_f64(u1a), mmask), one_bits));
    float64x2_t mb = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(vreinterpretq_u64_f64(u1b), mmask), one_bits));
    float64x2_t sq2 = vdupq_n_f64(1.41421356237309504880), half = vdupq_n_f64(0.5);
    uint64x2_t ga = vcgeq_f64(ma, sq2), gb = vcgeq_f64(mb, sq2);
    ma = vbslq_f64(ga, vmulq_f64(ma, half), ma);
    mb = vbslq_f64(gb, vmulq_f64(mb, half), mb);
    ea = vsubq_s64(ea, vreinterpretq_s64_u64(ga));
    eb = vsubq_s64(eb, vreinterpretq_s64_u64(gb));

    float64x2_t ua = vdivq_f64(vsubq_f64(ma, one), vaddq_f64(ma, one));
    float64x2_t ub = vdivq_f64(vsubq_f64(mb, one), vaddq_f64(mb, one));

    /* Pre-reduce ang in [0, 2*pi) with 2-term Cody-Waite (|k| <= 4 -> exact) */
    float64x2_t anga = vmulq_f64(vdupq_n_f64(TWO_PI), u2a);
    float64x2_t angb = vmulq_f64(vdupq_n_f64(TWO_PI), u2b);
    float64x2_t inv_pi2 = vdupq_n_f64(0.636619772367581343076);
    float64x2_t kfa = vrndnq_f64(vmulq_f64(anga, inv_pi2));
    float64x2_t kfb = vrndnq_f64(vmulq_f64(angb, inv_pi2));
    float64x2_t p2h = vdupq_n_f64(1.5707963267341256), p2l = vdupq_n_f64(6.077100506303966e-11);
    float64x2_t ra = vfmsq_f64(vfmsq_f64(anga, kfa, p2h), kfa, p2l);
    float64x2_t rb = vfmsq_f64(vfmsq_f64(angb, kfb, p2h), kfb, p2l);

    float64x2_t ua2 = vmulq_f64(ua, ua), ub2 = vmulq_f64(ub, ub);
    float64x2_t ua4 = vmulq_f64(ua2, ua2), ub4 = vmulq_f64(ub2, ub2);
    float64x2_t ua8 = vmulq_f64(ua4, ua4), ub8 = vmulq_f64(ub4, ub4);
    float64x2_t l3 = vdupq_n_f64(1.0 / 3.0), l5 = vdupq_n_f64(1.0 / 5.0);
    float64x2_t l7 = vdupq_n_f64(1.0 / 7.0), l9 = vdupq_n_f64(1.0 / 9.0);
    float64x2_t l11 = vdupq_n_f64(1.0 / 11.0), l13 = vdupq_n_f64(1.0 / 13.0);
    float64x2_t l15 = vdupq_n_f64(1.0 / 15.0), l17 = vdupq_n_f64(1.0 / 17.0), l19 = vdupq_n_f64(1.0 / 19.0);

    float64x2_t q0a = vfmaq_f64(vfmaq_f64(one, ua2, l3), ua4, vfmaq_f64(l5, ua2, l7));
    float64x2_t q0b = vfmaq_f64(vfmaq_f64(one, ub2, l3), ub4, vfmaq_f64(l5, ub2, l7));
    float64x2_t q1a = vfmaq_f64(vfmaq_f64(l9, ua2, l11), ua4, vfmaq_f64(l13, ua2, l15));
    float64x2_t q1b = vfmaq_f64(vfmaq_f64(l9, ub2, l11), ub4, vfmaq_f64(l13, ub2, l15));
    float64x2_t pa = vfmaq_f64(q0a, ua8, vfmaq_f64(q1a, ua8, vfmaq_f64(l17, ua2, l19)));
    float64x2_t pb = vfmaq_f64(q0b, ub8, vfmaq_f64(q1b, ub8, vfmaq_f64(l17, ub2, l19)));
    float64x2_t efa = vcvtq_f64_s64(ea), efb = vcvtq_f64_s64(eb);
    float64x2_t l2l = vdupq_n_f64(1.90821492927058770002e-10), l2h = vdupq_n_f64(0.693147180369123816490);
    float64x2_t lna = vfmaq_f64(vfmaq_f64(vmulq_f64(vmulq_f64(two, ua), pa), efa, l2l), efa, l2h);
    float64x2_t lnb = vfmaq_f64(vfmaq_f64(vmulq_f64(vmulq_f64(two, ub), pb), efb, l2l), efb, l2h);

    float64x2_t neg2 = vdupq_n_f64(-2.0);
    float64x2_t rada = vsqrtq_f64(vmulq_f64(neg2, lna));
    float64x2_t radb = vsqrtq_f64(vmulq_f64(neg2, lnb));

    float64x2_t ra2 = vmulq_f64(ra, ra), rb2 = vmulq_f64(rb, rb);
    float64x2_t ra4 = vmulq_f64(ra2, ra2), rb4 = vmulq_f64(rb2, rb2);
    float64x2_t ra8 = vmulq_f64(ra4, ra4), rb8 = vmulq_f64(rb4, rb4);

    float64x2_t sc1 = vdupq_n_f64(-1.0 / 6.0), sc2 = vdupq_n_f64(1.0 / 120.0);
    float64x2_t sc3 = vdupq_n_f64(-1.0 / 5040.0), sc4 = vdupq_n_f64(1.0 / 362880.0);
    float64x2_t sc5 = vdupq_n_f64(-1.0 / 39916800.0), sc6 = vdupq_n_f64(1.0 / 6227020800.0);
    float64x2_t sc7 = vdupq_n_f64(-1.0 / 1307674368000.0);
    float64x2_t sra = vmulq_f64(ra, vfmaq_f64(
        vfmaq_f64(vfmaq_f64(one, ra2, sc1), ra4, vfmaq_f64(sc2, ra2, sc3)), ra8,
        vfmaq_f64(vfmaq_f64(sc4, ra2, sc5), ra4, vfmaq_f64(sc6, ra2, sc7))));
    float64x2_t srb = vmulq_f64(rb, vfmaq_f64(
        vfmaq_f64(vfmaq_f64(one, rb2, sc1), rb4, vfmaq_f64(sc2, rb2, sc3)), rb8,
        vfmaq_f64(vfmaq_f64(sc4, rb2, sc5), rb4, vfmaq_f64(sc6, rb2, sc7))));

    float64x2_t cc1 = vdupq_n_f64(-0.5), cc2 = vdupq_n_f64(1.0 / 24.0);
    float64x2_t cc3 = vdupq_n_f64(-1.0 / 720.0), cc4 = vdupq_n_f64(1.0 / 40320.0);
    float64x2_t cc5 = vdupq_n_f64(-1.0 / 3628800.0), cc6 = vdupq_n_f64(1.0 / 479001600.0);
    float64x2_t cc7 = vdupq_n_f64(-1.0 / 87178291200.0), cc8 = vdupq_n_f64(1.0 / 20922789888000.0);
    float64x2_t cra = vfmaq_f64(vfmaq_f64(
        vfmaq_f64(vfmaq_f64(one, ra2, cc1), ra4, vfmaq_f64(cc2, ra2, cc3)), ra8,
        vfmaq_f64(vfmaq_f64(cc4, ra2, cc5), ra4, vfmaq_f64(cc6, ra2, cc7))),
        vmulq_f64(ra8, ra8), cc8);
    float64x2_t crb = vfmaq_f64(vfmaq_f64(
        vfmaq_f64(vfmaq_f64(one, rb2, cc1), rb4, vfmaq_f64(cc2, rb2, cc3)), rb8,
        vfmaq_f64(vfmaq_f64(cc4, rb2, cc5), rb4, vfmaq_f64(cc6, rb2, cc7))),
        vmulq_f64(rb8, rb8), cc8);

    int64x2_t kia = vcvtq_s64_f64(kfa), kib = vcvtq_s64_f64(kfb);
    uint64x2_t u1 = vdupq_n_u64(1ULL), u2 = vdupq_n_u64(2ULL), sgn = vdupq_n_u64(0x8000000000000000ULL);
    uint64x2_t swa = vtstq_u64(vreinterpretq_u64_s64(kia), u1);
    uint64x2_t swb = vtstq_u64(vreinterpretq_u64_s64(kib), u1);
    uint64x2_t sna = vandq_u64(vtstq_u64(vreinterpretq_u64_s64(kia), u2), sgn);
    uint64x2_t snb = vandq_u64(vtstq_u64(vreinterpretq_u64_s64(kib), u2), sgn);
    uint64x2_t cna = vandq_u64(vtstq_u64(vreinterpretq_u64_s64(vaddq_s64(kia, vdupq_n_s64(1))), u2), sgn);
    uint64x2_t cnb = vandq_u64(vtstq_u64(vreinterpretq_u64_s64(vaddq_s64(kib, vdupq_n_s64(1))), u2), sgn);

    float64x2_t ca = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vbslq_f64(swa, sra, cra)), cna));
    float64x2_t sa_v = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vbslq_f64(swa, cra, sra)), sna));
    float64x2_t cb = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vbslq_f64(swb, srb, crb)), cnb));
    float64x2_t sb_v = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(vbslq_f64(swb, crb, srb)), snb));

    float64x2x4_t out = {{
        vmulq_f64(rada, ca),
        vmulq_f64(rada, sa_v),
        vmulq_f64(radb, cb),
        vmulq_f64(radb, sb_v)
    }};
    return out;
}

static double quickselect_f64(double * restrict arr, size_t n, size_t k) {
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

/* Iterative Hoare quicksort descending by L (matches ARM64 sort_lw_desc, zero qsort callback overhead) */
static void sort_lw_desc(LWPair * restrict arr, size_t n) {
    if (n < 2) return;
    size_t stk_lo[64], stk_hi[64];
    int sp = 0;
    stk_lo[sp] = 0;
    stk_hi[sp] = n - 1;
    sp++;
    while (sp > 0) {
        sp--;
        size_t lo = stk_lo[sp], hi = stk_hi[sp];
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            double pivot = arr[mid].L;
            size_t i = lo, j = hi;
            while (i <= j) {
                while (arr[i].L > pivot) i++;
                while (arr[j].L < pivot) j--;
                if (i <= j) {
                    LWPair tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
                    i++;
                    if (j == 0) break;
                    j--;
                }
            }
            int has_l = (lo < j);
            int has_r = (i < hi);
            if (has_l && has_r) {
                if ((j - lo) >= (hi - i)) {
                    stk_lo[sp] = lo; stk_hi[sp] = j; sp++;
                    lo = i;
                } else {
                    stk_lo[sp] = i; stk_hi[sp] = hi; sp++;
                    hi = j;
                }
            } else if (has_l) {
                hi = j;
            } else if (has_r) {
                lo = i;
            } else {
                break;
            }
        }
    }
}

/* --- Factored Stage Kernels (clean register allocation + restrict pointers) --- */

typedef struct {
    double vas_el, vas_ul, vas_var_99, vas_var_999, vas_es_99, vas_es_999;
} Stage1Out;

typedef struct {
    double mc_el, mc_ul, mc_var_99, mc_var_999, mc_es_99, mc_es_999;
    double mc_tail_prob_x, mc_tail_se_x, mc_tail_es_x;
    double mc_es99_rc_sum, mc_es999_rc_sum;
} Stage2Out;

typedef struct {
    double is_tail_prob_x, is_tail_se_x, is_tail_es_x;
    double is_vrf, is_ess, is_mean_theta, is_hit_rate;
    double is_var_99, is_var_999, is_es_99, is_es_999;
    double is_tail_es_rc_sum;
} Stage3Out;

__attribute__((noinline))
static void stage1_vasicek(
    size_t N, double alpha_99, double alpha_999,
    const double * restrict c, const double * restrict pd,
    const double * restrict d_over_b, const double * restrict sr_over_b,
    double * restrict vas_el_i, double * restrict vas_var999_i, double * restrict vas_es999_i,
    Stage1Out * restrict out)
{
    double ab[2] = {alpha_99, alpha_999};
    float64x2_t vz = neon_phi_inv_2d(vld1q_f64(ab));
    double z99 = vgetq_lane_f64(vz, 0);
    double z999 = vgetq_lane_f64(vz, 1);
    double half_w = 4.25;
    double inv_t99 = 1.0 / (1.0 - alpha_99);
    double inv_t999 = 1.0 / (1.0 - alpha_999);

    double zq99[32], wq99[32], zq999[32], wq999[32];
    for (int q = 0; q < 16; ++q) {
        double x = GL32_POS_X[q], w = GL32_POS_W[q];
        float64x2_t vzm = {(z99 + half_w) - half_w * x, (z99 + half_w) + half_w * x};
        float64x2_t vz3 = {(z999 + half_w) - half_w * x, (z999 + half_w) + half_w * x};
        float64x2_t nh = vdupq_n_f64(-0.5);
        float64x2x2_t ee = neon_exp_2x(vmulq_f64(nh, vmulq_f64(vzm, vzm)),
                                       vmulq_f64(nh, vmulq_f64(vz3, vz3)));
        vst1q_f64(zq99 + 2 * q, vzm);
        vst1q_f64(wq99 + 2 * q, vmulq_f64(ee.val[0], vdupq_n_f64(half_w * w * INV_SQRT2PI * inv_t99)));
        vst1q_f64(zq999 + 2 * q, vz3);
        vst1q_f64(wq999 + 2 * q, vmulq_f64(ee.val[1], vdupq_n_f64(half_w * w * INV_SQRT2PI * inv_t999)));
    }

    double vas_el = 0.0, vas_var_99 = 0.0, vas_var_999 = 0.0, vas_es_99 = 0.0, vas_es_999 = 0.0;
    float64x2_t vz99 = vdupq_n_f64(z99), vz999 = vdupq_n_f64(z999);
    for (size_t i = 0; i < N; i += 2) {
        float64x2_t vc = vld1q_f64(c + i);
        float64x2_t vpd = {pd[i], (i + 1 < N) ? pd[i + 1] : 0.0};
        float64x2_t vdb = vld1q_f64(d_over_b + i);
        float64x2_t vsb = vld1q_f64(sr_over_b + i);

        float64x2_t vel = vmulq_f64(vc, vpd);
        float64x2x2_t vp9 = neon_phi_2x(vfmaq_f64(vdb, vsb, vz99), vfmaq_f64(vdb, vsb, vz999));
        float64x2_t vv99 = vmulq_f64(vc, vp9.val[0]);
        float64x2_t vv999 = vmulq_f64(vc, vp9.val[1]);

        float64x2_t es99 = vdupq_n_f64(0.0), es999 = vdupq_n_f64(0.0);
        for (int q = 0; q < 32; ++q) {
            float64x2x2_t vpq = neon_phi_2x(
                vfmaq_f64(vdb, vsb, vdupq_n_f64(zq99[q])),
                vfmaq_f64(vdb, vsb, vdupq_n_f64(zq999[q])));
            es99 = vfmaq_f64(es99, vdupq_n_f64(wq99[q]), vpq.val[0]);
            es999 = vfmaq_f64(es999, vdupq_n_f64(wq999[q]), vpq.val[1]);
        }
        es99 = vmulq_f64(vc, es99);
        es999 = vmulq_f64(vc, es999);

        vas_el_i[i] = vgetq_lane_f64(vel, 0);
        vas_var999_i[i] = vgetq_lane_f64(vv999, 0);
        vas_es999_i[i] = vgetq_lane_f64(es999, 0);
        vas_el += vas_el_i[i];
        vas_var_99 += vgetq_lane_f64(vv99, 0);
        vas_var_999 += vas_var999_i[i];
        vas_es_99 += vgetq_lane_f64(es99, 0);
        vas_es_999 += vas_es999_i[i];

        if (i + 1 < N) {
            vas_el_i[i + 1] = vgetq_lane_f64(vel, 1);
            vas_var999_i[i + 1] = vgetq_lane_f64(vv999, 1);
            vas_es999_i[i + 1] = vgetq_lane_f64(es999, 1);
            vas_el += vas_el_i[i + 1];
            vas_var_99 += vgetq_lane_f64(vv99, 1);
            vas_var_999 += vas_var999_i[i + 1];
            vas_es_99 += vgetq_lane_f64(es99, 1);
            vas_es_999 += vas_es999_i[i + 1];
        }
    }

    double e_l2 = 0.0;
    size_t N_pad = (N + 3u) & ~3u;
    for (int half = 0; half < 2; ++half) {
        double ctr = (half == 0) ? -half_w : half_w;
        for (int q = 0; q < 16; ++q) {
            double xs[2] = {ctr - half_w * GL32_POS_X[q], ctr + half_w * GL32_POS_X[q]};
            float64x2_t vz2 = {-0.5 * xs[0] * xs[0], -0.5 * xs[1] * xs[1]};
            float64x2_t ez2 = neon_exp_2d(vz2);
            double ezs[2] = {vgetq_lane_f64(ez2, 0), vgetq_lane_f64(ez2, 1)};
            for (int sgn = 0; sgn < 2; ++sgn) {
                float64x2_t vz_s = vdupq_n_f64(xs[sgn]);
                float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
                for (size_t i = 0; i < N_pad; i += 4) {
                    float64x2x2_t vph = neon_phi_2x(
                        vfmaq_f64(vld1q_f64(d_over_b + i), vld1q_f64(sr_over_b + i), vz_s),
                        vfmaq_f64(vld1q_f64(d_over_b + i + 2), vld1q_f64(sr_over_b + i + 2), vz_s));
                    acc0 = vfmaq_f64(acc0, vld1q_f64(c + i), vph.val[0]);
                    acc1 = vfmaq_f64(acc1, vld1q_f64(c + i + 2), vph.val[1]);
                }
                float64x2_t acc = vaddq_f64(acc0, acc1);
                double Lz = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
                double w = half_w * GL32_POS_W[q] * INV_SQRT2PI * ezs[sgn];
                e_l2 += w * Lz * Lz;
            }
        }
    }
    double var_vas = e_l2 - vas_el * vas_el;
    out->vas_el = vas_el;
    out->vas_ul = (var_vas > 0.0) ? sqrt(var_vas) : 0.0;
    out->vas_var_99 = vas_var_99;
    out->vas_var_999 = vas_var_999;
    out->vas_es_99 = vas_es_99;
    out->vas_es_999 = vas_es_999;
}

__attribute__((noinline))
static void stage2_mc(
    size_t N, size_t K, size_t M, uint64_t seed,
    double alpha_99, double alpha_999, double is_threshold,
    const double * restrict c, const double * restrict d_over_b,
    const double * restrict a_tilde,
    double * restrict L_raw, double * restrict L_work,
    double * restrict mc_rc_es99_i, double * restrict mc_rc_es999_i,
    Stage2Out * restrict out)
{
    double sum_L = 0.0, sum_L2 = 0.0, sum_Lx = 0.0;
    uint64_t n_x = 0;
    const size_t n_even = N & ~(size_t)1;
    const float64x2_t vxthresh = vdupq_n_f64(is_threshold);

    /* 4-scenario tile (2 NEON .2d pipes, 4 GPR Xoshiro256** streams, zero Q-register spills) */
    for (size_t m = 0; m < M; m += 4) {
        Xo1 st0, st1, st2, st3;
        xo1_seed(&st0, seed, STAGE_TAG_MC, (uint64_t)(m + 0));
        xo1_seed(&st1, seed, STAGE_TAG_MC, (uint64_t)(m + 1));
        xo1_seed(&st2, seed, STAGE_TAG_MC, (uint64_t)(m + 2));
        xo1_seed(&st3, seed, STAGE_TAG_MC, (uint64_t)(m + 3));

        float64x2_t Z0[8], Z1[8];
        for (size_t k = 0; k < K; k += 2) {
            float64x2x4_t bm = neon_bm_pair_2x(&st0, &st1, &st2, &st3);
            Z0[k] = bm.val[0]; Z1[k] = bm.val[2];
            if (k + 1 < K) { Z0[k + 1] = bm.val[1]; Z1[k + 1] = bm.val[3]; }
        }

        float64x2_t Lacc0 = vdupq_n_f64(0.0);
        float64x2_t Lacc1 = vdupq_n_f64(0.0);
        const double * restrict at_ptr = a_tilde;

        for (size_t i = 0; i < n_even; i += 2) {
            float64x2x4_t e = neon_bm_pair_2x(&st0, &st1, &st2, &st3);

            float64x2_t th0a = vdupq_n_f64(d_over_b[i]), th0b = th0a;
            float64x2_t th1a = vdupq_n_f64(d_over_b[i + 1]), th1b = th1a;
            const double * restrict at0 = at_ptr;
            const double * restrict at1 = at_ptr + K;
            at_ptr += 2 * K;
            for (size_t k = 0; k < K; ++k) {
                float64x2_t zk0 = Z0[k], zk1 = Z1[k];
                float64x2_t va0 = vdupq_n_f64(at0[k]);
                float64x2_t va1 = vdupq_n_f64(at1[k]);
                th0a = vfmsq_f64(th0a, va0, zk0);
                th0b = vfmsq_f64(th0b, va0, zk1);
                th1a = vfmsq_f64(th1a, va1, zk0);
                th1b = vfmsq_f64(th1b, va1, zk1);
            }
            float64x2_t vc0 = vdupq_n_f64(c[i]);
            float64x2_t vc1 = vdupq_n_f64(c[i + 1]);
            Lacc0 = vaddq_f64(Lacc0, vreinterpretq_f64_u64(vandq_u64(vcgeq_f64(th0a, e.val[0]), vreinterpretq_u64_f64(vc0))));
            Lacc1 = vaddq_f64(Lacc1, vreinterpretq_f64_u64(vandq_u64(vcgeq_f64(th0b, e.val[2]), vreinterpretq_u64_f64(vc0))));
            Lacc0 = vaddq_f64(Lacc0, vreinterpretq_f64_u64(vandq_u64(vcgeq_f64(th1a, e.val[1]), vreinterpretq_u64_f64(vc1))));
            Lacc1 = vaddq_f64(Lacc1, vreinterpretq_f64_u64(vandq_u64(vcgeq_f64(th1b, e.val[3]), vreinterpretq_u64_f64(vc1))));
        }
        if (N & 1u) {
            size_t i = n_even;
            float64x2x4_t e = neon_bm_pair_2x(&st0, &st1, &st2, &st3);
            float64x2_t th0a = vdupq_n_f64(d_over_b[i]), th0b = th0a;
            const double * restrict at0 = at_ptr;
            for (size_t k = 0; k < K; ++k) {
                float64x2_t va0 = vdupq_n_f64(at0[k]);
                th0a = vfmsq_f64(th0a, va0, Z0[k]);
                th0b = vfmsq_f64(th0b, va0, Z1[k]);
            }
            float64x2_t vc0 = vdupq_n_f64(c[i]);
            Lacc0 = vaddq_f64(Lacc0, vreinterpretq_f64_u64(vandq_u64(vcgeq_f64(th0a, e.val[0]), vreinterpretq_u64_f64(vc0))));
            Lacc1 = vaddq_f64(Lacc1, vreinterpretq_f64_u64(vandq_u64(vcgeq_f64(th0b, e.val[2]), vreinterpretq_u64_f64(vc0))));
        }

        vst1q_f64(L_raw + m + 0, Lacc0);  vst1q_f64(L_work + m + 0, Lacc0);
        vst1q_f64(L_raw + m + 2, Lacc1);  vst1q_f64(L_work + m + 2, Lacc1);

        float64x2_t s1 = vaddq_f64(Lacc0, Lacc1);
        sum_L += vaddvq_f64(s1);
        float64x2_t s2 = vfmaq_f64(vmulq_f64(Lacc0, Lacc0), Lacc1, Lacc1);
        sum_L2 += vaddvq_f64(s2);

        uint64x2_t gt0 = vcgtq_f64(Lacc0, vxthresh);
        uint64x2_t gt1 = vcgtq_f64(Lacc1, vxthresh);
        uint64x2_t any = vorrq_u64(gt0, gt1);
        if ((vgetq_lane_u64(any, 0) | vgetq_lane_u64(any, 1)) != 0ULL) {
            float64x2_t lx0 = vreinterpretq_f64_u64(vandq_u64(gt0, vreinterpretq_u64_f64(Lacc0)));
            float64x2_t lx1 = vreinterpretq_f64_u64(vandq_u64(gt1, vreinterpretq_u64_f64(Lacc1)));
            sum_Lx += vaddvq_f64(vaddq_f64(lx0, lx1));
            uint64x2_t u1 = vdupq_n_u64(1ULL);
            uint64x2_t cnt = vaddq_u64(vandq_u64(gt0, u1), vandq_u64(gt1, u1));
            n_x += vgetq_lane_u64(cnt, 0) + vgetq_lane_u64(cnt, 1);
        }
    }

    double mc_el = sum_L / (double)M;
    double v_mc = (sum_L2 / (double)M) - mc_el * mc_el;
    double mc_ul = (v_mc > 0.0) ? sqrt(v_mc) : 0.0;

    size_t k99 = (size_t)(alpha_99 * (double)M);
    if (k99 >= M) k99 = M - 1;
    size_t k999 = (size_t)(alpha_999 * (double)M);
    if (k999 >= M) k999 = M - 1;
    double mc_var_99 = quickselect_f64(L_work, M, k99);
    double mc_var_999 = quickselect_f64(L_work, M, k999);

    double mc_tail_prob_x = (double)n_x / (double)M;
    double mc_tail_se_x = sqrt(mc_tail_prob_x * (1.0 - mc_tail_prob_x) / (double)M);
    double mc_tail_es_x = (n_x > 0) ? (sum_Lx / (double)n_x) : 0.0;

    uint64_t n99_gt = 0, n99_eq = 0, n999_gt = 0, n999_eq = 0;
    double sum_gt99 = 0.0, sum_gt999 = 0.0;
    for (size_t m = 0; m < M; ++m) {
        double lm = L_raw[m];
        if (lm > mc_var_99) { n99_gt++; sum_gt99 += lm; }
        else if (lm == mc_var_99) { n99_eq++; }
        if (lm > mc_var_999) { n999_gt++; sum_gt999 += lm; }
        else if (lm == mc_var_999) { n999_eq++; }
    }
    double rem99 = (double)M * (1.0 - alpha_99) - (double)n99_gt;
    if (rem99 < 0.0) rem99 = 0.0;
    if (rem99 > (double)n99_eq) rem99 = (double)n99_eq;
    double theta99 = (n99_eq > 0) ? (rem99 / (double)n99_eq) : 0.0;
    double eff99 = (double)n99_gt + rem99;
    double mc_es_99 = (eff99 > 0.0) ? ((sum_gt99 + rem99 * mc_var_99) / eff99) : 0.0;

    double rem999 = (double)M * (1.0 - alpha_999) - (double)n999_gt;
    if (rem999 < 0.0) rem999 = 0.0;
    if (rem999 > (double)n999_eq) rem999 = (double)n999_eq;
    double theta999 = (n999_eq > 0) ? (rem999 / (double)n999_eq) : 0.0;
    double eff999 = (double)n999_gt + rem999;
    double mc_es_999 = (eff999 > 0.0) ? ((sum_gt999 + rem999 * mc_var_999) / eff999) : 0.0;

    /* Pass 2: replay only pairs with at least one tail scenario */
    for (size_t m = 0; m < M; m += 2) {
        double l0 = L_raw[m], l1 = L_raw[m + 1];
        if (l0 < mc_var_99 && l1 < mc_var_99) continue;
        float64x2_t vw99 = {
            (l0 > mc_var_99) ? 1.0 : ((l0 == mc_var_99) ? theta99 : 0.0),
            (l1 > mc_var_99) ? 1.0 : ((l1 == mc_var_99) ? theta99 : 0.0)
        };
        float64x2_t vw999 = {
            (l0 > mc_var_999) ? 1.0 : ((l0 == mc_var_999) ? theta999 : 0.0),
            (l1 > mc_var_999) ? 1.0 : ((l1 == mc_var_999) ? theta999 : 0.0)
        };

        Xo1 s0, s1;
        xo1_seed(&s0, seed, STAGE_TAG_MC, (uint64_t)(m + 0));
        xo1_seed(&s1, seed, STAGE_TAG_MC, (uint64_t)(m + 1));
        float64x2_t Z[8];
        for (size_t k = 0; k < K; k += 2) {
            float64x2x2_t bm = neon_bm_pair_1x(&s0, &s1);
            Z[k] = bm.val[0];
            if (k + 1 < K) Z[k + 1] = bm.val[1];
        }
        const double * restrict at_p = a_tilde;
        for (size_t i = 0; i < N; i += 2) {
            float64x2x2_t e = neon_bm_pair_1x(&s0, &s1);
            float64x2_t th0 = vdupq_n_f64(d_over_b[i]);
            for (size_t k = 0; k < K; ++k) th0 = vfmsq_f64(th0, vdupq_n_f64(at_p[k]), Z[k]);
            uint64x2_t hit0 = vcgeq_f64(th0, e.val[0]);
            float64x2_t hw99_0 = vreinterpretq_f64_u64(vandq_u64(hit0, vreinterpretq_u64_f64(vw99)));
            float64x2_t hw999_0 = vreinterpretq_f64_u64(vandq_u64(hit0, vreinterpretq_u64_f64(vw999)));
            mc_rc_es99_i[i] += c[i] * vaddvq_f64(hw99_0);
            mc_rc_es999_i[i] += c[i] * vaddvq_f64(hw999_0);

            if (i + 1 < N) {
                const double * restrict at1 = at_p + K;
                float64x2_t th1 = vdupq_n_f64(d_over_b[i + 1]);
                for (size_t k = 0; k < K; ++k) th1 = vfmsq_f64(th1, vdupq_n_f64(at1[k]), Z[k]);
                uint64x2_t hit1 = vcgeq_f64(th1, e.val[1]);
                float64x2_t hw99_1 = vreinterpretq_f64_u64(vandq_u64(hit1, vreinterpretq_u64_f64(vw99)));
                float64x2_t hw999_1 = vreinterpretq_f64_u64(vandq_u64(hit1, vreinterpretq_u64_f64(vw999)));
                mc_rc_es99_i[i + 1] += c[i + 1] * vaddvq_f64(hw99_1);
                mc_rc_es999_i[i + 1] += c[i + 1] * vaddvq_f64(hw999_1);
            }
            at_p += 2 * K;
        }
    }

    double mc_es99_rc_sum = 0.0, mc_es999_rc_sum = 0.0;
    double inv_eff99 = (eff99 > 0.0) ? (1.0 / eff99) : 0.0;
    double inv_eff999 = (eff999 > 0.0) ? (1.0 / eff999) : 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (eff99 > 0.0) mc_rc_es99_i[i] *= inv_eff99;
        if (eff999 > 0.0) mc_rc_es999_i[i] *= inv_eff999;
        mc_es99_rc_sum += mc_rc_es99_i[i];
        mc_es999_rc_sum += mc_rc_es999_i[i];
    }

    out->mc_el = mc_el;
    out->mc_ul = mc_ul;
    out->mc_var_99 = mc_var_99;
    out->mc_var_999 = mc_var_999;
    out->mc_es_99 = mc_es_99;
    out->mc_es_999 = mc_es_999;
    out->mc_tail_prob_x = mc_tail_prob_x;
    out->mc_tail_se_x = mc_tail_se_x;
    out->mc_tail_es_x = mc_tail_es_x;
    out->mc_es99_rc_sum = mc_es99_rc_sum;
    out->mc_es999_rc_sum = mc_es999_rc_sum;
}

__attribute__((noinline))
static void stage3_is(
    size_t N, size_t N_pad, size_t K, size_t Mis, uint64_t seed,
    double alpha_99, double alpha_999, double is_threshold, double c_max,
    const double * restrict is_mu,
    const double * restrict c, const double * restrict d_over_b,
    const double * restrict a_tilde_fm,
    double * restrict p_cond, double * restrict q_cond0, double * restrict q_cond1,
    uint8_t * restrict def0, uint8_t * restrict def1,
    LWPair * restrict pairs, double * restrict is_rc_tail_i,
    Stage3Out * restrict out)
{
    double half_mu2 = 0.0;
    for (size_t k = 0; k < K; ++k) half_mu2 += 0.5 * is_mu[k] * is_mu[k];
    double theta_max = 50.0 / (c_max > 1e-12 ? c_max : 1e-12);
    double sum_w_hit = 0.0, sum_w2_hit = 0.0, sum_wl_hit = 0.0, sum_theta = 0.0;
    uint64_t n_hits = 0;
    const size_t n_even = N & ~(size_t)1;

    for (size_t m = 0; m < Mis; m += 2) {
        Xo1 st0, st1;
        xo1_seed(&st0, seed, STAGE_TAG_IS, (uint64_t)(m + 0));
        xo1_seed(&st1, seed, STAGE_TAG_IS, (uint64_t)(m + 1));
        double Z_pair[2][8];
        for (size_t k = 0; k < K; k += 2) {
            float64x2x2_t bm = neon_bm_pair_1x(&st0, &st1);
            Z_pair[0][k] = vgetq_lane_f64(bm.val[0], 0) + is_mu[k];
            Z_pair[1][k] = vgetq_lane_f64(bm.val[0], 1) + is_mu[k];
            if (k + 1 < K) {
                Z_pair[0][k + 1] = vgetq_lane_f64(bm.val[1], 0) + is_mu[k + 1];
                Z_pair[1][k + 1] = vgetq_lane_f64(bm.val[1], 1) + is_mu[k + 1];
            }
        }

        double log_wz_pair[2], th_pair[2], psi_pair[2];
        double *q_ptrs[2] = {q_cond0, q_cond1};

        for (int lane = 0; lane < 2; ++lane) {
            const double *Z = Z_pair[lane];
            double * restrict q_cond = q_ptrs[lane];
            double log_wz = half_mu2;
            for (size_t k = 0; k < K; ++k) log_wz -= is_mu[k] * Z[k];
            log_wz_pair[lane] = log_wz;

            /* 4-obligor factor-major NEON dot + 2x-interleaved Phi */
            float64x2_t vmu0 = vdupq_n_f64(0.0), vmu1 = vdupq_n_f64(0.0);
            for (size_t i = 0; i < N_pad; i += 4) {
                float64x2_t varg0 = vld1q_f64(d_over_b + i);
                float64x2_t varg1 = vld1q_f64(d_over_b + i + 2);
                for (size_t k = 0; k < K; ++k) {
                    float64x2_t vzk = vdupq_n_f64(Z[k]);
                    const double * restrict af = a_tilde_fm + k * N_pad + i;
                    varg0 = vfmsq_f64(varg0, vld1q_f64(af), vzk);
                    varg1 = vfmsq_f64(varg1, vld1q_f64(af + 2), vzk);
                }
                float64x2x2_t vp = neon_phi_2x(varg0, varg1);
                vst1q_f64(p_cond + i, vp.val[0]);
                vst1q_f64(p_cond + i + 2, vp.val[1]);
                vmu0 = vfmaq_f64(vmu0, vld1q_f64(c + i), vp.val[0]);
                vmu1 = vfmaq_f64(vmu1, vld1q_f64(c + i + 2), vp.val[1]);
            }
            for (size_t i = N; i < N_pad; ++i) p_cond[i] = 0.0;
            double mu_l = vaddvq_f64(vaddq_f64(vmu0, vmu1));

            double theta = 0.0, psi = 0.0;
            if (mu_l < is_threshold) {
                const float64x2_t vone = vdupq_n_f64(1.0);
                for (int it = 0; it < 12; ++it) {
                    float64x2_t vth = vdupq_n_f64(theta);
                    float64x2_t vd1a = vdupq_n_f64(0.0), vd1b = vdupq_n_f64(0.0);
                    float64x2_t vd2a = vdupq_n_f64(0.0), vd2b = vdupq_n_f64(0.0);
                    for (size_t i = 0; i < N_pad; i += 4u) {
                        float64x2_t vca = vld1q_f64(c + i), vcb = vld1q_f64(c + i + 2);
                        float64x2_t vpa = vld1q_f64(p_cond + i), vpb = vld1q_f64(p_cond + i + 2);
                        float64x2x2_t vec = neon_exp_2x(vmulq_f64(vth, vca), vmulq_f64(vth, vcb));
                        float64x2_t vdena = vfmaq_f64(vone, vpa, vsubq_f64(vec.val[0], vone));
                        float64x2_t vdenb = vfmaq_f64(vone, vpb, vsubq_f64(vec.val[1], vone));
                        float64x2_t vqa = vdivq_f64(vmulq_f64(vpa, vec.val[0]), vdena);
                        float64x2_t vqb = vdivq_f64(vmulq_f64(vpb, vec.val[1]), vdenb);
                        float64x2_t vcqa = vmulq_f64(vca, vqa), vcqb = vmulq_f64(vcb, vqb);
                        vd1a = vaddq_f64(vd1a, vcqa); vd1b = vaddq_f64(vd1b, vcqb);
                        vd2a = vfmaq_f64(vd2a, vmulq_f64(vcqa, vca), vsubq_f64(vone, vqa));
                        vd2b = vfmaq_f64(vd2b, vmulq_f64(vcqb, vcb), vsubq_f64(vone, vqb));
                    }
                    double d1 = vaddvq_f64(vaddq_f64(vd1a, vd1b));
                    double err = d1 - is_threshold;
                    if (fabs(err) <= 1e-10 * is_threshold) break;
                    double d2 = vaddvq_f64(vaddq_f64(vd2a, vd2b));
                    if (d2 <= 1e-30) break;
                    double tnew = theta - err / d2;
                    if (tnew < 0.0) tnew = 0.5 * theta;
                    else if (tnew > theta_max) tnew = theta_max;
                    theta = tnew;
                }
                float64x2_t vth = vdupq_n_f64(theta);
                float64x2_t vpsi0 = vdupq_n_f64(0.0), vpsi1 = vdupq_n_f64(0.0);
                for (size_t i = 0; i < N_pad; i += 4u) {
                    float64x2_t vca = vld1q_f64(c + i), vcb = vld1q_f64(c + i + 2);
                    float64x2_t vpa = vld1q_f64(p_cond + i), vpb = vld1q_f64(p_cond + i + 2);
                    float64x2x2_t vec = neon_exp_2x(vmulq_f64(vth, vca), vmulq_f64(vth, vcb));
                    float64x2_t vdena = vfmaq_f64(vone, vpa, vsubq_f64(vec.val[0], vone));
                    float64x2_t vdenb = vfmaq_f64(vone, vpb, vsubq_f64(vec.val[1], vone));
                    vst1q_f64(q_cond + i, vdivq_f64(vmulq_f64(vpa, vec.val[0]), vdena));
                    vst1q_f64(q_cond + i + 2, vdivq_f64(vmulq_f64(vpb, vec.val[1]), vdenb));
                    float64x2x2_t lden = neon_log_norm_2x(vdena, vdenb);
                    vpsi0 = vaddq_f64(vpsi0, lden.val[0]);
                    vpsi1 = vaddq_f64(vpsi1, lden.val[1]);
                }
                psi = vaddvq_f64(vaddq_f64(vpsi0, vpsi1));
            } else {
                memcpy(q_cond, p_cond, N * sizeof(double));
            }
            th_pair[lane] = theta;
            psi_pair[lane] = psi;
        }
        sum_theta += th_pair[0] + th_pair[1];

        /* 2-obligor contiguous NEON + GPR Xoshiro256** Bernoulli sampling (bit-exact RNG order) */
        const uint64_t one_b = 0x3FF0000000000000ULL;
        const float64x2_t vone = vdupq_n_f64(1.0);
        float64x2_t vloss0 = vdupq_n_f64(0.0), vloss1 = vdupq_n_f64(0.0);
        for (size_t i = 0; i < n_even; i += 2) {
            uint64_t r0a = one_b | (xo1_next(&st0) >> 12);
            uint64_t r0b = one_b | (xo1_next(&st0) >> 12);
            uint64_t r1a = one_b | (xo1_next(&st1) >> 12);
            uint64_t r1b = one_b | (xo1_next(&st1) >> 12);
            float64x2_t vu0 = vsubq_f64(vreinterpretq_f64_u64((uint64x2_t){r0a, r0b}), vone);
            float64x2_t vu1 = vsubq_f64(vreinterpretq_f64_u64((uint64x2_t){r1a, r1b}), vone);
            float64x2_t vc  = vld1q_f64(c + i);
            uint64x2_t h0 = vcgtq_f64(vld1q_f64(q_cond0 + i), vu0);
            uint64x2_t h1 = vcgtq_f64(vld1q_f64(q_cond1 + i), vu1);
            vloss0 = vaddq_f64(vloss0, vreinterpretq_f64_u64(vandq_u64(h0, vreinterpretq_u64_f64(vc))));
            vloss1 = vaddq_f64(vloss1, vreinterpretq_f64_u64(vandq_u64(h1, vreinterpretq_u64_f64(vc))));
            def0[i]     = (uint8_t)(vgetq_lane_u64(h0, 0) & 1ULL);
            def0[i + 1] = (uint8_t)(vgetq_lane_u64(h0, 1) & 1ULL);
            def1[i]     = (uint8_t)(vgetq_lane_u64(h1, 0) & 1ULL);
            def1[i + 1] = (uint8_t)(vgetq_lane_u64(h1, 1) & 1ULL);
        }
        double loss0 = vaddvq_f64(vloss0);
        double loss1 = vaddvq_f64(vloss1);
        if (N & 1u) {
            size_t i = n_even;
            uint64_t r0 = one_b | (xo1_next(&st0) >> 12);
            uint64_t r1 = one_b | (xo1_next(&st1) >> 12);
            double u0, u1;
            memcpy(&u0, &r0, 8); u0 -= 1.0;
            memcpy(&u1, &r1, 8); u1 -= 1.0;
            uint8_t d0 = (q_cond0[i] > u0) ? 1u : 0u;
            uint8_t d1 = (q_cond1[i] > u1) ? 1u : 0u;
            def0[i] = d0; def1[i] = d1;
            if (d0) loss0 += c[i];
            if (d1) loss1 += c[i];
        }

        float64x2_t vloss = {loss0, loss1};
        float64x2_t varg = vfmsq_f64(vaddq_f64(vld1q_f64(log_wz_pair), vld1q_f64(psi_pair)),
                                     vld1q_f64(th_pair), vloss);
        float64x2_t vw = neon_exp_2d(varg);
        double L_lanes[2] = {loss0, loss1};
        double W_lanes[2] = {vgetq_lane_f64(vw, 0), vgetq_lane_f64(vw, 1)};
        uint8_t *def_ptrs[2] = {def0, def1};

        for (int lane = 0; lane < 2; ++lane) {
            size_t midx = m + (size_t)lane;
            double loss = L_lanes[lane], w_m = W_lanes[lane];
            pairs[midx].L = loss;
            pairs[midx].W = w_m;
            if (loss > is_threshold) {
                n_hits++;
                sum_w_hit += w_m;
                sum_w2_hit += w_m * w_m;
                sum_wl_hit += w_m * loss;
                const uint8_t * restrict df = def_ptrs[lane];
                for (size_t i = 0; i < N; ++i) {
                    if (df[i]) is_rc_tail_i[i] += w_m * c[i];
                }
            }
        }
    }

    double is_tail_prob_x = sum_w_hit / (double)Mis;
    double var_y = (sum_w2_hit / (double)Mis) - is_tail_prob_x * is_tail_prob_x;
    if (var_y < 0.0) var_y = 0.0;
    double is_tail_se_x = sqrt(var_y / (double)Mis);
    double is_tail_es_x = 0.0, is_ess = 0.0, is_vrf = 0.0, is_tail_es_rc_sum = 0.0;
    if (sum_w_hit > 0.0) {
        is_tail_es_x = sum_wl_hit / sum_w_hit;
        double inv_sw = 1.0 / sum_w_hit;
        for (size_t i = 0; i < N; ++i) {
            is_rc_tail_i[i] *= inv_sw;
            is_tail_es_rc_sum += is_rc_tail_i[i];
        }
        is_ess = (sum_w_hit * sum_w_hit) / (sum_w2_hit > 1e-300 ? sum_w2_hit : 1e-300);
    }
    if (is_tail_se_x > 0.0 && is_tail_prob_x > 0.0 && is_tail_prob_x < 1.0) {
        double crude_var = is_tail_prob_x * (1.0 - is_tail_prob_x) / (double)Mis;
        is_vrf = crude_var / (is_tail_se_x * is_tail_se_x);
    }

    sort_lw_desc(pairs, Mis);
    double alphas[2] = {alpha_99, alpha_999};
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

    out->is_tail_prob_x = is_tail_prob_x;
    out->is_tail_se_x = is_tail_se_x;
    out->is_tail_es_x = is_tail_es_x;
    out->is_vrf = is_vrf;
    out->is_ess = is_ess;
    out->is_mean_theta = sum_theta / (double)Mis;
    out->is_hit_rate = (double)n_hits / (double)Mis;
    out->is_var_99 = vars[0];
    out->is_es_99 = ess[0];
    out->is_var_999 = vars[1];
    out->is_es_999 = ess[1];
    out->is_tail_es_rc_sum = is_tail_es_rc_sum;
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
    if (close(out_fd) != 0) return 7;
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

    uint32_t i = 0;
    for (; i + 1u < hdr.count; i += 2u) {
        float64x2_t vx = vld1q_f64(x + i);
        float64x2_t vy;
        float64x2x2_t cs;
        switch (hdr.op_id) {
            case 0u: vy = neon_log_2d(vx); break;
            case 1u: vy = neon_exp_2d(vx); break;
            case 2u: cs = neon_sincos_2d(vx); vy = cs.val[0]; break;
            case 3u: cs = neon_sincos_2d(vx); vy = cs.val[1]; break;
            case 4u: vy = neon_phi_2d(vx); break;
            case 5u: vy = neon_phi_inv_2d(vx); break;
            default: free(out_buf); return 4;
        }
        vst1q_f64(y + i, vy);
    }
    if (i < hdr.count) {
        float64x2_t vx = vdupq_n_f64(x[i]);
        float64x2_t vy;
        float64x2x2_t cs;
        switch (hdr.op_id) {
            case 0u: vy = neon_log_2d(vx); break;
            case 1u: vy = neon_exp_2d(vx); break;
            case 2u: cs = neon_sincos_2d(vx); vy = cs.val[0]; break;
            case 3u: cs = neon_sincos_2d(vx); vy = cs.val[1]; break;
            case 4u: vy = neon_phi_2d(vx); break;
            case 5u: vy = neon_phi_inv_2d(vx); break;
            default: free(out_buf); return 4;
        }
        y[i] = vgetq_lane_f64(vy, 0);
    }
    uint64_t t1 = read_cntvct();
    for (uint32_t j = 0; j < hdr.count; ++j) {
        if (!is_finite_f64(y[j])) {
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
    if (fstat(in_fd, &st_in) != 0) { (void)close(in_fd); return 2; }
    if (st_in.st_size < 0 || (uint64_t)st_in.st_size > (256ULL * 1024ULL * 1024ULL)) {
        (void)close(in_fd); return 2;
    }
    size_t in_size = (size_t)st_in.st_size;
    if (in_size < 32) { (void)close(in_fd); return 4; }

    uint8_t *in_buf = (uint8_t *)mmap(NULL, in_size, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) { (void)close(in_fd); return 2; }
    size_t got = 0;
    while (got < in_size) {
        ssize_t r = read(in_fd, in_buf + got, in_size - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            munmap(in_buf, in_size); (void)close(in_fd); return 2;
        }
        if (r == 0) { munmap(in_buf, in_size); (void)close(in_fd); return 2; }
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
        munmap(in_buf, in_size); (void)close(in_fd); return 4;
    }

    InHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (hdr.version != VERSION_1 || hdr.flags == 0u || (hdr.flags & ~7u) != 0u ||
        hdr.n_obligors == 0u || hdr.n_obligors > MAX_OBLIGORS ||
        hdr.n_factors == 0u || hdr.n_factors > MAX_FACTORS ||
        hdr.n_mc > MAX_MC || hdr.n_is > MAX_IS || hdr.pad0 != 0u) {
        munmap(in_buf, in_size); (void)close(in_fd); return 4;
    }
    if ((hdr.flags & FLAG_MC) && (hdr.n_mc < 16u || (hdr.n_mc & 7u) != 0u)) {
        munmap(in_buf, in_size); (void)close(in_fd); return 4;
    }
    if ((hdr.flags & FLAG_IS) && (hdr.n_is < 16u || (hdr.n_is & 7u) != 0u)) {
        munmap(in_buf, in_size); (void)close(in_fd); return 4;
    }

    const size_t N = hdr.n_obligors;
    const size_t K = hdr.n_factors;
    const size_t expected_in = sizeof(InHeader) + (3u + K) * N * sizeof(double);
    if (in_size != expected_in) {
        munmap(in_buf, in_size); (void)close(in_fd); return 4;
    }

    if (!is_finite_f64(hdr.alpha_99) || !is_finite_f64(hdr.alpha_999) ||
        !is_finite_f64(hdr.is_threshold)) {
        munmap(in_buf, in_size); (void)close(in_fd); return 5;
    }
    for (size_t k = 0; k < 8; ++k) {
        if (!is_finite_f64(hdr.is_mu[k])) { munmap(in_buf, in_size); (void)close(in_fd); return 5; }
        if (k >= K) {
            uint64_t mbits;
            memcpy(&mbits, &hdr.is_mu[k], sizeof(mbits));
            if (mbits != 0ULL) { munmap(in_buf, in_size); (void)close(in_fd); return 4; }
        }
        if (k < K && fabs(hdr.is_mu[k]) > 12.0) { munmap(in_buf, in_size); (void)close(in_fd); return 6; }
    }
    if (hdr.alpha_99 <= 0.5 || hdr.alpha_99 >= 0.99999 ||
        hdr.alpha_999 <= hdr.alpha_99 || hdr.alpha_999 >= 0.999999) {
        munmap(in_buf, in_size); (void)close(in_fd); return 6;
    }

    const double *ead = (const double *)(in_buf + sizeof(InHeader));
    const double *lgd = ead + N;
    const double *pd  = lgd + N;
    const double *loadings = pd + N;
    for (size_t i = 0; i < (3u + K) * N; ++i) {
        if (!is_finite_f64(ead[i])) { munmap(in_buf, in_size); (void)close(in_fd); return 5; }
    }

    size_t N_pad = (N + 3u) & ~3u;
    double *c = (double *)calloc(N_pad, sizeof(double));
    double *sqrt_rho = (double *)calloc(N_pad, sizeof(double));
    double *b_vec = (double *)calloc(N_pad, sizeof(double));
    double *d_over_b = (double *)calloc(N_pad, sizeof(double));
    double *sr_over_b = (double *)calloc(N_pad, sizeof(double));
    double *a_tilde = (double *)calloc(N_pad * K, sizeof(double));
    double *a_tilde_fm = (hdr.flags & FLAG_IS) ? (double *)calloc(N_pad * K, sizeof(double)) : NULL;
    if (!c || !sqrt_rho || !b_vec || !d_over_b || !sr_over_b || !a_tilde ||
        ((hdr.flags & FLAG_IS) && !a_tilde_fm)) {
        free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
        munmap(in_buf, in_size); (void)close(in_fd); return 7;
    }

    double total_ead = 0.0, total_el_cap = 0.0, c_max = 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (ead[i] <= 0.0 || lgd[i] <= 0.0 || lgd[i] > 1.0 ||
            pd[i] <= 1e-12 || pd[i] >= 1.0 - 1e-12) {
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
            munmap(in_buf, in_size); (void)close(in_fd); return 6;
        }
        double rho_i = 0.0;
        for (size_t k = 0; k < K; ++k) {
            double ak = loadings[k * N + i];
            rho_i += ak * ak;
        }
        if (rho_i <= 0.0 || rho_i >= 1.0) {
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
            munmap(in_buf, in_size); (void)close(in_fd); return 6;
        }
        c[i] = ead[i] * lgd[i];
        total_ead += ead[i];
        total_el_cap += c[i];
        if (c[i] > c_max) c_max = c[i];
        sqrt_rho[i] = sqrt(rho_i);
        b_vec[i] = sqrt(1.0 - rho_i);
    }
    if (!is_finite_f64(total_ead) || !is_finite_f64(total_el_cap)) {
        free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
        munmap(in_buf, in_size); (void)close(in_fd); return 6;
    }
    if ((hdr.flags & (FLAG_MC | FLAG_IS)) &&
        (hdr.is_threshold <= 0.0 || hdr.is_threshold >= total_el_cap)) {
        free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
        munmap(in_buf, in_size); (void)close(in_fd); return 6;
    }

    size_t out_size = sizeof(OutHeader) + 6u * N * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_size);
    double *L_raw   = (hdr.flags & FLAG_MC) ? (double *)malloc(hdr.n_mc * sizeof(double)) : NULL;
    double *L_work  = (hdr.flags & FLAG_MC) ? (double *)malloc(hdr.n_mc * sizeof(double)) : NULL;
    double *p_cond  = (hdr.flags & FLAG_IS) ? (double *)calloc(N_pad, sizeof(double)) : NULL;
    double *q_cond0 = (hdr.flags & FLAG_IS) ? (double *)calloc(N_pad, sizeof(double)) : NULL;
    double *q_cond1 = (hdr.flags & FLAG_IS) ? (double *)calloc(N_pad, sizeof(double)) : NULL;
    uint8_t *def0   = (hdr.flags & FLAG_IS) ? (uint8_t *)malloc(N_pad) : NULL;
    uint8_t *def1   = (hdr.flags & FLAG_IS) ? (uint8_t *)malloc(N_pad) : NULL;
    LWPair *pairs   = (hdr.flags & FLAG_IS) ? (LWPair *)malloc(hdr.n_is * sizeof(LWPair)) : NULL;
    if (!out_buf ||
        ((hdr.flags & FLAG_MC) && (!L_raw || !L_work)) ||
        ((hdr.flags & FLAG_IS) && (!p_cond || !q_cond0 || !q_cond1 || !def0 || !def1 || !pairs))) {
        free(L_raw); free(L_work); free(p_cond); free(q_cond0); free(q_cond1);
        free(def0); free(def1); free(pairs); free(out_buf);
        free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
        munmap(in_buf, in_size); (void)close(in_fd); return 7;
    }

    memset(out_buf, 0, out_size);
    if (hdr.flags & FLAG_MC) {
        memset(L_raw, 0, hdr.n_mc * sizeof(double));
        memset(L_work, 0, hdr.n_mc * sizeof(double));
    }
    if (hdr.flags & FLAG_IS) {
        memset(p_cond, 0, N_pad * sizeof(double));
        memset(q_cond0, 0, N_pad * sizeof(double));
        memset(q_cond1, 0, N_pad * sizeof(double));
        memset(def0, 0, N_pad);
        memset(def1, 0, N_pad);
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

    for (size_t i = 0; i < N; i += 2) {
        double p0 = pd[i];
        double p1 = (i + 1 < N) ? pd[i + 1] : p0;
        float64x2_t vd = neon_phi_inv_2d((float64x2_t){p0, p1});
        double inv_b0 = 1.0 / b_vec[i];
        d_over_b[i] = vgetq_lane_f64(vd, 0) * inv_b0;
        sr_over_b[i] = sqrt_rho[i] * inv_b0;
        for (size_t k = 0; k < K; ++k) {
            double v = loadings[k * N + i] * inv_b0;
            a_tilde[i * K + k] = v;
            if (a_tilde_fm) a_tilde_fm[k * N_pad + i] = v;
        }
        if (i + 1 < N) {
            double inv_b1 = 1.0 / b_vec[i + 1];
            d_over_b[i + 1] = vgetq_lane_f64(vd, 1) * inv_b1;
            sr_over_b[i + 1] = sqrt_rho[i + 1] * inv_b1;
            for (size_t k = 0; k < K; ++k) {
                double v = loadings[k * N + (i + 1)] * inv_b1;
                a_tilde[(i + 1) * K + k] = v;
                if (a_tilde_fm) a_tilde_fm[k * N_pad + (i + 1)] = v;
            }
        }
    }

    Stage1Out s1 = {0};
    Stage2Out s2 = {0};
    Stage3Out s3 = {0};

    uint64_t t_s1_0 = read_cntvct();
    if (hdr.flags & FLAG_VASICEK) {
        stage1_vasicek(N, hdr.alpha_99, hdr.alpha_999, c, pd, d_over_b, sr_over_b,
                       vas_el_i, vas_var999_i, vas_es999_i, &s1);
    }
    uint64_t t_s1_1 = read_cntvct();

    uint64_t t_s2_0 = read_cntvct();
    if (hdr.flags & FLAG_MC) {
        stage2_mc(N, K, hdr.n_mc, hdr.seed, hdr.alpha_99, hdr.alpha_999, hdr.is_threshold,
                  c, d_over_b, a_tilde, L_raw, L_work, mc_rc_es99_i, mc_rc_es999_i, &s2);
    }
    uint64_t t_s2_1 = read_cntvct();

    uint64_t t_s3_0 = read_cntvct();
    if (hdr.flags & FLAG_IS) {
        stage3_is(N, N_pad, K, hdr.n_is, hdr.seed, hdr.alpha_99, hdr.alpha_999, hdr.is_threshold,
                  c_max, hdr.is_mu, c, d_over_b, a_tilde_fm, p_cond, q_cond0, q_cond1,
                  def0, def1, pairs, is_rc_tail_i, &s3);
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

    oh->f[0] = s1.vas_el;        oh->f[1] = s1.vas_ul;
    oh->f[2] = s1.vas_var_99;    oh->f[3] = s1.vas_var_999;
    oh->f[4] = s1.vas_es_99;     oh->f[5] = s1.vas_es_999;
    oh->f[6] = s2.mc_el;         oh->f[7] = s2.mc_ul;
    oh->f[8] = s2.mc_var_99;     oh->f[9] = s2.mc_var_999;
    oh->f[10] = s2.mc_es_99;     oh->f[11] = s2.mc_es_999;
    oh->f[12] = s2.mc_tail_prob_x; oh->f[13] = s2.mc_tail_se_x; oh->f[14] = s2.mc_tail_es_x;
    oh->f[15] = s3.is_tail_prob_x; oh->f[16] = s3.is_tail_se_x; oh->f[17] = s3.is_tail_es_x;
    oh->f[18] = s3.is_vrf;         oh->f[19] = s3.is_ess;
    oh->f[20] = s3.is_mean_theta;  oh->f[21] = s3.is_hit_rate;
    oh->f[22] = s3.is_var_99;      oh->f[23] = s3.is_var_999;
    oh->f[24] = s3.is_es_99;       oh->f[25] = s3.is_es_999;
    oh->f[26] = total_ead;         oh->f[27] = total_el_cap;
    oh->f[28] = ((hdr.flags & FLAG_VASICEK) && (hdr.flags & FLAG_MC)) ? (s2.mc_var_999 - s1.vas_var_999) : 0.0;
    oh->f[29] = s2.mc_es99_rc_sum;
    oh->f[30] = s2.mc_es999_rc_sum;
    oh->f[31] = s3.is_tail_es_rc_sum;

    for (int i = 0; i < 32; ++i) {
        if (!is_finite_f64(oh->f[i])) {
            free(L_raw); free(L_work); free(p_cond); free(q_cond0); free(q_cond1);
            free(def0); free(def1); free(pairs); free(out_buf);
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
            munmap(in_buf, in_size); (void)close(in_fd); return 6;
        }
    }
    const double *out_arr = (const double *)(out_buf + sizeof(OutHeader));
    for (size_t i = 0; i < 6u * N; ++i) {
        if (!is_finite_f64(out_arr[i])) {
            free(L_raw); free(L_work); free(p_cond); free(q_cond0); free(q_cond1);
            free(def0); free(def1); free(pairs); free(out_buf);
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
            munmap(in_buf, in_size); (void)close(in_fd); return 6;
        }
    }

    int rc = write_checked_output(in_fd, &st_in, argv[2], out_buf, out_size);
    free(L_raw); free(L_work); free(p_cond); free(q_cond0); free(q_cond1);
    free(def0); free(def1); free(pairs); free(out_buf);
    free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde); free(a_tilde_fm);
    munmap(in_buf, in_size);
    if (close(in_fd) != 0 && rc == 0) rc = 2;
    return rc;
}
