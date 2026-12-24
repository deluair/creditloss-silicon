/*
 * Fair explicit ARM64+NEON intrinsics C baseline for deluair/creditloss-silicon.
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror
 *
 * Uses genuine <arm_neon.h> FP64 NEON (.2d) vectorized Estrin log, split-k exp,
 * Estrin sincos, Cody erfc/Phi, Xoshiro256**, 4-wide/8-wide scenario tiling in
 * Stage 2, and vectorized obligor loops in Stages 1 & 3 (zero handicapping!).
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
#define STAGE_TAG_IS 0x9E3779B97F4A7C15ULL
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

/* --- Vectorized NEON FP64 Transcendentals (Estrin, Subnormal-Safe, Split-k) --- */

static inline float64x2_t neon_log_2d(float64x2_t x) {
    /* Subnormal-safe branchless 2^54 scaling */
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

    /* Estrin degree-19 odd polynomial */
    float64x2_t p01 = vfmaq_f64(one, u2, vdupq_n_f64(1.0 / 3.0));
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), u2, vdupq_n_f64(1.0 / 7.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), u2, vdupq_n_f64(1.0 / 11.0));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), u2, vdupq_n_f64(1.0 / 15.0));
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), u2, vdupq_n_f64(1.0 / 19.0));

    float64x2_t q0 = vfmaq_f64(p01, u4, p23);
    float64x2_t q1 = vfmaq_f64(p45, u4, p67);
    float64x2_t q2 = vfmaq_f64(q1, u8, p89);
    float64x2_t poly = vfmaq_f64(q0, u8, q2);

    float64x2_t ef = vcvtq_f64_s64(e);
    float64x2_t res = vmulq_f64(vmulq_f64(vdupq_n_f64(2.0), u), poly);
    res = vfmaq_f64(res, ef, vdupq_n_f64(1.90821492927058770002e-10));
    res = vfmaq_f64(res, ef, vdupq_n_f64(0.693147180369123816490));
    return res;
}

static inline float64x2_t neon_exp_2d(float64x2_t x) {
    /* Split-k 2^k1 * 2^k2 covering [-745.1332, +709.7827] */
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

static inline void neon_sincos_2d(float64x2_t theta, float64x2_t *out_cos, float64x2_t *out_sin) {
    /* Cody-Waite pi/2 reduction + Estrin degree-15/16 sin & cos */
    float64x2_t kf = vrndnq_f64(vmulq_f64(theta, vdupq_n_f64(0.636619772367581343076)));
    float64x2_t r = vfmsq_f64(theta, kf, vdupq_n_f64(1.5707963267341256));
    r = vfmsq_f64(r, kf, vdupq_n_f64(6.077100506303966e-11));
    r = vfmsq_f64(r, kf, vdupq_n_f64(2.0222662487959506e-21));

    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    /* sin(r) = r * (1 - r^2/3! + r^4/5! - ... - r^14/15!) */
    float64x2_t s01 = vfmaq_f64(vdupq_n_f64(1.0), r2, vdupq_n_f64(-1.0 / 6.0));
    float64x2_t s23 = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r2, vdupq_n_f64(-1.0 / 5040.0));
    float64x2_t s45 = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), r2, vdupq_n_f64(-1.0 / 39916800.0));
    float64x2_t s67 = vfmaq_f64(vdupq_n_f64(1.0 / 6227020800.0), r2, vdupq_n_f64(-1.0 / 1307674368000.0));
    float64x2_t sr = vmulq_f64(r, vfmaq_f64(vfmaq_f64(s01, r4, s23), r8, vfmaq_f64(s45, r4, s67)));

    /* cos(r) = 1 - r^2/2! + r^4/4! - ... + r^16/16! */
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
    *out_sin = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(sv), sin_neg));
    *out_cos = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(cv), cos_neg));
}

static inline float64x2_t neon_erfc_pos_2d(float64x2_t x) {
    /* Cody (1969) 3-region rational erfc(x >= 0) in pure NEON */
    uint64x2_t m_r1 = vcleq_f64(x, vdupq_n_f64(0.46875));
    uint64x2_t m_r3 = vcgtq_f64(x, vdupq_n_f64(4.0));
    uint64x2_t any_r1_r3 = vorrq_u64(m_r1, m_r3);

    /* Region 2 fast path */
    float64x2_t res_r2;
    {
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
        res_r2 = vmulq_f64(vmulq_f64(neon_exp_2d(vnegq_f64(vmulq_f64(ysq, ysq))),
                                     neon_exp_2d(vnegq_f64(del))), rat);
    }

    if ((vgetq_lane_u64(any_r1_r3, 0) | vgetq_lane_u64(any_r1_r3, 1)) == 0ULL) {
        return res_r2;
    }

    float64x2_t res = res_r2;
    if ((vgetq_lane_u64(m_r1, 0) | vgetq_lane_u64(m_r1, 1)) != 0ULL) {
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
        float64x2_t res_r1 = vsubq_f64(vdupq_n_f64(1.0), vmulq_f64(x, vdivq_f64(num, den)));
        res = vbslq_f64(m_r1, res_r1, res);
    }
    if ((vgetq_lane_u64(m_r3, 0) | vgetq_lane_u64(m_r3, 1)) != 0ULL) {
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
        float64x2_t res_r3 = vdivq_f64(
            vmulq_f64(vmulq_f64(neon_exp_2d(vnegq_f64(vmulq_f64(ysq, ysq))),
                                neon_exp_2d(vnegq_f64(del))), rat), xc);
        uint64x2_t ok = vcleq_f64(xc, vdupq_n_f64(27.2));
        res_r3 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(res_r3), ok));
        res = vbslq_f64(m_r3, res_r3, res);
    }
    return res;
}

static inline float64x2_t neon_phi_2d(float64x2_t z) {
    float64x2_t ax = vabsq_f64(vmulq_f64(z, vdupq_n_f64(INV_SQRT2)));
    float64x2_t h = vmulq_f64(vdupq_n_f64(0.5), neon_erfc_pos_2d(ax));
    uint64x2_t pos = vcgeq_f64(z, vdupq_n_f64(0.0));
    return vbslq_f64(pos, vsubq_f64(vdupq_n_f64(1.0), h), h);
}

static inline float64x2_t neon_phi_inv_2d(float64x2_t p) {
    uint64x2_t upper = vcgtq_f64(p, vdupq_n_f64(0.5));
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t pm = vbslq_f64(upper, vsubq_f64(one, p), p);
    uint64x2_t tail = vcltq_f64(pm, vdupq_n_f64(0.02425));

    /* Central branch */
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
        float64x2_t q = vsqrtq_f64(vmulq_f64(vdupq_n_f64(-2.0), neon_log_2d(pm)));
        float64x2_t nt = vdupq_n_f64(-7.784894002430293e-03);
        nt = vfmaq_f64(vdupq_n_f64(-3.223964580411365e-01), nt, q);
        nt = vfmaq_f64(vdupq_n_f64(-2.400758277161838e+00), nt, q);
        nt = vfmaq_f64(vdupq_n_f64(-2.549732539343734e+00), nt, q);
        nt = vfmaq_f64(vdupq_n_f64(4.374664141464968e+00), nt, q);
        nt = vfmaq_f64(vdupq_n_f64(2.938163982698783e+00), nt, q);
        float64x2_t dt = vdupq_n_f64(7.784695709041462e-03);
        dt = vfmaq_f64(vdupq_n_f64(3.224671290700398e-01), dt, q);
        dt = vfmaq_f64(vdupq_n_f64(2.445134137142996e+00), dt, q);
        dt = vfmaq_f64(vdupq_n_f64(3.754408661907416e+00), dt, q);
        dt = vfmaq_f64(one, dt, q);
        x = vbslq_f64(tail, vdivq_f64(nt, dt), x);
    }
    /* One cancellation-free Halley step */
    float64x2_t e = vsubq_f64(neon_phi_2d(x), pm);
    float64x2_t u = vmulq_f64(vmulq_f64(e, vdupq_n_f64(2.50662827463100050242)),
                              neon_exp_2d(vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(x, x))));
    x = vsubq_f64(x, vdivq_f64(u, vfmaq_f64(one, vdupq_n_f64(0.5), vmulq_f64(x, u))));
    return vbslq_f64(upper, vnegq_f64(x), x);
}

/* --- Vectorized NEON Xoshiro256** (2 independent streams per state) --- */
typedef struct {
    uint64x2_t s0, s1, s2, s3;
} Xoshiro2d;

static inline uint64_t splitmix64_next(uint64_t *sm) {
    *sm += GOLDEN_GAMMA;
    uint64_t z = *sm;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void xoshiro2d_seed(Xoshiro2d *st, uint64_t seed, uint64_t tag, uint64_t idx0) {
    uint64_t sm0 = seed ^ tag ^ (idx0 * GOLDEN_GAMMA);
    uint64_t sm1 = seed ^ tag ^ ((idx0 + 1ULL) * GOLDEN_GAMMA);
    uint64_t a0 = splitmix64_next(&sm0), a1 = splitmix64_next(&sm1);
    uint64_t b0 = splitmix64_next(&sm0), b1 = splitmix64_next(&sm1);
    uint64_t c0 = splitmix64_next(&sm0), c1 = splitmix64_next(&sm1);
    uint64_t d0 = splitmix64_next(&sm0), d1 = splitmix64_next(&sm1);
    uint64_t t0[2] = {a0, a1}, t1[2] = {b0, b1}, t2[2] = {c0, c1}, t3[2] = {d0, d1};
    st->s0 = vld1q_u64(t0);
    st->s1 = vld1q_u64(t1);
    st->s2 = vld1q_u64(t2);
    st->s3 = vld1q_u64(t3);
}

static inline uint64x2_t xoshiro2d_next(Xoshiro2d *st) {
    uint64x2_t s1 = st->s1;
    uint64x2_t t5 = vaddq_u64(s1, vshlq_n_u64(s1, 2));
    uint64x2_t rot7 = vorrq_u64(vshlq_n_u64(t5, 7), vshrq_n_u64(t5, 57));
    uint64x2_t res = vaddq_u64(rot7, vshlq_n_u64(rot7, 3));

    uint64x2_t t = vshlq_n_u64(s1, 17);
    st->s2 = veorq_u64(st->s2, st->s0);
    st->s3 = veorq_u64(st->s3, st->s1);
    st->s1 = veorq_u64(st->s1, st->s2);
    st->s0 = veorq_u64(st->s0, st->s3);
    st->s2 = veorq_u64(st->s2, t);
    st->s3 = vorrq_u64(vshlq_n_u64(st->s3, 45), vshrq_n_u64(st->s3, 19));
    return res;
}

static inline void neon_box_muller_pair(Xoshiro2d *st, float64x2_t *z0, float64x2_t *z1) {
    uint64x2_t r1 = xoshiro2d_next(st);
    uint64x2_t r2 = xoshiro2d_next(st);
    uint64x2_t one_bits = vdupq_n_u64(0x3FF0000000000000ULL);
    float64x2_t u1 = vsubq_f64(vdupq_n_f64(2.0),
                               vreinterpretq_f64_u64(vorrq_u64(one_bits, vshrq_n_u64(r1, 12))));
    float64x2_t u2 = vsubq_f64(vreinterpretq_f64_u64(vorrq_u64(one_bits, vshrq_n_u64(r2, 12))),
                               vdupq_n_f64(1.0));
    float64x2_t rad = vsqrtq_f64(vmulq_f64(vdupq_n_f64(-2.0), neon_log_2d(u1)));
    float64x2_t ang = vmulq_f64(vdupq_n_f64(TWO_PI), u2);
    float64x2_t cv, sv;
    neon_sincos_2d(ang, &cv, &sv);
    *z0 = vmulq_f64(rad, cv);
    *z1 = vmulq_f64(rad, sv);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t xoshiro_scalar_next(uint64_t s[4]) {
    const uint64_t res = rotl64(s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t; s[3] = rotl64(s[3], 45);
    return res;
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
        float64x2_t vy, vc, vs;
        switch (hdr.op_id) {
            case 0u: vy = neon_log_2d(vx); break;
            case 1u: vy = neon_exp_2d(vx); break;
            case 2u: neon_sincos_2d(vx, &vc, &vs); vy = vc; break;
            case 3u: neon_sincos_2d(vx, &vc, &vs); vy = vs; break;
            case 4u: vy = neon_phi_2d(vx); break;
            case 5u: vy = neon_phi_inv_2d(vx); break;
            default: free(out_buf); return 4;
        }
        vst1q_f64(y + i, vy);
    }
    if (i < hdr.count) {
        float64x2_t vx = vdupq_n_f64(x[i]);
        float64x2_t vy, vc, vs;
        switch (hdr.op_id) {
            case 0u: vy = neon_log_2d(vx); break;
            case 1u: vy = neon_exp_2d(vx); break;
            case 2u: neon_sincos_2d(vx, &vc, &vs); vy = vc; break;
            case 3u: neon_sincos_2d(vx, &vc, &vs); vy = vs; break;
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
        munmap(in_buf, in_size); (void)close(in_fd); return rc;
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
        if (k >= K && hdr.is_mu[k] != 0.0) { munmap(in_buf, in_size); (void)close(in_fd); return 4; }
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

    size_t N_pad = (N + 1u) & ~1u;
    double *c = (double *)calloc(N_pad, sizeof(double));
    double *sqrt_rho = (double *)calloc(N_pad, sizeof(double));
    double *b_vec = (double *)calloc(N_pad, sizeof(double));
    double *d_over_b = (double *)calloc(N_pad, sizeof(double));
    double *sr_over_b = (double *)calloc(N_pad, sizeof(double));
    double *a_tilde = (double *)calloc(N_pad * K, sizeof(double));
    if (!c || !sqrt_rho || !b_vec || !d_over_b || !sr_over_b || !a_tilde) {
        free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
        munmap(in_buf, in_size); (void)close(in_fd); return 7;
    }

    double total_ead = 0.0, total_el_cap = 0.0, c_max = 0.0;
    for (size_t i = 0; i < N; ++i) {
        if (ead[i] <= 0.0 || lgd[i] <= 0.0 || lgd[i] > 1.0 ||
            pd[i] <= 1e-12 || pd[i] >= 1.0 - 1e-12) {
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
            munmap(in_buf, in_size); (void)close(in_fd); return 6;
        }
        double rho_i = 0.0;
        for (size_t k = 0; k < K; ++k) {
            double ak = loadings[k * N + i];
            rho_i += ak * ak;
        }
        if (rho_i <= 0.0 || rho_i >= 1.0) {
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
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
        free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
        munmap(in_buf, in_size); (void)close(in_fd); return 6;
    }
    if ((hdr.flags & (FLAG_MC | FLAG_IS)) &&
        (hdr.is_threshold <= 0.0 || hdr.is_threshold >= total_el_cap)) {
        free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
        munmap(in_buf, in_size); (void)close(in_fd); return 6;
    }

    size_t out_size = sizeof(OutHeader) + 6u * N * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_size);
    if (!out_buf) {
        free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
        munmap(in_buf, in_size); (void)close(in_fd); return 7;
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

    /* Precompute d/b, sr/b, a_tilde in NEON .2d */
    for (size_t i = 0; i < N; i += 2) {
        double p0 = pd[i];
        double p1 = (i + 1 < N) ? pd[i + 1] : p0;
        double pv[2] = {p0, p1};
        float64x2_t vd = neon_phi_inv_2d(vld1q_f64(pv));
        double d0 = vgetq_lane_f64(vd, 0);
        double inv_b0 = 1.0 / b_vec[i];
        d_over_b[i] = d0 * inv_b0;
        sr_over_b[i] = sqrt_rho[i] * inv_b0;
        for (size_t k = 0; k < K; ++k) a_tilde[i * K + k] = loadings[k * N + i] * inv_b0;
        if (i + 1 < N) {
            double d1 = vgetq_lane_f64(vd, 1);
            double inv_b1 = 1.0 / b_vec[i + 1];
            d_over_b[i + 1] = d1 * inv_b1;
            sr_over_b[i + 1] = sqrt_rho[i + 1] * inv_b1;
            for (size_t k = 0; k < K; ++k) a_tilde[(i + 1) * K + k] = loadings[k * N + (i + 1)] * inv_b1;
        }
    }

    /* --- Stage 1: Vectorized NEON Vasicek ASRF + 32-pt GL ES & 64-pt GL UL --- */
    uint64_t t_s1_0 = read_cntvct();
    double vas_el = 0.0, vas_ul = 0.0, vas_var_99 = 0.0, vas_var_999 = 0.0;
    double vas_es_99 = 0.0, vas_es_999 = 0.0;

    if (hdr.flags & FLAG_VASICEK) {
        double ab[2] = {hdr.alpha_99, hdr.alpha_999};
        float64x2_t vz = neon_phi_inv_2d(vld1q_f64(ab));
        double z99 = vgetq_lane_f64(vz, 0);
        double z999 = vgetq_lane_f64(vz, 1);
        double half_w = 4.25;
        double inv_t99 = 1.0 / (1.0 - hdr.alpha_99);
        double inv_t999 = 1.0 / (1.0 - hdr.alpha_999);

        double zq99[32], wq99[32], zq999[32], wq999[32];
        for (int q = 0; q < 16; ++q) {
            double x = GL32_POS_X[q], w = GL32_POS_W[q];
            double z99_m = (z99 + half_w) - half_w * x;
            double z99_p = (z99 + half_w) + half_w * x;
            double z99_arr[2] = {z99_m, z99_p};
            float64x2_t vzm = vld1q_f64(z99_arr);
            float64x2_t e99 = neon_exp_2d(vmulq_f64(vdupq_n_f64(-0.5), vmulq_f64(vzm, vzm)));
            float64x2_t w99 = vmulq_f64(e99, vdupq_n_f64(half_w * w * INV_SQRT2PI * inv_t99));
            vst1q_f64(zq99 + 2 * q, vzm);
            vst1q_f64(wq99 + 2 * q, w99);

            double z999_m = (z999 + half_w) - half_w * x;
            double z999_p = (z999 + half_w) + half_w * x;
            double z999_arr[2] = {z999_m, z999_p};
            float64x2_t vz3 = vld1q_f64(z999_arr);
            float64x2_t e999 = neon_exp_2d(vmulq_f64(vdupq_n_f64(-0.5), vmulq_f64(vz3, vz3)));
            float64x2_t w999 = vmulq_f64(e999, vdupq_n_f64(half_w * w * INV_SQRT2PI * inv_t999));
            vst1q_f64(zq999 + 2 * q, vz3);
            vst1q_f64(wq999 + 2 * q, w999);
        }

        float64x2_t vz99 = vdupq_n_f64(z99);
        float64x2_t vz999 = vdupq_n_f64(z999);
        for (size_t i = 0; i < N; i += 2) {
            float64x2_t vc = vld1q_f64(c + i);
            double p0 = pd[i], p1 = (i + 1 < N) ? pd[i + 1] : 0.0;
            double pv[2] = {p0, p1};
            float64x2_t vpd = vld1q_f64(pv);
            float64x2_t vdb = vld1q_f64(d_over_b + i);
            float64x2_t vsb = vld1q_f64(sr_over_b + i);

            float64x2_t vel = vmulq_f64(vc, vpd);
            float64x2_t vv99 = vmulq_f64(vc, neon_phi_2d(vfmaq_f64(vdb, vsb, vz99)));
            float64x2_t vv999 = vmulq_f64(vc, neon_phi_2d(vfmaq_f64(vdb, vsb, vz999)));

            float64x2_t es99 = vdupq_n_f64(0.0), es999 = vdupq_n_f64(0.0);
            for (int q = 0; q < 32; ++q) {
                es99 = vfmaq_f64(es99, vdupq_n_f64(wq99[q]),
                                 neon_phi_2d(vfmaq_f64(vdb, vsb, vdupq_n_f64(zq99[q]))));
                es999 = vfmaq_f64(es999, vdupq_n_f64(wq999[q]),
                                  neon_phi_2d(vfmaq_f64(vdb, vsb, vdupq_n_f64(zq999[q]))));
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
        for (int half = 0; half < 2; ++half) {
            double ctr = (half == 0) ? -half_w : half_w;
            for (int q = 0; q < 16; ++q) {
                double xs[2] = {ctr - half_w * GL32_POS_X[q], ctr + half_w * GL32_POS_X[q]};
                for (int sgn = 0; sgn < 2; ++sgn) {
                    double z = xs[sgn];
                    float64x2_t vz_s = vdupq_n_f64(z);
                    float64x2_t acc = vdupq_n_f64(0.0);
                    for (size_t i = 0; i < N; i += 2) {
                        float64x2_t vc = vld1q_f64(c + i);
                        float64x2_t vdb = vld1q_f64(d_over_b + i);
                        float64x2_t vsb = vld1q_f64(sr_over_b + i);
                        float64x2_t vph = neon_phi_2d(vfmaq_f64(vdb, vsb, vz_s));
                        acc = vfmaq_f64(acc, vc, vph);
                    }
                    double Lz = vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1);
                    double w = half_w * GL32_POS_W[q] * INV_SQRT2PI * exp(-0.5 * z * z);
                    e_l2 += w * Lz * Lz;
                }
            }
        }
        double var_vas = e_l2 - vas_el * vas_el;
        vas_ul = (var_vas > 0.0) ? sqrt(var_vas) : 0.0;
    }
    uint64_t t_s1_1 = read_cntvct();

    /* --- Stage 2: 8-Scenario-Tiled NEON Multi-Factor Gaussian Copula MC --- */
    uint64_t t_s2_0 = read_cntvct();
    double mc_el = 0.0, mc_ul = 0.0, mc_var_99 = 0.0, mc_var_999 = 0.0;
    double mc_es_99 = 0.0, mc_es_999 = 0.0;
    double mc_tail_prob_x = 0.0, mc_tail_se_x = 0.0, mc_tail_es_x = 0.0;
    double mc_es99_rc_sum = 0.0, mc_es999_rc_sum = 0.0;

    if (hdr.flags & FLAG_MC) {
        const size_t M = hdr.n_mc;
        double *L_raw = (double *)malloc(M * sizeof(double));
        double *L_work = (double *)malloc(M * sizeof(double));
        if (!L_raw || !L_work) {
            free(L_raw); free(L_work); free(out_buf);
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
            munmap(in_buf, in_size); (void)close(in_fd); return 7;
        }
        double sum_L = 0.0, sum_L2 = 0.0, sum_Lx = 0.0;
        uint64_t n_x = 0;

        for (size_t m = 0; m < M; m += 8) {
            Xoshiro2d st[4];
            for (int p = 0; p < 4; ++p) xoshiro2d_seed(&st[p], hdr.seed, STAGE_TAG_MC, (uint64_t)(m + 2 * p));

            float64x2_t Z[8][4];
            for (size_t k = 0; k < K; k += 2) {
                for (int p = 0; p < 4; ++p) {
                    float64x2_t z0, z1;
                    neon_box_muller_pair(&st[p], &z0, &z1);
                    Z[k][p] = z0;
                    if (k + 1 < K) Z[k + 1][p] = z1;
                }
            }

            float64x2_t Lacc[4] = {vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0)};
            for (size_t i = 0; i < N; i += 2) {
                float64x2_t e0[4], e1[4];
                for (int p = 0; p < 4; ++p) neon_box_muller_pair(&st[p], &e0[p], &e1[p]);

                float64x2_t th0_base = vdupq_n_f64(d_over_b[i]);
                float64x2_t vc0 = vdupq_n_f64(c[i]);
                const double *at0 = a_tilde + i * K;
                for (int p = 0; p < 4; ++p) {
                    float64x2_t th = th0_base;
                    for (size_t k = 0; k < K; ++k) th = vfmsq_f64(th, vdupq_n_f64(at0[k]), Z[k][p]);
                    uint64x2_t hit = vcgeq_f64(th, e0[p]);
                    Lacc[p] = vaddq_f64(Lacc[p], vreinterpretq_f64_u64(vandq_u64(hit, vreinterpretq_u64_f64(vc0))));
                }
                if (i + 1 < N) {
                    float64x2_t th1_base = vdupq_n_f64(d_over_b[i + 1]);
                    float64x2_t vc1 = vdupq_n_f64(c[i + 1]);
                    const double *at1 = a_tilde + (i + 1) * K;
                    for (int p = 0; p < 4; ++p) {
                        float64x2_t th = th1_base;
                        for (size_t k = 0; k < K; ++k) th = vfmsq_f64(th, vdupq_n_f64(at1[k]), Z[k][p]);
                        uint64x2_t hit = vcgeq_f64(th, e1[p]);
                        Lacc[p] = vaddq_f64(Lacc[p], vreinterpretq_f64_u64(vandq_u64(hit, vreinterpretq_u64_f64(vc1))));
                    }
                }
            }
            for (int p = 0; p < 4; ++p) {
                vst1q_f64(L_raw + m + 2 * p, Lacc[p]);
                vst1q_f64(L_work + m + 2 * p, Lacc[p]);
            }
            for (size_t l = 0; l < 8; ++l) {
                double lv = L_raw[m + l];
                sum_L += lv;
                sum_L2 += lv * lv;
                if (lv > hdr.is_threshold) { n_x++; sum_Lx += lv; }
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

        /* Pass 2: replay only tiles with at least one tail scenario */
        uint64_t n99 = 0, n999 = 0;
        double sum_es99 = 0.0, sum_es999 = 0.0;
        for (size_t m = 0; m < M; m += 2) {
            double l0 = L_raw[m], l1 = L_raw[m + 1];
            int h0_99 = (l0 >= mc_var_99), h1_99 = (l1 >= mc_var_99);
            if (!h0_99 && !h1_99) continue;
            int h0_999 = (l0 >= mc_var_999), h1_999 = (l1 >= mc_var_999);
            if (h0_99) { n99++; sum_es99 += l0; }
            if (h1_99) { n99++; sum_es99 += l1; }
            if (h0_999) { n999++; sum_es999 += l0; }
            if (h1_999) { n999++; sum_es999 += l1; }

            uint64_t m99_arr[2] = {h0_99 ? ~0ULL : 0ULL, h1_99 ? ~0ULL : 0ULL};
            uint64_t m999_arr[2] = {h0_999 ? ~0ULL : 0ULL, h1_999 ? ~0ULL : 0ULL};
            uint64x2_t mask99 = vld1q_u64(m99_arr);
            uint64x2_t mask999 = vld1q_u64(m999_arr);

            Xoshiro2d st;
            xoshiro2d_seed(&st, hdr.seed, STAGE_TAG_MC, (uint64_t)m);
            float64x2_t Z[8];
            for (size_t k = 0; k < K; k += 2) {
                float64x2_t z0, z1;
                neon_box_muller_pair(&st, &z0, &z1);
                Z[k] = z0;
                if (k + 1 < K) Z[k + 1] = z1;
            }
            for (size_t i = 0; i < N; i += 2) {
                float64x2_t e0, e1;
                neon_box_muller_pair(&st, &e0, &e1);
                float64x2_t th0 = vdupq_n_f64(d_over_b[i]);
                const double *at0 = a_tilde + i * K;
                for (size_t k = 0; k < K; ++k) th0 = vfmsq_f64(th0, vdupq_n_f64(at0[k]), Z[k]);
                uint64x2_t hit0 = vcgeq_f64(th0, e0);
                uint64x2_t h99_0 = vandq_u64(hit0, mask99);
                uint64x2_t h999_0 = vandq_u64(hit0, mask999);
                uint64_t c99 = (vgetq_lane_u64(h99_0, 0) & 1ULL) + (vgetq_lane_u64(h99_0, 1) & 1ULL);
                uint64_t c999 = (vgetq_lane_u64(h999_0, 0) & 1ULL) + (vgetq_lane_u64(h999_0, 1) & 1ULL);
                if (c99) mc_rc_es99_i[i] += c[i] * (double)c99;
                if (c999) mc_rc_es999_i[i] += c[i] * (double)c999;

                if (i + 1 < N) {
                    float64x2_t th1 = vdupq_n_f64(d_over_b[i + 1]);
                    const double *at1 = a_tilde + (i + 1) * K;
                    for (size_t k = 0; k < K; ++k) th1 = vfmsq_f64(th1, vdupq_n_f64(at1[k]), Z[k]);
                    uint64x2_t hit1 = vcgeq_f64(th1, e1);
                    uint64x2_t h99_1 = vandq_u64(hit1, mask99);
                    uint64x2_t h999_1 = vandq_u64(hit1, mask999);
                    uint64_t d99 = (vgetq_lane_u64(h99_1, 0) & 1ULL) + (vgetq_lane_u64(h99_1, 1) & 1ULL);
                    uint64_t d999 = (vgetq_lane_u64(h999_1, 0) & 1ULL) + (vgetq_lane_u64(h999_1, 1) & 1ULL);
                    if (d99) mc_rc_es99_i[i + 1] += c[i + 1] * (double)d99;
                    if (d999) mc_rc_es999_i[i + 1] += c[i + 1] * (double)d999;
                }
            }
        }
        mc_es_99 = (n99 > 0) ? (sum_es99 / (double)n99) : 0.0;
        mc_es_999 = (n999 > 0) ? (sum_es999 / (double)n999) : 0.0;
        for (size_t i = 0; i < N; ++i) {
            if (n99 > 0) mc_rc_es99_i[i] /= (double)n99;
            if (n999 > 0) mc_rc_es999_i[i] /= (double)n999;
            mc_es99_rc_sum += mc_rc_es99_i[i];
            mc_es999_rc_sum += mc_rc_es999_i[i];
        }
        free(L_raw);
        free(L_work);
    }
    uint64_t t_s2_1 = read_cntvct();

    /* --- Stage 3: Vectorized NEON Glasserman-Li (2005) Two-Step IS --- */
    uint64_t t_s3_0 = read_cntvct();
    double is_tail_prob_x = 0.0, is_tail_se_x = 0.0, is_tail_es_x = 0.0;
    double is_vrf = 0.0, is_ess = 0.0, is_mean_theta = 0.0, is_hit_rate = 0.0;
    double is_var_99 = 0.0, is_var_999 = 0.0, is_es_99 = 0.0, is_es_999 = 0.0;
    double is_tail_es_rc_sum = 0.0;

    if (hdr.flags & FLAG_IS) {
        const size_t Mis = hdr.n_is;
        double *p_cond = (double *)calloc(N_pad, sizeof(double));
        double *q_cond = (double *)calloc(N_pad, sizeof(double));
        uint8_t *defs  = (uint8_t *)malloc(N_pad);
        LWPair *pairs  = (LWPair *)malloc(Mis * sizeof(LWPair));
        if (!p_cond || !q_cond || !defs || !pairs) {
            free(p_cond); free(q_cond); free(defs); free(pairs); free(out_buf);
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
            munmap(in_buf, in_size); (void)close(in_fd); return 7;
        }
        double half_mu2 = 0.0;
        for (size_t k = 0; k < K; ++k) half_mu2 += 0.5 * hdr.is_mu[k] * hdr.is_mu[k];
        double theta_max = 50.0 / (c_max > 1e-12 ? c_max : 1e-12);
        double sum_w_hit = 0.0, sum_w2_hit = 0.0, sum_wl_hit = 0.0, sum_theta = 0.0;
        uint64_t n_hits = 0;

        for (size_t m = 0; m < Mis; m += 2) {
            Xoshiro2d st2;
            xoshiro2d_seed(&st2, hdr.seed, STAGE_TAG_IS, (uint64_t)m);
            double Z_pair[2][8];
            for (size_t k = 0; k < K; k += 2) {
                float64x2_t z0, z1;
                neon_box_muller_pair(&st2, &z0, &z1);
                Z_pair[0][k] = vgetq_lane_f64(z0, 0) + hdr.is_mu[k];
                Z_pair[1][k] = vgetq_lane_f64(z0, 1) + hdr.is_mu[k];
                if (k + 1 < K) {
                    Z_pair[0][k + 1] = vgetq_lane_f64(z1, 0) + hdr.is_mu[k + 1];
                    Z_pair[1][k + 1] = vgetq_lane_f64(z1, 1) + hdr.is_mu[k + 1];
                }
            }
            uint64_t sc_st[2][4];
            sc_st[0][0] = vgetq_lane_u64(st2.s0, 0); sc_st[1][0] = vgetq_lane_u64(st2.s0, 1);
            sc_st[0][1] = vgetq_lane_u64(st2.s1, 0); sc_st[1][1] = vgetq_lane_u64(st2.s1, 1);
            sc_st[0][2] = vgetq_lane_u64(st2.s2, 0); sc_st[1][2] = vgetq_lane_u64(st2.s2, 1);
            sc_st[0][3] = vgetq_lane_u64(st2.s3, 0); sc_st[1][3] = vgetq_lane_u64(st2.s3, 1);

            for (int lane = 0; lane < 2; ++lane) {
                size_t midx = m + (size_t)lane;
                const double *Z = Z_pair[lane];
                double log_wz = half_mu2;
                for (size_t k = 0; k < K; ++k) log_wz -= hdr.is_mu[k] * Z[k];

                float64x2_t vmu = vdupq_n_f64(0.0);
                for (size_t i = 0; i < N; i += 2) {
                    double dot0 = 0.0, dot1 = 0.0;
                    const double *at0 = a_tilde + i * K;
                    const double *at1 = a_tilde + (i + 1) * K;
                    for (size_t k = 0; k < K; ++k) {
                        dot0 += at0[k] * Z[k];
                        dot1 += at1[k] * Z[k];
                    }
                    double dots[2] = {dot0, dot1};
                    float64x2_t varg = vsubq_f64(vld1q_f64(d_over_b + i), vld1q_f64(dots));
                    float64x2_t vp = neon_phi_2d(varg);
                    vst1q_f64(p_cond + i, vp);
                    vmu = vfmaq_f64(vmu, vld1q_f64(c + i), vp);
                }
                double mu_l = vgetq_lane_f64(vmu, 0) + vgetq_lane_f64(vmu, 1);

                double theta = 0.0, psi = 0.0;
                if (mu_l < hdr.is_threshold) {
                    float64x2_t vone = vdupq_n_f64(1.0);
                    for (int it = 0; it < 12; ++it) {
                        float64x2_t vth = vdupq_n_f64(theta);
                        float64x2_t vd1 = vdupq_n_f64(0.0), vd2 = vdupq_n_f64(0.0);
                        for (size_t i = 0; i < N; i += 2) {
                            float64x2_t vc = vld1q_f64(c + i);
                            float64x2_t vp = vld1q_f64(p_cond + i);
                            float64x2_t vec = neon_exp_2d(vmulq_f64(vth, vc));
                            float64x2_t vden = vfmaq_f64(vone, vp, vsubq_f64(vec, vone));
                            float64x2_t vq = vdivq_f64(vmulq_f64(vp, vec), vden);
                            float64x2_t vcq = vmulq_f64(vc, vq);
                            vd1 = vaddq_f64(vd1, vcq);
                            vd2 = vfmaq_f64(vd2, vmulq_f64(vcq, vc), vsubq_f64(vone, vq));
                        }
                        double d1 = vgetq_lane_f64(vd1, 0) + vgetq_lane_f64(vd1, 1);
                        double err = d1 - hdr.is_threshold;
                        if (fabs(err) <= 1e-10 * hdr.is_threshold) break;
                        double d2 = vgetq_lane_f64(vd2, 0) + vgetq_lane_f64(vd2, 1);
                        if (d2 <= 1e-30) break;
                        double tnew = theta - err / d2;
                        if (tnew < 0.0) tnew = 0.5 * theta;
                        else if (tnew > theta_max) tnew = theta_max;
                        theta = tnew;
                    }
                    float64x2_t vth = vdupq_n_f64(theta);
                    float64x2_t vpsi = vdupq_n_f64(0.0);
                    for (size_t i = 0; i < N; i += 2) {
                        float64x2_t vc = vld1q_f64(c + i);
                        float64x2_t vp = vld1q_f64(p_cond + i);
                        float64x2_t vec = neon_exp_2d(vmulq_f64(vth, vc));
                        float64x2_t vden = vfmaq_f64(vone, vp, vsubq_f64(vec, vone));
                        float64x2_t vq = vdivq_f64(vmulq_f64(vp, vec), vden);
                        vst1q_f64(q_cond + i, vq);
                        vpsi = vaddq_f64(vpsi, neon_log_2d(vden));
                    }
                    psi = vgetq_lane_f64(vpsi, 0) + vgetq_lane_f64(vpsi, 1);
                } else {
                    memcpy(q_cond, p_cond, N * sizeof(double));
                }
                sum_theta += theta;

                double loss = 0.0;
                for (size_t i = 0; i < N; ++i) {
                    uint64_t r = xoshiro_scalar_next(sc_st[lane]);
                    double u = bits_to_f64(0x3FF0000000000000ULL | (r >> 12)) - 1.0;
                    if (u < q_cond[i]) { defs[i] = 1; loss += c[i]; }
                    else { defs[i] = 0; }
                }
                double w_m = exp(log_wz - theta * loss + psi);
                pairs[midx].L = loss;
                pairs[midx].W = w_m;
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

        qsort(pairs, Mis, sizeof(LWPair), cmp_lw_desc);
        double target99 = 1.0 - hdr.alpha_99;
        double target999 = 1.0 - hdr.alpha_999;
        double cum_w = 0.0, cum_wl = 0.0;
        int got99 = 0, got999 = 0;
        for (size_t j = 0; j < Mis; ++j) {
            cum_w += pairs[j].W;
            cum_wl += pairs[j].W * pairs[j].L;
            double cp = cum_w / (double)Mis;
            if (!got999 && (cp >= target999 || j + 1 == Mis)) {
                is_var_999 = pairs[j].L;
                is_es_999 = (cum_w > 0.0) ? (cum_wl / cum_w) : pairs[j].L;
                got999 = 1;
            }
            if (!got99 && (cp >= target99 || j + 1 == Mis)) {
                is_var_99 = pairs[j].L;
                is_es_99 = (cum_w > 0.0) ? (cum_wl / cum_w) : pairs[j].L;
                got99 = 1;
            }
        }
        free(p_cond); free(q_cond); free(defs); free(pairs);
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

    for (int i = 0; i < 32; ++i) {
        if (!is_finite_f64(oh->f[i])) {
            free(out_buf);
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
            munmap(in_buf, in_size); (void)close(in_fd); return 6;
        }
    }
    const double *out_arr = (const double *)(out_buf + sizeof(OutHeader));
    for (size_t i = 0; i < 6u * N; ++i) {
        if (!is_finite_f64(out_arr[i])) {
            free(out_buf);
            free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
            munmap(in_buf, in_size); (void)close(in_fd); return 6;
        }
    }

    int rc = write_checked_output(in_fd, &st_in, argv[2], out_buf, out_size);
    free(out_buf);
    free(c); free(sqrt_rho); free(b_vec); free(d_over_b); free(sr_over_b); free(a_tilde);
    munmap(in_buf, in_size);
    (void)close(in_fd);
    return rc;
}
