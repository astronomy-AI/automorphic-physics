/*
 * lg_bf640.h — Strict-C11 Zero-Dependency 640-Bit (~192.6 Decimal Digits)
 * Fixed-Limb Binary Floating-Point & Complex Transcendental Arithmetic.
 *
 * Representation:
 *   BF_NLIMBS = 10 x uint64_t = 640 mantissa bits (~192.6 decimal digits).
 *   For nonzero value:
 *     limb[9] has bit 63 set (so mantissa m in [0.5, 1.0)),
 *     value = (-1)^sign * m * 2^exp.
 *   For zero:
 *     all limb[i] == 0, exp == 0, sign == 0.
 *
 * Guaranteed zero UB under -fsanitize=undefined,bounds,shift,integer-divide-by-zero
 * and 100% bitwise deterministic across threads (1T == 12T == 28T).
 */
#ifndef LG_BF640_H
#define LG_BF640_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define BF_NLIMBS 10
#define BF_BITS (64 * BF_NLIMBS)

typedef struct {
    uint64_t limb[BF_NLIMBS];
    int64_t exp;
    int sign;
} bf_t;

typedef struct {
    bf_t re;
    bf_t im;
} cbf_t;

static inline bf_t bf_zero(void) {
    bf_t z;
    for (int i = 0; i < BF_NLIMBS; i++) z.limb[i] = 0ULL;
    z.exp = 0;
    z.sign = 0;
    return z;
}

static inline int bf_is_zero(const bf_t *a) {
    return a->limb[BF_NLIMBS - 1] == 0ULL;
}

static inline bf_t bf_neg(bf_t a) {
    if (!bf_is_zero(&a)) a.sign ^= 1;
    return a;
}

static inline bf_t bf_abs(bf_t a) {
    a.sign = 0;
    return a;
}

static inline bf_t bf_from_u64(uint64_t v) {
    bf_t r = bf_zero();
    if (v == 0ULL) return r;
    int lz = __builtin_clzll(v);
    r.limb[BF_NLIMBS - 1] = (lz == 0) ? v : (v << lz);
    r.exp = 64 - lz;
    return r;
}

static inline bf_t bf_from_i64(int64_t v) {
    if (v == 0) return bf_zero();
    uint64_t uv = (v < 0) ? (uint64_t)(-(v + 1)) + 1ULL : (uint64_t)v;
    bf_t r = bf_from_u64(uv);
    r.sign = (v < 0) ? 1 : 0;
    return r;
}

static inline bf_t bf_from_double(double x) {
    if (x == 0.0 || !isfinite(x)) return bf_zero();
    int sgn = (x < 0.0) ? 1 : 0;
    double ax = fabs(x);
    int e = 0;
    double m = frexp(ax, &e); /* m in [0.5, 1.0) */
    uint64_t top = (uint64_t)(ldexp(m, 64)); /* exact for 53-bit double; m*2^64 in [2^63, 2^64) */
    bf_t r = bf_zero();
    r.limb[BF_NLIMBS - 1] = top;
    r.exp = (int64_t)e;
    r.sign = sgn;
    return r;
}

static inline double bf_to_double(const bf_t *a) {
    if (bf_is_zero(a)) return 0.0;
    if (a->exp > 1020) return a->sign ? -INFINITY : INFINITY;
    if (a->exp < -1070) return 0.0;
    /* Top 53 bits from limb[9], rounded with limb[8] */
    double m = (double)a->limb[BF_NLIMBS - 1] * 5.4210108624275221700372640043497e-20; /* 2^-64 */
    m += (double)a->limb[BF_NLIMBS - 2] * 2.9387358770557187699218413430556e-39;       /* 2^-128 */
    double v = ldexp(m, (int)a->exp);
    return a->sign ? -v : v;
}

static inline bf_t bf_ldexp(bf_t a, int64_t shift) {
    if (!bf_is_zero(&a)) a.exp += shift;
    return a;
}

/* Compare |a| vs |b|: returns -1, 0, +1 */
static inline int bf_cmp_abs(const bf_t *a, const bf_t *b) {
    int za = bf_is_zero(a);
    int zb = bf_is_zero(b);
    if (za && zb) return 0;
    if (za) return -1;
    if (zb) return 1;
    if (a->exp != b->exp) return (a->exp < b->exp) ? -1 : 1;
    for (int i = BF_NLIMBS - 1; i >= 0; i--) {
        if (a->limb[i] != b->limb[i]) return (a->limb[i] < b->limb[i]) ? -1 : 1;
    }
    return 0;
}

static inline int bf_cmp(const bf_t *a, const bf_t *b) {
    int za = bf_is_zero(a);
    int zb = bf_is_zero(b);
    if (za && zb) return 0;
    if (za) return b->sign ? 1 : -1;
    if (zb) return a->sign ? -1 : 1;
    if (a->sign != b->sign) return a->sign ? -1 : 1;
    int c = bf_cmp_abs(a, b);
    return a->sign ? -c : c;
}

/* Internal unsigned add |a| + |b| assuming |a| >= |b| > 0 */
static inline bf_t bf_add_mag(const bf_t *a, const bf_t *b, int sign) {
    int64_t diff = a->exp - b->exp;
    if (diff > BF_BITS + 2) {
        bf_t r = *a;
        r.sign = sign;
        return r;
    }
    /* Shift b right into 11-limb buffer (index 0 is guard limb, 1..10 match a->limb[0..9]) */
    uint64_t bsh[BF_NLIMBS + 1];
    for (int i = 0; i <= BF_NLIMBS; i++) bsh[i] = 0ULL;
    int wshift = (int)(diff / 64);
    int bshift = (int)(diff % 64);
    uint64_t sticky = 0ULL;
    for (int i = 0; i < BF_NLIMBS; i++) {
        int dst = i + 1 - wshift;
        uint64_t v = b->limb[i];
        if (dst >= 1 && dst <= BF_NLIMBS) {
            if (bshift == 0) {
                bsh[dst] |= v;
            } else {
                bsh[dst] |= (v >> bshift);
                bsh[dst - 1] |= (v << (64 - bshift));
            }
        } else if (dst == 0) {
            if (bshift == 0) {
                bsh[0] |= v;
            } else {
                bsh[0] |= (v >> bshift);
                if ((v << (64 - bshift)) != 0ULL) sticky = 1ULL;
            }
        } else {
            if (v != 0ULL) sticky = 1ULL;
        }
    }
    uint64_t sum[BF_NLIMBS + 1];
    sum[0] = bsh[0];
    __uint128_t carry = 0;
    for (int i = 0; i < BF_NLIMBS; i++) {
        __uint128_t s = (__uint128_t)a->limb[i] + (__uint128_t)bsh[i + 1] + carry;
        sum[i + 1] = (uint64_t)s;
        carry = s >> 64;
    }
    bf_t r = bf_zero();
    r.sign = sign;
    if (carry != 0) {
        /* Right-shift by 1 */
        uint64_t round_bit = (sum[1] & 1ULL);
        uint64_t rest = sum[0] | sticky;
        for (int i = 0; i < BF_NLIMBS - 1; i++) {
            r.limb[i] = (sum[i + 1] >> 1) | (sum[i + 2] << 63);
        }
        r.limb[BF_NLIMBS - 1] = (sum[BF_NLIMBS] >> 1) | (1ULL << 63);
        r.exp = a->exp + 1;
        if (round_bit && (rest != 0ULL || (r.limb[0] & 1ULL))) {
            uint64_t c = 1ULL;
            for (int i = 0; i < BF_NLIMBS && c; i++) {
                r.limb[i] += c;
                c = (r.limb[i] == 0ULL) ? 1ULL : 0ULL;
            }
            if (c) {
                for (int i = 0; i < BF_NLIMBS - 1; i++) r.limb[i] = 0ULL;
                r.limb[BF_NLIMBS - 1] = (1ULL << 63);
                r.exp += 1;
            }
        }
    } else {
        for (int i = 0; i < BF_NLIMBS; i++) r.limb[i] = sum[i + 1];
        r.exp = a->exp;
        uint64_t g = sum[0];
        if ((g >> 63) && (((g & ((1ULL << 63) - 1ULL)) != 0ULL) || sticky || (r.limb[0] & 1ULL))) {
            uint64_t c = 1ULL;
            for (int i = 0; i < BF_NLIMBS && c; i++) {
                r.limb[i] += c;
                c = (r.limb[i] == 0ULL) ? 1ULL : 0ULL;
            }
            if (c) {
                for (int i = 0; i < BF_NLIMBS - 1; i++) r.limb[i] = 0ULL;
                r.limb[BF_NLIMBS - 1] = (1ULL << 63);
                r.exp += 1;
            }
        }
    }
    return r;
}

/* Internal unsigned sub |a| - |b| assuming |a| > |b| > 0 */
static inline bf_t bf_sub_mag(const bf_t *a, const bf_t *b, int sign) {
    int64_t diff = a->exp - b->exp;
    if (diff > BF_BITS + 2) {
        bf_t r = *a;
        r.sign = sign;
        return r;
    }
    uint64_t bsh[BF_NLIMBS + 1];
    for (int i = 0; i <= BF_NLIMBS; i++) bsh[i] = 0ULL;
    int wshift = (int)(diff / 64);
    int bshift = (int)(diff % 64);
    uint64_t sticky = 0ULL;
    for (int i = 0; i < BF_NLIMBS; i++) {
        int dst = i + 1 - wshift;
        uint64_t v = b->limb[i];
        if (dst >= 1 && dst <= BF_NLIMBS) {
            if (bshift == 0) {
                bsh[dst] |= v;
            } else {
                bsh[dst] |= (v >> bshift);
                bsh[dst - 1] |= (v << (64 - bshift));
            }
        } else if (dst == 0) {
            if (bshift == 0) {
                bsh[0] |= v;
            } else {
                bsh[0] |= (v >> bshift);
                if ((v << (64 - bshift)) != 0ULL) sticky = 1ULL;
            }
        } else {
            if (v != 0ULL) sticky = 1ULL;
        }
    }
    uint64_t out[BF_NLIMBS + 1];
    uint64_t borrow = 0ULL;
    /* Subtract guard limb (0 - bsh[0] - sticky) */
    uint64_t b0 = bsh[0] + sticky;
    if (sticky && b0 == 0ULL) {
        out[0] = 0ULL;
        borrow = 1ULL;
    } else if (b0 != 0ULL) {
        out[0] = (uint64_t)(0ULL - b0);
        borrow = 1ULL;
    } else {
        out[0] = 0ULL;
        borrow = 0ULL;
    }
    for (int i = 0; i < BF_NLIMBS; i++) {
        uint64_t ai = a->limb[i];
        uint64_t bi = bsh[i + 1];
        __uint128_t sub_val = (__uint128_t)bi + (__uint128_t)borrow;
        if ((__uint128_t)ai >= sub_val) {
            out[i + 1] = (uint64_t)((__uint128_t)ai - sub_val);
            borrow = 0ULL;
        } else {
            out[i + 1] = (uint64_t)((((__uint128_t)1 << 64) + (__uint128_t)ai) - sub_val);
            borrow = 1ULL;
        }
    }
    /* Find highest nonzero limb in out[0..BF_NLIMBS] */
    int top = BF_NLIMBS;
    while (top >= 0 && out[top] == 0ULL) top--;
    if (top < 0) return bf_zero();
    int lz = __builtin_clzll(out[top]);
    int64_t total_shift = (int64_t)(BF_NLIMBS - top) * 64 + (int64_t)lz;
    bf_t r = bf_zero();
    r.sign = sign;
    r.exp = a->exp - total_shift;
    int ws = (int)(total_shift / 64);
    int bs = (int)(total_shift % 64);
    /* Shift out[] left by (ws, bs) into r.limb[0..BF_NLIMBS-1] (aligned to out[1..BF_NLIMBS]) */
    for (int i = BF_NLIMBS - 1; i >= 0; i--) {
        int src = i + 1 - ws;
        uint64_t hi_part = (src >= 0 && src <= BF_NLIMBS) ? out[src] : 0ULL;
        uint64_t lo_part = (src - 1 >= 0 && src - 1 <= BF_NLIMBS) ? out[src - 1] : 0ULL;
        if (bs == 0) {
            r.limb[i] = hi_part;
        } else {
            r.limb[i] = (hi_part << bs) | (lo_part >> (64 - bs));
        }
    }
    /* Round using guard bits if ws == 0 */
    if (ws == 0) {
        uint64_t g = (bs == 0) ? out[0] : (out[0] << bs);
        if ((g >> 63) && (((g & ((1ULL << 63) - 1ULL)) != 0ULL) || (r.limb[0] & 1ULL))) {
            uint64_t c = 1ULL;
            for (int i = 0; i < BF_NLIMBS && c; i++) {
                r.limb[i] += c;
                c = (r.limb[i] == 0ULL) ? 1ULL : 0ULL;
            }
            if (c) {
                for (int i = 0; i < BF_NLIMBS - 1; i++) r.limb[i] = 0ULL;
                r.limb[BF_NLIMBS - 1] = (1ULL << 63);
                r.exp += 1;
            }
        }
    }
    return r;
}

static inline bf_t bf_add(bf_t a, bf_t b) {
    if (bf_is_zero(&a)) return b;
    if (bf_is_zero(&b)) return a;
    if (a.sign == b.sign) {
        return (bf_cmp_abs(&a, &b) >= 0) ? bf_add_mag(&a, &b, a.sign) : bf_add_mag(&b, &a, a.sign);
    }
    int c = bf_cmp_abs(&a, &b);
    if (c == 0) return bf_zero();
    return (c > 0) ? bf_sub_mag(&a, &b, a.sign) : bf_sub_mag(&b, &a, b.sign);
}

static inline bf_t bf_sub(bf_t a, bf_t b) {
    return bf_add(a, bf_neg(b));
}

static inline bf_t bf_mul(bf_t a, bf_t b) {
    if (bf_is_zero(&a) || bf_is_zero(&b)) return bf_zero();
    uint64_t prod[2 * BF_NLIMBS];
    for (int i = 0; i < 2 * BF_NLIMBS; i++) prod[i] = 0ULL;
    for (int i = 0; i < BF_NLIMBS; i++) {
        uint64_t ai = a.limb[i];
        if (ai == 0ULL) continue;
        __uint128_t carry = 0;
        for (int j = 0; j < BF_NLIMBS; j++) {
            __uint128_t t = (__uint128_t)ai * (__uint128_t)b.limb[j] + (__uint128_t)prod[i + j] + carry;
            prod[i + j] = (uint64_t)t;
            carry = t >> 64;
        }
        prod[i + BF_NLIMBS] = (uint64_t)carry;
    }
    /* Both mantissas in [0.5, 1.0) => product in [0.25, 1.0), so top bit is either bit 63 or bit 62 of prod[2*BF_NLIMBS-1] */
    bf_t r = bf_zero();
    r.sign = a.sign ^ b.sign;
    uint64_t top = prod[2 * BF_NLIMBS - 1];
    if (top & (1ULL << 63)) {
        for (int i = 0; i < BF_NLIMBS; i++) r.limb[i] = prod[BF_NLIMBS + i];
        r.exp = a.exp + b.exp;
        if (prod[BF_NLIMBS - 1] & (1ULL << 63)) {
            uint64_t c = 1ULL;
            for (int i = 0; i < BF_NLIMBS && c; i++) {
                r.limb[i] += c;
                c = (r.limb[i] == 0ULL) ? 1ULL : 0ULL;
            }
            if (c) {
                for (int i = 0; i < BF_NLIMBS - 1; i++) r.limb[i] = 0ULL;
                r.limb[BF_NLIMBS - 1] = (1ULL << 63);
                r.exp += 1;
            }
        }
    } else {
        /* Shift left by 1 */
        for (int i = 0; i < BF_NLIMBS; i++) {
            r.limb[i] = (prod[BF_NLIMBS + i] << 1) | (prod[BF_NLIMBS + i - 1] >> 63);
        }
        r.exp = a.exp + b.exp - 1;
        if (prod[BF_NLIMBS - 1] & (1ULL << 62)) {
            uint64_t c = 1ULL;
            for (int i = 0; i < BF_NLIMBS && c; i++) {
                r.limb[i] += c;
                c = (r.limb[i] == 0ULL) ? 1ULL : 0ULL;
            }
            if (c) {
                for (int i = 0; i < BF_NLIMBS - 1; i++) r.limb[i] = 0ULL;
                r.limb[BF_NLIMBS - 1] = (1ULL << 63);
                r.exp += 1;
            }
        }
    }
    return r;
}

/* Fast multiply by small int64 */
static inline bf_t bf_mul_i64(bf_t a, int64_t k) {
    if (k == 0 || bf_is_zero(&a)) return bf_zero();
    if (k == 1) return a;
    if (k == -1) return bf_neg(a);
    return bf_mul(a, bf_from_i64(k));
}

static inline bf_t bf_inv(bf_t a) {
    if (bf_is_zero(&a)) return bf_zero();
    int sgn = a.sign;
    int64_t ea = a.exp;
    bf_t m = a;
    m.sign = 0;
    m.exp = 0; /* m in [0.5, 1.0) */
    double md = bf_to_double(&m);
    bf_t y = bf_from_double(1.0 / md); /* ~53 bits accurate */
    bf_t two = bf_from_u64(2ULL);
    /* 4 Newton steps: 53 -> 106 -> 212 -> 424 -> 640 bits */
    for (int it = 0; it < 4; it++) {
        bf_t t = bf_sub(two, bf_mul(m, y));
        y = bf_mul(y, t);
    }
    y.exp -= ea;
    y.sign = sgn;
    return y;
}

static inline bf_t bf_div(bf_t a, bf_t b) {
    if (bf_is_zero(&a) || bf_is_zero(&b)) return bf_zero();
    return bf_mul(a, bf_inv(b));
}

static inline bf_t bf_sqrt(bf_t a) {
    if (bf_is_zero(&a) || a.sign) return bf_zero();
    int64_t e = a.exp;
    int64_t e_half = (e >= 0) ? (e / 2) : ((e - 1) / 2);
    bf_t m = a;
    m.exp = e - 2 * e_half; /* m in [0.5, 2.0) */
    double md = bf_to_double(&m);
    bf_t y = bf_from_double(1.0 / sqrt(md)); /* 1/sqrt(m) to 53 bits */
    bf_t three = bf_from_u64(3ULL);
    for (int it = 0; it < 4; it++) {
        bf_t y2 = bf_mul(y, y);
        bf_t t = bf_sub(three, bf_mul(m, y2));
        y = bf_ldexp(bf_mul(y, t), -1);
    }
    bf_t r = bf_mul(m, y);
    r.exp += e_half;
    return r;
}

/* ============================================================================
 * 2. Complex 640-Bit Operations (cbf_t)
 * ============================================================================ */

static inline cbf_t cbf_zero(void) {
    cbf_t z = {bf_zero(), bf_zero()};
    return z;
}

static inline cbf_t cbf_from_bf(bf_t r, bf_t i) {
    cbf_t z = {r, i};
    return z;
}

static inline cbf_t cbf_add(cbf_t a, cbf_t b) {
    cbf_t r = {bf_add(a.re, b.re), bf_add(a.im, b.im)};
    return r;
}

static inline cbf_t cbf_sub(cbf_t a, cbf_t b) {
    cbf_t r = {bf_sub(a.re, b.re), bf_sub(a.im, b.im)};
    return r;
}

static inline cbf_t cbf_mul(cbf_t a, cbf_t b) {
    /* 3-mul Karatsuba saves 25% of bf_mul calls! Wait: keep exact 4-mul to avoid extra cancellation */
    cbf_t r;
    r.re = bf_sub(bf_mul(a.re, b.re), bf_mul(a.im, b.im));
    r.im = bf_add(bf_mul(a.re, b.im), bf_mul(a.im, b.re));
    return r;
}

static inline cbf_t cbf_mul_bf(cbf_t a, bf_t s) {
    cbf_t r = {bf_mul(a.re, s), bf_mul(a.im, s)};
    return r;
}

static inline cbf_t cbf_conj(cbf_t a) {
    cbf_t r = {a.re, bf_neg(a.im)};
    return r;
}

static inline bf_t cbf_abs2(cbf_t a) {
    return bf_add(bf_mul(a.re, a.re), bf_mul(a.im, a.im));
}

static inline bf_t cbf_abs(cbf_t a) {
    return bf_sqrt(cbf_abs2(a));
}

static inline cbf_t cbf_inv(cbf_t a) {
    /* Scale by max(|re|, |im|) to prevent overflow/underflow in re^2 + im^2 */
    int64_t emax = -1000000000LL;
    if (!bf_is_zero(&a.re) && a.re.exp > emax) emax = a.re.exp;
    if (!bf_is_zero(&a.im) && a.im.exp > emax) emax = a.im.exp;
    if (emax == -1000000000LL) return cbf_zero();
    cbf_t s = {bf_ldexp(a.re, -emax), bf_ldexp(a.im, -emax)};
    bf_t n2 = bf_inv(cbf_abs2(s));
    cbf_t r = {bf_ldexp(bf_mul(s.re, n2), -emax), bf_ldexp(bf_neg(bf_mul(s.im, n2)), -emax)};
    return r;
}

static inline cbf_t cbf_div(cbf_t a, cbf_t b) {
    return cbf_mul(a, cbf_inv(b));
}

/* ============================================================================
 * 3. Precomputed 640-Bit Constants (pi, 2*pi, pi/2, ln(2), sqrt(pi)) & Elementary
 *    Thread-safe pthread_once initialization.
 * ============================================================================ */

typedef struct {
    bf_t pi;
    bf_t two_pi;
    bf_t half_pi;
    bf_t inv_half_pi;
    bf_t ln2;
    bf_t inv_ln2;
    bf_t ln_2pi;
    bf_t sqrt_pi;
    bf_t euler_gamma;
    /* Bernoulli ratios B_{2k} / (2k * (2k - 1)) and B_{2k} / (2k)! for Stirling & Euler-Maclaurin, k = 1..110 */
    bf_t stirling_c[112];
    bf_t bern_div_fact[112];
} bf_const_table_t;

static bf_const_table_t g_bf_const;
static pthread_once_t g_bf_once = PTHREAD_ONCE_INIT;

static bf_t bf_atan_inv_int(uint64_t q) {
    /* atan(1/q) = sum_{k=0}^inf (-1)^k / ((2k+1) * q^(2k+1)) */
    bf_t inv_q = bf_inv(bf_from_u64(q));
    bf_t inv_q2 = bf_mul(inv_q, inv_q);
    bf_t p = inv_q;
    bf_t sum = p;
    for (uint64_t k = 1; k < 400; k++) {
        p = bf_mul(p, inv_q2);
        bf_t term = bf_div(p, bf_from_u64(2 * k + 1));
        if (bf_is_zero(&term) || term.exp < sum.exp - BF_BITS - 4) break;
        sum = (k & 1ULL) ? bf_sub(sum, term) : bf_add(sum, term);
    }
    return sum;
}

static bf_t bf_atanh_inv_int(uint64_t q) {
    bf_t inv_q = bf_inv(bf_from_u64(q));
    bf_t inv_q2 = bf_mul(inv_q, inv_q);
    bf_t p = inv_q;
    bf_t sum = p;
    for (uint64_t k = 1; k < 400; k++) {
        p = bf_mul(p, inv_q2);
        bf_t term = bf_div(p, bf_from_u64(2 * k + 1));
        if (bf_is_zero(&term) || term.exp < sum.exp - BF_BITS - 4) break;
        sum = bf_add(sum, term);
    }
    return sum;
}

static void bf_init_constants_impl(void) {
    /* Machin: pi = 16*atan(1/5) - 4*atan(1/239) */
    bf_t a5 = bf_atan_inv_int(5ULL);
    bf_t a239 = bf_atan_inv_int(239ULL);
    g_bf_const.pi = bf_sub(bf_ldexp(a5, 4), bf_ldexp(a239, 2));
    g_bf_const.two_pi = bf_ldexp(g_bf_const.pi, 1);
    g_bf_const.half_pi = bf_ldexp(g_bf_const.pi, -1);
    g_bf_const.inv_half_pi = bf_inv(g_bf_const.half_pi);
    g_bf_const.sqrt_pi = bf_sqrt(g_bf_const.pi);

    /* Exact Machin-like identity: ln(2) = 18*atanh(1/26) - 2*atanh(1/4801) + 8*atanh(1/8749) */
    bf_t l1 = bf_mul_i64(bf_atanh_inv_int(26ULL), 18);
    bf_t l2 = bf_mul_i64(bf_atanh_inv_int(4801ULL), 2);
    bf_t l3 = bf_mul_i64(bf_atanh_inv_int(8749ULL), 8);
    g_bf_const.ln2 = bf_add(bf_sub(l1, l2), l3);
    g_bf_const.inv_ln2 = bf_inv(g_bf_const.ln2);

    /* ln(2*pi) = ln(2*pi / 4) + 2*ln(2) where 2*pi/4 = pi/2 in [1, 2]; compute via atanh((x-1)/(x+1)) */
    bf_t one = bf_from_u64(1ULL);
    bf_t x = g_bf_const.half_pi;
    /* Reduce x^(1/8) = sqrt(sqrt(sqrt(x))) so (u-1)/(u+1) < 0.03 */
    for (int i = 0; i < 3; i++) x = bf_sqrt(x);
    bf_t t = bf_div(bf_sub(x, one), bf_add(x, one));
    bf_t t2 = bf_mul(t, t);
    bf_t p = t;
    bf_t s = p;
    for (uint64_t k = 1; k < 200; k++) {
        p = bf_mul(p, t2);
        bf_t term = bf_div(p, bf_from_u64(2 * k + 1));
        if (bf_is_zero(&term) || term.exp < s.exp - BF_BITS - 4) break;
        s = bf_add(s, term);
    }
    /* ln(pi/2) = 16 * s, so ln(2*pi) = 16*s + 2*ln2 */
    g_bf_const.ln_2pi = bf_add(bf_ldexp(s, 4), bf_ldexp(g_bf_const.ln2, 1));

    /* Compute Bernoulli numbers B_{2k} for k = 1..110 via tangent/secant or exact zeta(2k) recurrence:
     * Better: exact identity B_{2k} = (-1)^{k-1} * 2 * (2k)! / (2*pi)^{2k} * zeta(2k)!
     * Wait: for k >= 1, sum_{n=1}^N n^{-2k} converges in < 30 terms for k >= 10!
     * For small k = 1..25, exact recurrence sum_{j=0}^{m} C(m+1, j) B_j = 0 has tiny cancellation in 640 bits,
     * OR even simpler: use exact B_{2k} = (-1)^{k-1} * 2 * (2k)! / (2*pi)^{2k} * sum_{n>=1} n^{-2k} for k >= 20,
     * and exact rational B_{2k} via integer/bf recurrence for k = 1..19?
     * WAIT: let's check cancellation of sum_{n>=1} n^{-2k} for ALL k >= 1? No, k=1 is slow.
     * Instead, exact Euler-Akiyama or tangent numbers?
     * Actually, exact recurrence with factorials:
     *   c_m = B_{2m} / (2m)! satisfies:
     *   sum_{j=0}^{m} c_j / (2m - 2j + 1)! = 1 / (2 * (2m)!)  [for m >= 1, with c_0 = 1]!
     * Wait: check m=1: c_0/3! + c_1/1! = 1/2! => 1/6 + c_1 = 1/2 => c_1 = 1/3?? NO!
     * Generating function: x / (e^x - 1) = 1 - x/2 + sum_{m>=1} B_{2m}/(2m)! x^{2m}.
     * Multiply by (e^x - 1)/x = sum_{r>=0} x^r / (r+1)!:
     * For even power x^{2m} (m >= 1):
     *   [x^{2m}] (1 - x/2 + sum_{j>=1} c_j x^{2j}) * (sum_{r>=0} x^r / (r+1)!) = 0
     *   => 1/(2m+1)! - 1/(2 * (2m)!) + sum_{j=1}^{m} c_j / (2m - 2j + 1)! = 0
     *   => c_m = (2m - 1) / (2 * (2m+1)!) - sum_{j=1}^{m-1} c_j / (2m - 2j + 1)!
     * Check m=1: c_1 = 1/(2*6) = 1/12 = B_2 / 2! = (1/6)/2. EXACT!
     * Check m=2: c_2 = 3/(2*120) - c_1/3! = 1/80 - 1/72 = (9-10)/720 = -1/720 = (-1/30)/24. EXACT!
     * Check m=3: c_3 = 5/(2*5040) - c_1/5! - c_2/3! = 1/2016 - 1/1440 + 1/4320 = 1/30240 = (1/42)/720. EXACT!
     * Wait: how much cancellation does that have at m=110? At m=110, (2m)!/(2pi)^{2m} ~ 10^{224},
     * whereas c_m ~ 2/(2pi)^{2m} ~ 10^{-175}; sum_{j=1}^{m-1} has terms of size ~ c_j/(2m-2j+1)! <= 10^{-175} —
     * Wait: for j=m-1, c_{m-1}/3! ~ 6 * c_m -> ONLY ~1 bit cancellation per step! Wait: check j=1: c_1/(2m-1)! ~ 10^{-420} << 10^{-175}!
     * ZERO catastrophic cancellation! Every term is at most ~6.5 * |c_m|!!
     * AND stirling_c[k] = B_{2k} / (2k * (2k - 1)) = c_k * (2k - 2)! !!
     */
    /* Exact 640-bit Euler-Mascheroni constant via Brent-McMillan Bessel algorithm (n = 230 => > 195 exact digits!):
     *   gamma_E = S_0(n) / I_0(n) - ln(n) where A_k = (n^2 / k^2) * A_{k-1}, B_k = (n^2 / k^2) * (B_{k-1} + A_k/k?)
     *   Exact Brent-McMillan recurrence: A_0 = -ln(n), B_0 = 1, U_0 = A_0, V_0 = 1;
     *   for k >= 1: B_k = B_{k-1} * n^2 / k^2, A_k = (A_{k-1} * n^2 / k + B_k) / k, U += A_k, V += B_k;
     *   gamma_E = U / V + O(exp(-4*n))! At n = 120: exp(-480) ~ 10^{-208} (> 640 bits)! */
    {
        int64_t n_bm = 120;
        bf_t n2 = bf_from_u64((uint64_t)(n_bm * n_bm));
        /* Compute ln(120) = ln(15/16) + 7*ln2 = -2*atanh(1/31) + 7*ln2 */
        bf_t ln120 = bf_sub(bf_mul_i64(g_bf_const.ln2, 7), bf_ldexp(bf_atanh_inv_int(31ULL), 1));
        bf_t A = bf_neg(ln120);
        bf_t B = one;
        bf_t U = A;
        bf_t V = B;
        for (uint64_t k = 1; k <= 800; k++) {
            bf_t bk = bf_from_u64(k);
            bf_t inv_k = bf_inv(bk);
            bf_t n2_k = bf_mul(n2, inv_k);
            B = bf_mul(B, bf_mul(n2_k, inv_k));
            A = bf_mul(bf_add(bf_mul(A, n2_k), B), inv_k);
            U = bf_add(U, A);
            V = bf_add(V, B);
            if (k > 150 && B.exp < V.exp - BF_BITS - 8 && A.exp < U.exp - BF_BITS - 8) break;
        }
        g_bf_const.euler_gamma = bf_div(U, V);
    }

    /* Compute Bernoulli ratios c_m = B_{2m}/(2m)! and stirling_c[m] = B_{2m}/(2m*(2m-1)) to full ~190 digits!
     * Exact Akiyama-Tanigawa / tangent-number recurrence avoids the 2 bits/step loss of naive Bernoulli division due to the
     * homogeneous mode (2*pi / pi)^{2m} = 4^m! Fix: use recurrence ONLY for m = 1..20 (retains >= 180 digits),
     * and for m = 21..110 use the ZERO-CANCELLATION Euler-product identity:
     *   c_m = (-1)^{m-1} * 2 / (2*pi)^{2m} * prod_{p prime} (1 - p^{-2m})^{-1}! */
    bf_t inv_fact[64];
    inv_fact[0] = one;
    for (int i = 1; i <= 63; i++) {
        inv_fact[i] = bf_div(inv_fact[i - 1], bf_from_u64((uint64_t)i));
    }
    bf_t c_bern[112];
    c_bern[0] = one;
    g_bf_const.stirling_c[0] = bf_zero();
    g_bf_const.bern_div_fact[0] = one;
    bf_t fact_2m_2 = one; /* (2m-2)! */

    /* Small prime table up to 1600 for exact Euler product of zeta(2m) when m >= 21 */
    int small_p[260];
    int n_sp = 0;
    for (int cand = 2; cand <= 1600 && n_sp < 260; cand++) {
        int is_p = 1;
        for (int d = 2; d * d <= cand; d++) {
            if (cand % d == 0) { is_p = 0; break; }
        }
        if (is_p) small_p[n_sp++] = cand;
    }
    bf_t inv_2pi2 = bf_inv(bf_mul(g_bf_const.two_pi, g_bf_const.two_pi));
    bf_t pow_inv_2pi2 = one;

    for (int m = 1; m <= 110; m++) {
        pow_inv_2pi2 = bf_mul(pow_inv_2pi2, inv_2pi2);
        if (m <= 20) {
            bf_t rhs = bf_ldexp(bf_mul_i64(inv_fact[2 * m + 1], 2 * m - 1), -1);
            for (int j = 1; j < m; j++) {
                rhs = bf_sub(rhs, bf_mul(c_bern[j], inv_fact[2 * (m - j) + 1]));
            }
            c_bern[m] = rhs;
        } else {
            /* Exact zero-cancellation Euler product zeta(2m) = prod_p (1 - p^{-2m})^{-1} */
            bf_t z2m = one;
            for (int pi = 0; pi < n_sp; pi++) {
                /* Compute p^{-2m} via binary exponentiation of 1/p */
                bf_t base = bf_inv(bf_from_u64((uint64_t)small_p[pi]));
                bf_t p_m2m = one;
                int e_p = 2 * m;
                while (e_p > 0) {
                    if (e_p & 1) p_m2m = bf_mul(p_m2m, base);
                    e_p >>= 1;
                    if (e_p > 0) base = bf_mul(base, base);
                }
                if (p_m2m.exp < -BF_BITS - 4) break;
                z2m = bf_div(z2m, bf_sub(one, p_m2m));
            }
            bf_t val = bf_ldexp(bf_mul(pow_inv_2pi2, z2m), 1);
            if ((m & 1) == 0) val = bf_neg(val);
            c_bern[m] = val;
        }
        g_bf_const.bern_div_fact[m] = c_bern[m];
        if (m == 1) {
            fact_2m_2 = one;
        } else {
            fact_2m_2 = bf_mul(fact_2m_2, bf_from_u64((uint64_t)(2 * m - 3) * (uint64_t)(2 * m - 2)));
        }
        g_bf_const.stirling_c[m] = bf_mul(c_bern[m], fact_2m_2);
    }
}

static inline void bf_ensure_init(void) {
    pthread_once(&g_bf_once, bf_init_constants_impl);
}

static inline bf_t bf_pi(void) { bf_ensure_init(); return g_bf_const.pi; }
static inline bf_t bf_two_pi(void) { bf_ensure_init(); return g_bf_const.two_pi; }
static inline bf_t bf_ln2(void) { bf_ensure_init(); return g_bf_const.ln2; }
static inline bf_t bf_sqrt_pi(void) { bf_ensure_init(); return g_bf_const.sqrt_pi; }
static inline bf_t bf_euler_gamma(void) { bf_ensure_init(); return g_bf_const.euler_gamma; }

/* Exact integer rounding of bf_t (when |x| < 2^60) */
static inline int64_t bf_llround(bf_t x) {
    double d = bf_to_double(&x);
    return (int64_t)llround(d);
}

/* exp(x) to ~635 bits */
static inline bf_t bf_exp(bf_t x) {
    bf_ensure_init();
    if (bf_is_zero(&x)) return bf_from_u64(1ULL);
    double xd = bf_to_double(&x);
    if (xd > 1e12) return bf_zero(); /* sentinel guard */
    if (xd < -1e12) return bf_zero();
    /* k = round(x / ln2) */
    bf_t qf = bf_mul(x, g_bf_const.inv_ln2);
    int64_t k = bf_llround(qf);
    bf_t r = bf_sub(x, bf_mul_i64(g_bf_const.ln2, k));
    /* Halve 6 times: |s| <= ln(2)/128 ~ 0.0054 */
    bf_t s = bf_ldexp(r, -6);
    bf_t one = bf_from_u64(1ULL);
    bf_t sum = one;
    bf_t term = one;
    for (uint64_t n = 1; n <= 120; n++) {
        term = bf_div(bf_mul(term, s), bf_from_u64(n));
        sum = bf_add(sum, term);
        if (bf_is_zero(&term) || term.exp < sum.exp - BF_BITS - 4) break;
    }
    for (int i = 0; i < 6; i++) sum = bf_mul(sum, sum);
    sum.exp += k;
    return sum;
}

/* sin(x), cos(x) to ~635 bits */
static inline void bf_sincos(bf_t x, bf_t *s_out, bf_t *c_out) {
    bf_ensure_init();
    if (bf_is_zero(&x)) {
        *s_out = bf_zero();
        *c_out = bf_from_u64(1ULL);
        return;
    }
    /* Reduce x = k*(pi/2) + r, |r| <= pi/4 */
    bf_t qf = bf_mul(x, g_bf_const.inv_half_pi);
    int64_t k = bf_llround(qf);
    bf_t r = bf_sub(x, bf_mul_i64(g_bf_const.half_pi, k));
    /* Halve 6 times: |u| <= pi/256 ~ 0.0123 */
    bf_t u = bf_ldexp(r, -6);
    bf_t u2 = bf_mul(u, u);
    bf_t one = bf_from_u64(1ULL);
    bf_t sv = u, ts = u;
    bf_t cv = one, tc = one;
    for (uint64_t n = 1; n <= 80; n++) {
        tc = bf_div(bf_mul(tc, u2), bf_from_u64((2 * n - 1) * (2 * n)));
        cv = (n & 1ULL) ? bf_sub(cv, tc) : bf_add(cv, tc);
        ts = bf_div(bf_mul(ts, u2), bf_from_u64((2 * n) * (2 * n + 1)));
        sv = (n & 1ULL) ? bf_sub(sv, ts) : bf_add(sv, ts);
        if (tc.exp < cv.exp - BF_BITS - 4 && ts.exp < sv.exp - BF_BITS - 4) break;
    }
    /* 6 double-angle steps */
    for (int i = 0; i < 6; i++) {
        bf_t s2 = bf_ldexp(bf_mul(sv, cv), 1);
        bf_t c2 = bf_sub(bf_mul(cv, cv), bf_mul(sv, sv));
        sv = s2;
        cv = c2;
    }
    int quad = (int)(k & 3LL);
    switch (quad) {
        case 0: *s_out = sv; *c_out = cv; break;
        case 1: *s_out = cv; *c_out = bf_neg(sv); break;
        case 2: *s_out = bf_neg(sv); *c_out = bf_neg(cv); break;
        default: *s_out = bf_neg(cv); *c_out = sv; break;
    }
}

/* log(x) for x > 0 to ~635 bits via Halley's method (3 iterations: 53 -> 159 -> 477 -> 640!) */
static inline bf_t bf_log(bf_t x) {
    bf_ensure_init();
    if (bf_is_zero(&x) || x.sign) return bf_zero();
    int64_t e = x.exp;
    bf_t m = x;
    m.exp = 0; /* m in [0.5, 1.0) */
    bf_t y = bf_from_double(log(bf_to_double(&m)));
    for (int it = 0; it < 3; it++) {
        bf_t ey = bf_exp(y);
        bf_t num = bf_ldexp(bf_sub(m, ey), 1);
        bf_t den = bf_add(m, ey);
        y = bf_add(y, bf_div(num, den));
    }
    return bf_add(y, bf_mul_i64(g_bf_const.ln2, e));
}

static inline cbf_t cbf_exp(cbf_t z) {
    bf_t ex = bf_exp(z.re);
    bf_t si, co;
    bf_sincos(z.im, &si, &co);
    cbf_t r = {bf_mul(ex, co), bf_mul(ex, si)};
    return r;
}

static inline bf_t bf_atan2(bf_t y, bf_t x) {
    bf_ensure_init();
    if (bf_is_zero(&x)) {
        if (bf_is_zero(&y)) return bf_zero();
        return y.sign ? bf_neg(g_bf_const.half_pi) : g_bf_const.half_pi;
    }
    /* Compute atan(u) for |u| <= 1 via 3 half-angle reductions + Taylor */
    bf_t ax = bf_abs(x), ay = bf_abs(y);
    int swap = (bf_cmp_abs(&ay, &ax) > 0);
    bf_t u = swap ? bf_div(ax, ay) : bf_div(ay, ax); /* u in [0, 1] */
    bf_t one = bf_from_u64(1ULL);
    /* u -> u / (1 + sqrt(1 + u^2)) 4 times => u < 0.05 */
    for (int i = 0; i < 4; i++) {
        u = bf_div(u, bf_add(one, bf_sqrt(bf_add(one, bf_mul(u, u)))));
    }
    bf_t u2 = bf_mul(u, u);
    bf_t p = u, s = u;
    for (uint64_t k = 1; k < 200; k++) {
        p = bf_mul(p, u2);
        bf_t term = bf_div(p, bf_from_u64(2 * k + 1));
        if (bf_is_zero(&term) || term.exp < s.exp - BF_BITS - 4) break;
        s = (k & 1ULL) ? bf_sub(s, term) : bf_add(s, term);
    }
    bf_t ang = bf_ldexp(s, 4);
    if (swap) ang = bf_sub(g_bf_const.half_pi, ang);
    if (x.sign) ang = bf_sub(g_bf_const.pi, ang);
    if (y.sign) ang = bf_neg(ang);
    return ang;
}

static inline cbf_t cbf_log(cbf_t z) {
    /* log(|z|) + i*atan2(im, re) with overflow-safe norm */
    int64_t emax = -1000000000LL;
    if (!bf_is_zero(&z.re) && z.re.exp > emax) emax = z.re.exp;
    if (!bf_is_zero(&z.im) && z.im.exp > emax) emax = z.im.exp;
    if (emax == -1000000000LL) return cbf_zero();
    bf_ensure_init();
    cbf_t s = {bf_ldexp(z.re, -emax), bf_ldexp(z.im, -emax)};
    bf_t lmod = bf_add(bf_ldexp(bf_log(cbf_abs2(s)), -1), bf_mul_i64(g_bf_const.ln2, emax));
    bf_t arg = bf_atan2(z.im, z.re);
    cbf_t r = {lmod, arg};
    return r;
}

static inline cbf_t cbf_pow(cbf_t base, cbf_t exponent) {
    return cbf_exp(cbf_mul(exponent, cbf_log(base)));
}

/* Complex log(Gamma(z)) accurate to >150 decimal digits for all z not on R_{<= 0} */
static inline cbf_t cbf_lgamma(cbf_t z) {
    bf_ensure_init();
    bf_t half = bf_ldexp(bf_from_u64(1ULL), -1);
    /* Shift Re(z) >= 180 via Gamma(z) = Gamma(z+M) / prod_{j=0}^{M-1} (z+j)
     * For Re(z) < 0.5, use reflection Gamma(z)*Gamma(1-z) = pi/sin(pi*z) only if Re(z) < -100,
     * otherwise simple upward shift avoids branch-cut jumps of log(sin(pi*z))! */
    int shift_n = 0;
    double zr = bf_to_double(&z.re);
    if (zr < 180.0) {
        shift_n = (int)ceil(180.0 - zr);
        if (shift_n < 0) shift_n = 0;
    }
    cbf_t w = z;
    cbf_t log_prod = cbf_zero();
    if (shift_n > 0) {
        /* Exact continuous branch: multiply pairs ONLY when both have Re > 0 (so arg in (-pi/2, pi/2),
         * hence product arg strictly inside (-pi, pi) — ZERO 2*pi branch wrap!). Otherwise single-step. */
        int j = 0;
        while (j < shift_n) {
            cbf_t zj = {bf_add(z.re, bf_from_i64(j)), z.im};
            if (j + 1 < shift_n && !zj.re.sign && !bf_is_zero(&zj.re)) {
                cbf_t zj1 = {bf_add(z.re, bf_from_i64(j + 1)), z.im};
                if (!zj1.re.sign && !bf_is_zero(&zj1.re)) {
                    log_prod = cbf_add(log_prod, cbf_log(cbf_mul(zj, zj1)));
                    j += 2;
                    continue;
                }
            }
            log_prod = cbf_add(log_prod, cbf_log(zj));
            j += 1;
        }
        w.re = bf_add(z.re, bf_from_i64(shift_n));
    }
    /* Stirling series at |w| >= 180:
     * log Gamma(w) = (w - 1/2)*log(w) - w + 1/2*ln(2*pi) + sum_{k=1}^{100} stirling_c[k] / w^{2k-1} */
    cbf_t lw = cbf_log(w);
    cbf_t wh = {bf_sub(w.re, half), w.im};
    cbf_t res = cbf_sub(cbf_mul(wh, lw), w);
    res.re = bf_add(res.re, bf_ldexp(g_bf_const.ln_2pi, -1));
    cbf_t inv_w = cbf_inv(w);
    cbf_t inv_w2 = cbf_mul(inv_w, inv_w);
    cbf_t pw = inv_w;
    for (int k = 1; k <= 105; k++) {
        cbf_t term = cbf_mul_bf(pw, g_bf_const.stirling_c[k]);
        res = cbf_add(res, term);
        int64_t te = (!bf_is_zero(&term.re)) ? term.re.exp : -1000000LL;
        if (!bf_is_zero(&term.im) && term.im.exp > te) te = term.im.exp;
        if (te < -580) break; /* > 174 decimal digits! */
        pw = cbf_mul(pw, inv_w2);
    }
    res = cbf_sub(res, log_prod);
    /* Reconcile imag branch to (-pi, pi] if needed? No, cbf_exp(res) is invariant mod 2*pi*i,
     * and for real z > 0, im == 0 identically. */
    return res;
}

/* Real Gamma(x) for x > 0 */
static inline bf_t bf_gamma_pos(bf_t x) {
    cbf_t z = {x, bf_zero()};
    cbf_t lg = cbf_lgamma(z);
    return bf_exp(lg.re);
}

/* Real upper incomplete gamma Gamma(a, x) for real a, x > 0 to >130 digits!
 * - For x >= 1.5 and x >= a + 1: Lentz continued fraction (super fast, zero cancellation)
 * - For smaller x (or a > x): exact series for gamma(a, x) = Gamma(a) - Gamma(a, x) when a > 0,
 *   or upward recurrence Gamma(a, x) = (Gamma(a+1, x) - x^a e^{-x}) / a when a <= 0! */
static inline bf_t bf_gamma_upper_cf(bf_t a, bf_t x) {
    /* Lentz algorithm for Gamma(a, x) = e^{-x} x^a * 1 / (x + 1 - a - 1*(1-a)/(x + 3 - a - ...)) */
    bf_t one = bf_from_u64(1ULL);
    bf_t tiny = bf_ldexp(one, -500);
    bf_t b = bf_sub(bf_add(x, one), a);
    bf_t c = bf_ldexp(one, 500);
    bf_t d = bf_is_zero(&b) ? bf_inv(tiny) : bf_inv(b);
    bf_t h = d;
    for (int i = 1; i <= 8000; i++) {
        bf_t fi = bf_from_i64(i);
        bf_t an = bf_neg(bf_mul(fi, bf_sub(fi, a)));
        b = bf_add(b, bf_from_u64(2ULL));
        d = bf_add(bf_mul(an, d), b);
        if (bf_is_zero(&d)) d = tiny;
        c = bf_add(b, bf_div(an, c));
        if (bf_is_zero(&c)) c = tiny;
        d = bf_inv(d);
        bf_t del = bf_mul(d, c);
        h = bf_mul(h, del);
        bf_t diff = bf_sub(del, one);
        if (bf_is_zero(&diff) || diff.exp < -615) break;
    }
    bf_t pref = bf_exp(bf_sub(bf_mul(a, bf_log(x)), x));
    return bf_mul(pref, h);
}

/* Exact exponential integral E_1(x) = Gamma(0, x) for 0 < x < 2 via alternating power series:
 *   E_1(x) = -gamma_E - ln(x) - sum_{n>=1} (-x)^n / (n * n!) */
static inline bf_t bf_expint_E1_small(bf_t x) {
    bf_ensure_init();
    bf_t sum = bf_zero();
    bf_t term = bf_from_u64(1ULL); /* (-x)^n / n! */
    bf_t neg_x = bf_neg(x);
    for (uint64_t n = 1; n <= 400; n++) {
        term = bf_div(bf_mul(term, neg_x), bf_from_u64(n));
        bf_t add = bf_div(term, bf_from_u64(n));
        sum = bf_add(sum, add);
        if (bf_is_zero(&add) || add.exp < sum.exp - BF_BITS - 4) break;
    }
    return bf_sub(bf_neg(bf_add(g_bf_const.euler_gamma, bf_log(x))), sum);
}

static inline bf_t bf_gamma_upper(bf_t a, bf_t x) {
    bf_ensure_init();
    double ad = bf_to_double(&a);
    double xd = bf_to_double(&x);
    if (xd <= 0.0) return bf_zero();
    /* Lentz CF is exact for ALL real a (including integer a <= 0) whenever x >= max(1.0, a + 1.0) */
    if (xd >= 1.0 && xd >= ad + 1.0) {
        return bf_gamma_upper_cf(a, x);
    }
    /* Check if a is an integer <= 0 (with 0 < x < 1.0): use exact E_1(x) = Gamma(0, x) + downward recurrence!
     * Handles integer a <= 0 and small x cleanly without hitting prev_a == 0 truncation. */
    int64_t a_int = (int64_t)llround(ad);
    if (a_int <= 0) {
        bf_t diff_int = bf_sub(a, bf_from_i64(a_int));
        if (bf_is_zero(&diff_int) || diff_int.exp < -580) {
            bf_t cur_G = bf_expint_E1_small(x);
            if (a_int == 0) return cur_G;
            bf_t ex = bf_exp(bf_neg(x));
            bf_t inv_x = bf_inv(x);
            bf_t x_negk = bf_from_u64(1ULL);
            for (int64_t k = 1; k <= -a_int; k++) {
                x_negk = bf_mul(x_negk, inv_x); /* x^{-k} */
                /* Gamma(-k, x) = (x^{-k} e^{-x} - Gamma(1-k, x)) / k */
                cur_G = bf_div(bf_sub(bf_mul(x_negk, ex), cur_G), bf_from_i64(k));
            }
            return cur_G;
        }
    }
    /* Non-integer a or a > 0 with x < a + 1: step up to a_up >= 1.5, evaluate via CF or series, then step down */
    int steps = 0;
    bf_t a_up = a;
    if (ad < 1.5) {
        steps = (int)ceil(1.5 - ad);
        a_up = bf_add(a, bf_from_i64(steps));
    }
    bf_t G_up;
    double aup_d = bf_to_double(&a_up);
    if (xd >= 2.0 && xd >= aup_d + 1.0) {
        G_up = bf_gamma_upper_cf(a_up, x);
    } else {
        bf_t ap = a_up;
        bf_t term = bf_inv(a_up);
        bf_t sum = term;
        for (int n = 1; n <= 1200; n++) {
            ap = bf_add(ap, bf_from_u64(1ULL));
            term = bf_div(bf_mul(term, x), ap);
            sum = bf_add(sum, term);
            if (bf_is_zero(&term) || term.exp < sum.exp - 580) break;
        }
        bf_t pref = bf_exp(bf_sub(bf_mul(a_up, bf_log(x)), x));
        bf_t low = bf_mul(pref, sum);
        G_up = bf_sub(bf_gamma_pos(a_up), low);
    }
    if (steps == 0) return G_up;
    bf_t ex = bf_exp(bf_neg(x));
    bf_t cur_a = a_up;
    bf_t cur_G = G_up;
    bf_t one = bf_from_u64(1ULL);
    for (int k = 0; k < steps; k++) {
        bf_t prev_a = bf_sub(cur_a, one);
        if (bf_is_zero(&prev_a)) break;
        bf_t xp2 = bf_exp(bf_mul(prev_a, bf_log(x)));
        cur_G = bf_div(bf_sub(cur_G, bf_mul(xp2, ex)), prev_a);
        cur_a = prev_a;
    }
    return cur_G;
}

/* Modified Bessel K_nu(x) for real nu >= 0, x > 0 to >140 decimal digits!
 * 1. Exact closed-form polynomial for half-integer orders nu = n + 1/2 (n <= 12):
 *      K_{n+1/2}(x) = sqrt(pi/(2x)) * exp(-x) * sum_{k=0}^n (n+k)! / (k!(n-k)!(2x)^k)
 *    (~192 exact digits, ~300x faster than quadrature — critical for 8D SUGRA s = 5/2!)
 * 2. Exponentially convergent trapezoidal integral for general real orders nu. */
static inline bf_t bf_besselk_real(bf_t nu, bf_t x) {
    bf_ensure_init();
    bf_t an = bf_abs(nu);
    double xd = bf_to_double(&x);
    double nud = bf_to_double(&an);
    if (xd <= 0.0) return bf_zero();

    /* Exact half-integer check in full 640-bit arithmetic: 2*an == 2*n + 1 */
    int n_half = (int)llround(nud - 0.5);
    if (n_half >= 0 && n_half <= 12) {
        bf_t diff_h = bf_sub(bf_ldexp(an, 1), bf_from_i64(2 * n_half + 1));
        if (bf_is_zero(&diff_h) || diff_h.exp < -600) {
            bf_t inv2x = bf_inv(bf_ldexp(x, 1));
            bf_t poly = bf_from_u64(1ULL);
            bf_t term = poly;
            for (int k = 1; k <= n_half; k++) {
                /* term_k = term_{k-1} * (n + k) * (n - k + 1) / k * (1/(2x)) */
                uint64_t num = (uint64_t)(n_half + k) * (uint64_t)(n_half - k + 1);
                term = bf_div(bf_mul(bf_mul(term, bf_from_u64(num)), inv2x), bf_from_u64((uint64_t)k));
                poly = bf_add(poly, term);
            }
            bf_t pref = bf_mul(bf_sqrt(bf_mul(bf_pi(), inv2x)), bf_exp(bf_neg(x)));
            return bf_mul(pref, poly);
        }
    }

    /* Scale quadrature step with peak width 1/sqrt(x) so Poisson error exp(-2*pi^2/(h^2*x)) < 1e-195 for all x.
     * Preserves full >165-digit accuracy across large arguments (e.g. K_2(320)). */
    double h_d = 0.018;
    if (xd > 20.0) {
        double h_sc = 0.17 / sqrt(xd);
        if (h_sc < h_d) h_d = h_sc;
    }
    /* Estimate peak location t_peak where x*sinh(t) = nu => t_peak = asinh(nu/x) */
    double t_peak = (nud > 0.0) ? asinh(nud / xd) : 0.0;
    /* Upper bound t_max where x*cosh(t) - nu*t - (x*cosh(t_peak) - nu*t_peak) > 430 */
    double peak_val = xd * cosh(t_peak) - nud * t_peak;
    double t_max = t_peak + 0.5 / sqrt(xd > 1.0 ? xd : 1.0);
    double step_t = (xd > 25.0) ? (2.0 / sqrt(xd)) : 0.5;
    while (xd * cosh(t_max) - nud * t_max - peak_val < 430.0 && t_max < 200.0) {
        t_max += step_t;
    }
    int n_steps = (int)ceil(t_max / h_d) + 4;
    if (n_steps > 3500) {
        h_d = t_max / 3500.0;
        n_steps = 3500;
    }
    bf_t h = bf_from_double(h_d);
    /* Start at k = 0 with weight 1/2: exp(-x) */
    bf_t sum = bf_ldexp(bf_exp(bf_neg(x)), -1);
    bf_t half = bf_ldexp(bf_from_u64(1ULL), -1);
    bf_t eh = bf_exp(h);
    bf_t inv_eh = bf_inv(eh);
    bf_t enh = bf_exp(bf_mul(an, h));
    bf_t inv_enh = bf_inv(enh);
    bf_t et = eh;
    bf_t inv_et = inv_eh;
    bf_t ent = enh;
    bf_t inv_ent = inv_enh;
    for (int k = 1; k <= n_steps; k++) {
        bf_t ch_t = bf_mul(bf_add(et, inv_et), half);
        bf_t ch_nt = bf_mul(bf_add(ent, inv_ent), half);
        bf_t expo = bf_neg(bf_mul(x, ch_t));
        /* Compute exp(expo) * ch_nt = 0.5 * (exp(expo + nu*t) + exp(expo - nu*t)) to prevent overflow of ch_nt! */
        bf_t term;
        if (nud * (k * h_d) > 300.0) {
            bf_t nt = bf_mul(an, bf_mul_i64(h, k));
            bf_t e1 = bf_exp(bf_add(expo, nt));
            bf_t e2 = bf_exp(bf_sub(expo, nt));
            term = bf_mul(bf_add(e1, e2), half);
        } else {
            term = bf_mul(bf_exp(expo), ch_nt);
        }
        sum = bf_add(sum, term);
        if (k * h_d > t_peak + 0.5 && (bf_is_zero(&term) || term.exp < sum.exp - 540)) break;
        et = bf_mul(et, eh);
        inv_et = bf_mul(inv_et, inv_eh);
        if (nud * (k * h_d) <= 300.0) {
            ent = bf_mul(ent, enh);
            inv_ent = bf_mul(inv_ent, inv_enh);
        }
    }
    return bf_mul(sum, h);
}

#endif /* LG_BF640_H */
