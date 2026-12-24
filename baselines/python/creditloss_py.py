#!/usr/bin/env python3
"""
Exact Python/NumPy/SciPy reference implementation & binary protocol helper
for deluair/creditloss-silicon.

Implements the exact same CLM1/CLMO/CLMP binary protocol, counter-based
SplitMix64 -> Xoshiro256** PRNG, Box-Muller Gaussian generator, Stage 1
Vasicek ASRF + Gauss-Legendre ES/UL, Stage 2 Multi-Factor Gaussian Copula MC
+ Euler ES Risk Contributions, and Stage 3 Glasserman-Li (2005) Two-Step
Importance Sampling (Macro Mean Shift + Conditional Exponential Twisting).
"""

from __future__ import annotations

import math
import struct
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import erfc as sp_erfc
from scipy.stats import norm

MAGIC_IN = 0x314D4C43     # "CLM1"
MAGIC_OUT = 0x4F4D4C43    # "CLMO"
MAGIC_PROBE = 0x504D4C43  # "CLMP"
VERSION = 1

FLAG_VASICEK = 1
FLAG_MC = 2
FLAG_IS = 4

IN_HEADER_FMT = "<8IQ3d8d"
IN_HEADER_SIZE = struct.calcsize(IN_HEADER_FMT)
assert IN_HEADER_SIZE == 128

OUT_HEADER_FMT = "<8I4Q32d"
OUT_HEADER_SIZE = struct.calcsize(OUT_HEADER_FMT)
assert OUT_HEADER_SIZE == 320

PROBE_HEADER_FMT = "<4I2Q"
PROBE_HEADER_SIZE = struct.calcsize(PROBE_HEADER_FMT)
assert PROBE_HEADER_SIZE == 32

STAGE_TAG_MC = 0
STAGE_TAG_IS = 0xD1B54A32D192ED03
GOLDEN_GAMMA = 0x9E3779B97F4A7C15

# 32-point Gauss-Legendre nodes/weights on [-1, 1]
GL32_NODES, GL32_WEIGHTS = np.polynomial.legendre.leggauss(32)


def pack_input(
    ead: np.ndarray,
    lgd: np.ndarray,
    pd: np.ndarray,
    loadings: np.ndarray,
    *,
    flags: int = FLAG_VASICEK | FLAG_MC | FLAG_IS,
    n_mc: int = 100_000,
    n_is: int = 20_000,
    seed: int = 20261224,
    alpha_99: float = 0.99,
    alpha_999: float = 0.999,
    is_threshold: float = 0.0,
    is_mu: np.ndarray | list[float] | None = None,
) -> bytes:
    ead_a = np.ascontiguousarray(ead, dtype=np.float64)
    lgd_a = np.ascontiguousarray(lgd, dtype=np.float64)
    pd_a = np.ascontiguousarray(pd, dtype=np.float64)
    load_a = np.ascontiguousarray(loadings, dtype=np.float64)
    if load_a.ndim == 1:
        load_a = load_a.reshape(1, -1)
    k_fac, n_ob = load_a.shape
    assert ead_a.shape == (n_ob,) and lgd_a.shape == (n_ob,) and pd_a.shape == (n_ob,)
    assert 1 <= k_fac <= 8

    mu_padded = [0.0] * 8
    if is_mu is not None:
        for k in range(k_fac):
            mu_padded[k] = float(is_mu[k])

    hdr = struct.pack(
        IN_HEADER_FMT,
        MAGIC_IN,
        VERSION,
        int(flags),
        int(n_ob),
        int(k_fac),
        int(n_mc),
        int(n_is),
        0,
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        float(alpha_99),
        float(alpha_999),
        float(is_threshold),
        *mu_padded,
    )
    return hdr + ead_a.tobytes() + lgd_a.tobytes() + pd_a.tobytes() + load_a.tobytes()


def unpack_output(raw: bytes) -> dict[str, Any]:
    vals = struct.unpack(OUT_HEADER_FMT, raw[:OUT_HEADER_SIZE])
    magic, version, flags, n_ob, k_fac, n_mc, n_is, pad0 = vals[:8]
    assert magic == MAGIC_OUT and version == VERSION and pad0 == 0
    ns_vas, ns_mc, ns_is, ns_tot = vals[8:12]
    f = vals[12:]
    expected_len = OUT_HEADER_SIZE + 6 * n_ob * 8
    assert len(raw) == expected_len, f"Expected {expected_len} B, got {len(raw)} B"
    arrs = np.frombuffer(raw, dtype="<f8", offset=OUT_HEADER_SIZE).reshape(6, n_ob).copy()
    return {
        "flags": flags,
        "n_obligors": n_ob,
        "n_factors": k_fac,
        "n_mc": n_mc,
        "n_is": n_is,
        "ns_vasicek": ns_vas,
        "ns_mc": ns_mc,
        "ns_is": ns_is,
        "ns_total": ns_tot,
        "vas_el": f[0],
        "vas_ul": f[1],
        "vas_var_99": f[2],
        "vas_var_999": f[3],
        "vas_es_99": f[4],
        "vas_es_999": f[5],
        "mc_el": f[6],
        "mc_ul": f[7],
        "mc_var_99": f[8],
        "mc_var_999": f[9],
        "mc_es_99": f[10],
        "mc_es_999": f[11],
        "mc_tail_prob_x": f[12],
        "mc_tail_se_x": f[13],
        "mc_tail_es_x": f[14],
        "is_tail_prob_x": f[15],
        "is_tail_se_x": f[16],
        "is_tail_es_x": f[17],
        "is_vrf": f[18],
        "is_ess": f[19],
        "is_mean_theta": f[20],
        "is_hit_rate": f[21],
        "is_var_99": f[22],
        "is_var_999": f[23],
        "is_es_99": f[24],
        "is_es_999": f[25],
        "total_ead": f[26],
        "total_el_cap": f[27],
        "vas_granularity_addon_999": f[28],
        "mc_es99_rc_sum": f[29],
        "mc_es999_rc_sum": f[30],
        "is_tail_es_rc_sum": f[31],
        "vas_el_i": arrs[0],
        "vas_var999_i": arrs[1],
        "vas_es999_i": arrs[2],
        "mc_rc_es99_i": arrs[3],
        "mc_rc_es999_i": arrs[4],
        "is_rc_tail_i": arrs[5],
    }


def pack_probe_input(op_id: int, values: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(values, dtype="<f8")
    hdr = struct.pack(PROBE_HEADER_FMT, MAGIC_PROBE, VERSION, int(op_id), len(arr), 0, 0)
    return hdr + arr.tobytes()


def unpack_probe_output(raw: bytes) -> tuple[int, int, np.ndarray]:
    magic, version, op_id, count, ns_elapsed, pad = struct.unpack(
        PROBE_HEADER_FMT, raw[:PROBE_HEADER_SIZE]
    )
    assert magic == MAGIC_PROBE and version == VERSION and pad == 0
    arr = np.frombuffer(raw, dtype="<f8", offset=PROBE_HEADER_SIZE).copy()
    assert len(arr) == count
    return op_id, ns_elapsed, arr


def _splitmix64_vec(sm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sm = sm + np.uint64(0x9E3779B97F4A7C15)
    z = sm
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return sm, z


def _xoshiro_seed_lanes(seed: int, stage_tag: int, m_indices: np.ndarray) -> list[np.ndarray]:
    with np.errstate(over="ignore"):
        sm = (
            np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
            ^ np.uint64(stage_tag & 0xFFFFFFFFFFFFFFFF)
            ^ (m_indices.astype(np.uint64) * np.uint64(GOLDEN_GAMMA))
        )
        s = []
        for _ in range(4):
            sm, z = _splitmix64_vec(sm)
            s.append(z)
    return s


def _xoshiro_next(s: list[np.ndarray]) -> np.ndarray:
    with np.errstate(over="ignore"):
        s0, s1, s2, s3 = s[0], s[1], s[2], s[3]
        t5 = s1 * np.uint64(5)
        rot7 = (t5 << np.uint64(7)) | (t5 >> np.uint64(57))
        res = rot7 * np.uint64(9)

        t = s1 << np.uint64(17)
        s2 = s2 ^ s0
        s3 = s3 ^ s1
        s1 = s1 ^ s2
        s0 = s0 ^ s3
        s2 = s2 ^ t
        s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
        s[0], s[1], s[2], s[3] = s0, s1, s2, s3
    return res


def _u64_to_u01_open0(r: np.ndarray) -> np.ndarray:
    """Map uint64 -> uniform in (0, 1] (never zero) matching ARM64+NEON bit trick."""
    bits = np.uint64(0x3FF0000000000000) | (r >> np.uint64(12))
    return 2.0 - bits.view(np.float64)


def _u64_to_u01_closed0(r: np.ndarray) -> np.ndarray:
    """Map uint64 -> uniform in [0, 1) matching ARM64+NEON bit trick."""
    bits = np.uint64(0x3FF0000000000000) | (r >> np.uint64(12))
    return bits.view(np.float64) - 1.0


def _box_muller_pair(s: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    r1 = _xoshiro_next(s)
    r2 = _xoshiro_next(s)
    u1 = _u64_to_u01_open0(r1)
    u2 = _u64_to_u01_closed0(r2)
    rad = np.sqrt(-2.0 * np.log(u1))
    ang = (2.0 * math.pi) * u2
    return rad * np.cos(ang), rad * np.sin(ang)


def compute_optimal_macro_shift(
    c: np.ndarray,
    d: np.ndarray,
    loadings: np.ndarray,
    b: np.ndarray,
    x_thresh: float,
) -> np.ndarray:
    """
    Exact Glasserman-Li (2005) Eq. (17) joint saddlepoint macro factor shift mu* in R^K:
      mu* = argmax_{z in R^K} { inf_{theta >= 0} [psi_z(theta) - theta * x_thresh] - 0.5 * ||z||^2 }
    Solved via L-BFGS-B with the exact Envelope-Theorem analytical gradient:
      grad_z F_x(z) = sum_i ((e^{theta* c_i} - 1) / (1 + p_i(z)(e^{theta* c_i} - 1))) * (-phi(arg_i) / b_i) * a_i.
    Balances systematic macro shift and conditional exponential twisting optimally
    on both granular and concentrated (bank-level) credit portfolios.
    """
    k_fac = loadings.shape[0]
    c_max = float(np.max(c))
    tmax = 50.0 / max(c_max, 1e-12)

    def val_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
        arg = (d - (z @ loadings)) / b
        p = norm.cdf(arg)
        dp_coeff = -norm.pdf(arg) / b
        mu_l = float(np.dot(c, p))
        if mu_l >= x_thresh:
            return 0.5 * float(np.dot(z, z)), z.copy()
        th = 0.0
        for _ in range(25):
            ec = np.exp(np.clip(th * c, -50.0, 50.0))
            den = 1.0 + p * (ec - 1.0)
            q = (p * ec) / den
            d1 = float(np.dot(c, q))
            if abs(d1 - x_thresh) <= 1e-11 * x_thresh:
                break
            d2 = float(np.dot(c * c, q * (1.0 - q)))
            if d2 <= 1e-30:
                break
            tnew = th - (d1 - x_thresh) / d2
            if tnew < 0.0:
                tnew = 0.5 * th
            elif tnew > tmax:
                tnew = tmax
            th = tnew
        ec = np.exp(np.clip(th * c, -50.0, 50.0))
        den = 1.0 + p * (ec - 1.0)
        fx = float(np.sum(np.log(den))) - th * x_thresh
        dpsi_dp = (ec - 1.0) / den
        grad_fx = loadings @ (dpsi_dp * dp_coeff)
        return -(fx - 0.5 * float(np.dot(z, z))), -(grad_fx - z)

    res = minimize(
        val_and_grad,
        -0.5 * np.ones(k_fac, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-10.0, 10.0)] * k_fac,
    )
    return np.clip(np.asarray(res.x, dtype=np.float64), -10.0, 10.0)


def run_creditloss_python(in_bytes: bytes) -> bytes:
    """Execute full CLM1 pipeline in pure NumPy/SciPy matching C/ARM64 ABI."""
    hdr = struct.unpack(IN_HEADER_FMT, in_bytes[:IN_HEADER_SIZE])
    magic, version, flags, n_ob, k_fac, n_mc, n_is, pad0, seed = hdr[:9]
    alpha_99, alpha_999, is_threshold = hdr[9:12]
    is_mu = np.array(hdr[12 : 12 + k_fac], dtype=np.float64)
    assert magic == MAGIC_IN and version == VERSION and pad0 == 0

    payload = np.frombuffer(in_bytes, dtype="<f8", offset=IN_HEADER_SIZE)
    ead = payload[0:n_ob].copy()
    lgd = payload[n_ob : 2 * n_ob].copy()
    pd = payload[2 * n_ob : 3 * n_ob].copy()
    loadings = payload[3 * n_ob : (3 + k_fac) * n_ob].reshape(k_fac, n_ob).copy()

    t_start = time.perf_counter_ns()

    c = ead * lgd
    total_ead = float(np.sum(ead))
    total_el_cap = float(np.sum(c))
    rho = np.sum(loadings * loadings, axis=0)
    sqrt_rho = np.sqrt(rho)
    b = np.sqrt(1.0 - rho)
    d = norm.ppf(pd)
    d_over_b = d / b
    a_tilde = loadings / b[None, :]

    # --- Stage 1: Exact Vasicek ASRF + Gauss-Legendre ES & UL ---
    t_s1_0 = time.perf_counter_ns()
    vas_el_i = np.zeros(n_ob, dtype=np.float64)
    vas_var999_i = np.zeros(n_ob, dtype=np.float64)
    vas_es999_i = np.zeros(n_ob, dtype=np.float64)
    vas_el = vas_ul = vas_var_99 = vas_var_999 = vas_es_99 = vas_es_999 = 0.0

    if flags & FLAG_VASICEK:
        z99 = float(norm.ppf(alpha_99))
        z999 = float(norm.ppf(alpha_999))
        vas_el_i = c * pd
        vas_el = float(np.sum(vas_el_i))

        p_v99 = norm.cdf((d + sqrt_rho * z99) / b)
        p_v999 = norm.cdf((d + sqrt_rho * z999) / b)
        vas_var_99 = float(np.sum(c * p_v99))
        vas_var999_i = c * p_v999
        vas_var_999 = float(np.sum(vas_var999_i))

        # 32-pt Gauss-Legendre on [z_a, z_a + 8.5] for ES_99 and ES_999
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        half_w = 4.25
        for z_a, alpha_a, is_999 in ((z99, alpha_99, False), (z999, alpha_999, True)):
            zq = (z_a + half_w) + half_w * GL32_NODES  # (32,)
            wq = half_w * GL32_WEIGHTS * inv_sqrt2pi * np.exp(-0.5 * zq * zq) / (1.0 - alpha_a)
            # (32, N)
            arg = (d[None, :] + zq[:, None] * sqrt_rho[None, :]) / b[None, :]
            es_prob_i = wq @ (0.5 * sp_erfc(-arg / math.sqrt(2.0)))
            es_i = c * es_prob_i
            if is_999:
                vas_es999_i = es_i
                vas_es_999 = float(np.sum(es_i))
            else:
                vas_es_99 = float(np.sum(es_i))

        # 64-pt composite Gauss-Legendre on [-8.5, 0] U [0, 8.5] for exact ASRF UL
        zq_pos = half_w + half_w * GL32_NODES
        zq_neg = -half_w + half_w * GL32_NODES
        zq_all = np.concatenate([zq_neg, zq_pos])
        wq_all = np.concatenate([half_w * GL32_WEIGHTS, half_w * GL32_WEIGHTS])
        phi_z = inv_sqrt2pi * np.exp(-0.5 * zq_all * zq_all)
        arg_ul = (d[None, :] + zq_all[:, None] * sqrt_rho[None, :]) / b[None, :]
        L_z = (0.5 * sp_erfc(-arg_ul / math.sqrt(2.0))) @ c
        e_l2 = float(np.sum(wq_all * phi_z * L_z * L_z))
        vas_ul = math.sqrt(max(e_l2 - vas_el * vas_el, 0.0))
    t_s1_1 = time.perf_counter_ns()

    # --- Stage 2: Multi-Factor Gaussian Copula Crude MC + Euler RC ---
    t_s2_0 = time.perf_counter_ns()
    mc_el = mc_ul = mc_var_99 = mc_var_999 = mc_es_99 = mc_es_999 = 0.0
    mc_tail_prob_x = mc_tail_se_x = mc_tail_es_x = 0.0
    mc_rc_es99_i = np.zeros(n_ob, dtype=np.float64)
    mc_rc_es999_i = np.zeros(n_ob, dtype=np.float64)
    mc_es99_rc_sum = mc_es999_rc_sum = 0.0

    if flags & FLAG_MC:
        L_raw = np.zeros(n_mc, dtype=np.float64)
        chunk = 16_384
        for start in range(0, n_mc, chunk):
            end = min(start + chunk, n_mc)
            m_idx = np.arange(start, end, dtype=np.uint64)
            s = _xoshiro_seed_lanes(seed, STAGE_TAG_MC, m_idx)
            # Draw K factors
            Z = np.empty((k_fac, end - start), dtype=np.float64)
            for k in range(0, k_fac, 2):
                z0, z1 = _box_muller_pair(s)
                Z[k] = z0
                if k + 1 < k_fac:
                    Z[k + 1] = z1
            loss_acc = np.zeros(end - start, dtype=np.float64)
            for i in range(0, n_ob, 2):
                e0, e1 = _box_muller_pair(s)
                th0 = d_over_b[i] - (a_tilde[:, i] @ Z)
                loss_acc += np.where(e0 <= th0, c[i], 0.0)
                if i + 1 < n_ob:
                    th1 = d_over_b[i + 1] - (a_tilde[:, i + 1] @ Z)
                    loss_acc += np.where(e1 <= th1, c[i + 1], 0.0)
            L_raw[start:end] = loss_acc

        mc_el = float(np.mean(L_raw))
        mc_ul = float(np.sqrt(max(float(np.mean(L_raw * L_raw)) - mc_el * mc_el, 0.0)))

        k99 = min(max(int(alpha_99 * n_mc), 0), n_mc - 1)
        k999 = min(max(int(alpha_999 * n_mc), 0), n_mc - 1)
        L_part = np.partition(L_raw, [k99, k999])
        mc_var_99 = float(L_part[k99])
        mc_var_999 = float(L_part[k999])

        mask_x = L_raw > is_threshold
        n_x = int(np.sum(mask_x))
        mc_tail_prob_x = n_x / float(n_mc)
        mc_tail_se_x = math.sqrt(mc_tail_prob_x * (1.0 - mc_tail_prob_x) / float(n_mc))
        mc_tail_es_x = float(np.mean(L_raw[mask_x])) if n_x > 0 else 0.0

        # Exact Acerbi-Tasche (2002) discrete ES & boundary-prorated Euler RC
        n99_gt = int(np.sum(L_raw > mc_var_99))
        n99_eq = int(np.sum(L_raw == mc_var_99))
        sum_gt99 = float(np.sum(L_raw[L_raw > mc_var_99]))
        rem99 = min(max(float(n_mc) * (1.0 - alpha_99) - n99_gt, 0.0), float(n99_eq))
        theta99 = (rem99 / float(n99_eq)) if n99_eq > 0 else 0.0
        eff99 = float(n99_gt) + rem99
        mc_es_99 = ((sum_gt99 + rem99 * mc_var_99) / eff99) if eff99 > 0.0 else 0.0

        n999_gt = int(np.sum(L_raw > mc_var_999))
        n999_eq = int(np.sum(L_raw == mc_var_999))
        sum_gt999 = float(np.sum(L_raw[L_raw > mc_var_999]))
        rem999 = min(max(float(n_mc) * (1.0 - alpha_999) - n999_gt, 0.0), float(n999_eq))
        theta999 = (rem999 / float(n999_eq)) if n999_eq > 0 else 0.0
        eff999 = float(n999_gt) + rem999
        mc_es_999 = ((sum_gt999 + rem999 * mc_var_999) / eff999) if eff999 > 0.0 else 0.0

        # Pass 2: replay ONLY tail scenarios L_raw >= mc_var_99 with exact Acerbi-Tasche boundary weights
        tail_idx = np.nonzero(L_raw >= mc_var_99)[0]
        n99 = len(tail_idx)
        L_tail = L_raw[tail_idx]
        w99_sub = np.where(L_tail > mc_var_99, 1.0, theta99)
        w999_sub = np.where(L_tail > mc_var_999, 1.0, np.where(L_tail == mc_var_999, theta999, 0.0))

        if n99 > 0:
            s_t = _xoshiro_seed_lanes(seed, STAGE_TAG_MC, tail_idx.astype(np.uint64))
            Zt = np.empty((k_fac, n99), dtype=np.float64)
            for k in range(0, k_fac, 2):
                z0, z1 = _box_muller_pair(s_t)
                Zt[k] = z0
                if k + 1 < k_fac:
                    Zt[k + 1] = z1
            for i in range(0, n_ob, 2):
                e0, e1 = _box_muller_pair(s_t)
                th0 = d_over_b[i] - (a_tilde[:, i] @ Zt)
                hit0 = (e0 <= th0).astype(np.float64)
                mc_rc_es99_i[i] = (c[i] * float(np.dot(hit0, w99_sub)) / eff99) if eff99 > 0.0 else 0.0
                mc_rc_es999_i[i] = (c[i] * float(np.dot(hit0, w999_sub)) / eff999) if eff999 > 0.0 else 0.0
                if i + 1 < n_ob:
                    th1 = d_over_b[i + 1] - (a_tilde[:, i + 1] @ Zt)
                    hit1 = (e1 <= th1).astype(np.float64)
                    mc_rc_es99_i[i + 1] = (c[i + 1] * float(np.dot(hit1, w99_sub)) / eff99) if eff99 > 0.0 else 0.0
                    mc_rc_es999_i[i + 1] = (c[i + 1] * float(np.dot(hit1, w999_sub)) / eff999) if eff999 > 0.0 else 0.0
        mc_es99_rc_sum = float(np.sum(mc_rc_es99_i))
        mc_es999_rc_sum = float(np.sum(mc_rc_es999_i))
    t_s2_1 = time.perf_counter_ns()

    # --- Stage 3: Glasserman-Li (2005) Two-Step Importance Sampling ---
    t_s3_0 = time.perf_counter_ns()
    is_tail_prob_x = is_tail_se_x = is_tail_es_x = is_vrf = is_ess = 0.0
    is_mean_theta = is_hit_rate = is_var_99 = is_var_999 = is_es_99 = is_es_999 = 0.0
    is_rc_tail_i = np.zeros(n_ob, dtype=np.float64)
    is_tail_es_rc_sum = 0.0

    if flags & FLAG_IS:
        half_mu2 = 0.5 * float(np.dot(is_mu, is_mu))
        c_max = float(np.max(c))
        theta_max = 50.0 / max(c_max, 1e-12)
        L_is = np.zeros(n_is, dtype=np.float64)
        W_is = np.zeros(n_is, dtype=np.float64)
        sum_w_hit = 0.0
        sum_w2_hit = 0.0
        sum_wl_hit = 0.0
        sum_theta = 0.0
        n_hits = 0

        # Process in chunks for vector speed while keeping exact per-scenario PRNG order
        m_all = np.arange(n_is, dtype=np.uint64)
        s_is = _xoshiro_seed_lanes(seed, STAGE_TAG_IS, m_all)
        Z_is = np.empty((k_fac, n_is), dtype=np.float64)
        for k in range(0, k_fac, 2):
            z0, z1 = _box_muller_pair(s_is)
            Z_is[k] = z0 + is_mu[k]
            if k + 1 < k_fac:
                Z_is[k + 1] = z1 + is_mu[k + 1]

        # Pre-draw uniforms for obligors in exact scenario-major sequence
        # (matching scenario-by-scenario loop in C & ARM64!)
        # Note: to keep memory O(N), draw inside each scenario using scalar/chunked state
        for m in range(n_is):
            z_m = Z_is[:, m]
            log_wz = -float(np.dot(is_mu, z_m)) + half_mu2
            arg = d_over_b - (z_m @ a_tilde)
            p_cond = 0.5 * sp_erfc(-arg / math.sqrt(2.0))
            mu_l = float(np.dot(c, p_cond))

            theta = 0.0
            psi = 0.0
            if mu_l < is_threshold:
                # Damped Newton-Raphson on strictly convex CGF psi_Z(theta)
                for _ in range(12):
                    ec = np.exp(theta * c)
                    denom = 1.0 + p_cond * (ec - 1.0)
                    q_cond = (p_cond * ec) / denom
                    d1 = float(np.dot(c, q_cond))
                    err = d1 - is_threshold
                    if abs(err) <= 1e-10 * is_threshold:
                        break
                    d2 = float(np.dot(c * c, q_cond * (1.0 - q_cond)))
                    if d2 <= 1e-30:
                        break
                    step = err / d2
                    theta_new = theta - step
                    if theta_new < 0.0:
                        theta_new = 0.5 * theta
                    elif theta_new > theta_max:
                        theta_new = theta_max
                    theta = theta_new
                ec = np.exp(theta * c)
                denom = 1.0 + p_cond * (ec - 1.0)
                q_cond = (p_cond * ec) / denom
                psi = float(np.sum(np.log(denom)))
            else:
                q_cond = p_cond

            sum_theta += theta

            # Draw N uniforms from scenario m's Xoshiro256** state
            s0 = int(s_is[0][m])
            s1 = int(s_is[1][m])
            s2 = int(s_is[2][m])
            s3 = int(s_is[3][m])
            mask64 = 0xFFFFFFFFFFFFFFFF
            loss_m = 0.0
            defs = np.zeros(n_ob, dtype=np.bool_)
            for i in range(n_ob):
                t5 = (s1 * 5) & mask64
                rot7 = ((t5 << 7) | (t5 >> 57)) & mask64
                res = (rot7 * 9) & mask64
                t = (s1 << 17) & mask64
                s2 ^= s0
                s3 ^= s1
                s1 ^= s2
                s0 ^= s3
                s2 ^= t
                s3 = ((s3 << 45) | (s3 >> 19)) & mask64
                u_bits = 0x3FF0000000000000 | (res >> 12)
                u = struct.unpack("<d", struct.pack("<Q", u_bits))[0] - 1.0
                if u < q_cond[i]:
                    defs[i] = True
                    loss_m += c[i]

            w_m = math.exp(log_wz - theta * loss_m + psi)
            L_is[m] = loss_m
            W_is[m] = w_m
            if loss_m > is_threshold:
                n_hits += 1
                sum_w_hit += w_m
                sum_w2_hit += w_m * w_m
                sum_wl_hit += w_m * loss_m
                is_rc_tail_i += np.where(defs, w_m * c, 0.0)

        is_tail_prob_x = sum_w_hit / float(n_is)
        var_y = max((sum_w2_hit / float(n_is)) - is_tail_prob_x * is_tail_prob_x, 0.0)
        is_tail_se_x = math.sqrt(var_y / float(n_is))
        if sum_w_hit > 0.0:
            is_tail_es_x = sum_wl_hit / sum_w_hit
            is_rc_tail_i /= sum_w_hit
            is_ess = (sum_w_hit * sum_w_hit) / max(sum_w2_hit, 1e-300)
        if is_tail_se_x > 0.0 and 0.0 < is_tail_prob_x < 1.0:
            crude_var = is_tail_prob_x * (1.0 - is_tail_prob_x) / float(n_is)
            is_vrf = crude_var / (is_tail_se_x * is_tail_se_x)
        is_mean_theta = sum_theta / float(n_is)
        is_hit_rate = n_hits / float(n_is)
        is_tail_es_rc_sum = float(np.sum(is_rc_tail_i))

        # Exact Acerbi-Tasche (2002) weighted IS empirical quantiles & boundary-prorated ES
        order = np.argsort(-L_is, kind="mergesort")
        L_desc = L_is[order]
        W_desc = W_is[order]
        cum_w = np.cumsum(W_desc)
        for alpha_a, is_999 in ((alpha_99, False), (alpha_999, True)):
            target_w = float(n_is) * (1.0 - alpha_a)
            idx = int(np.searchsorted(cum_w, target_w, side="left"))
            if idx >= n_is:
                idx = n_is - 1
            var_val = float(L_desc[idx])
            gt_mask = L_desc > var_val
            eq_mask = L_desc == var_val
            w_gt = float(np.sum(W_desc[gt_mask]))
            wl_gt = float(np.dot(W_desc[gt_mask], L_desc[gt_mask]))
            w_eq = float(np.sum(W_desc[eq_mask]))
            rem_w = min(max(target_w - w_gt, 0.0), w_eq)
            eff_w = w_gt + rem_w
            es_val = ((wl_gt + var_val * rem_w) / eff_w) if eff_w > 0.0 else var_val
            if is_999:
                is_var_999, is_es_999 = var_val, es_val
            else:
                is_var_99, is_es_99 = var_val, es_val
    t_s3_1 = time.perf_counter_ns()
    t_end = time.perf_counter_ns()

    gran_addon = (mc_var_999 - vas_var_999) if ((flags & FLAG_VASICEK) and (flags & FLAG_MC)) else 0.0

    out_hdr = struct.pack(
        OUT_HEADER_FMT,
        MAGIC_OUT,
        VERSION,
        flags,
        n_ob,
        k_fac,
        n_mc,
        n_is,
        0,
        t_s1_1 - t_s1_0,
        t_s2_1 - t_s2_0,
        t_s3_1 - t_s3_0,
        t_end - t_start,
        vas_el, vas_ul, vas_var_99, vas_var_999, vas_es_99, vas_es_999,
        mc_el, mc_ul, mc_var_99, mc_var_999, mc_es_99, mc_es_999,
        mc_tail_prob_x, mc_tail_se_x, mc_tail_es_x,
        is_tail_prob_x, is_tail_se_x, is_tail_es_x, is_vrf, is_ess,
        is_mean_theta, is_hit_rate, is_var_99, is_var_999, is_es_99, is_es_999,
        total_ead, total_el_cap, gran_addon,
        mc_es99_rc_sum, mc_es999_rc_sum, is_tail_es_rc_sum,
    )
    return (
        out_hdr
        + vas_el_i.astype("<f8").tobytes()
        + vas_var999_i.astype("<f8").tobytes()
        + vas_es999_i.astype("<f8").tobytes()
        + mc_rc_es99_i.astype("<f8").tobytes()
        + mc_rc_es999_i.astype("<f8").tobytes()
        + is_rc_tail_i.astype("<f8").tobytes()
    )
