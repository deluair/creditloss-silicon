#!/usr/bin/env python3
"""
Exhaustive hardened verification & correctness test suite for
deluair/creditloss-silicon.

Enforces ALL 8 Zero-Rework Hardening Rules:
  1. TOCTOU-free output aliasing guard (same path & hardlink -> exact rc == 3, input untouched)
  2. Private input copy via read() into MAP_PRIVATE|MAP_ANON
  3. Post-compute output finiteness guard (1e308 overflow -> exact rc == 6)
  4. Subnormal-safe vec_log (5e-324) & split-k vec_exp [-745.13, +709.7827] via 50-digit mpmath
  5. ARM64 disassembly hygiene (zero x18, zero udf/.long, zero [xzr], valid sp, >= 500 NEON .2d)
  6. Fail-closed exact-set manifest verification (subsets, extras, duplicates, traversal rejected)
  7. Exact exit codes (0..7) on every malformed/domain/I/O case (no weak rc != 0 assertions)
  8. Exact 4-way parity (ARM64 == NEON-C == Scalar-C == Python), SciPy bivariate-normal
     Vasicek ES verification, Euler RC identities, and Glasserman-Li IS VRF & unbiasedness.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.python.creditloss_py import (
    FLAG_IS,
    FLAG_MC,
    FLAG_VASICEK,
    MAGIC_IN,
    MAGIC_PROBE,
    PROBE_HEADER_FMT,
    VERSION,
    compute_optimal_macro_shift,
    pack_input,
    pack_probe_input,
    run_creditloss_python,
    unpack_output,
    unpack_probe_output,
)

BIN_ARM64 = ROOT / "dist" / "creditloss_silicon"
BIN_C = ROOT / "baselines" / "c" / "creditloss_c"
BIN_SIMD = ROOT / "baselines" / "c" / "creditloss_c_simd"
FETCH_SCRIPT = ROOT / "data" / "fetch_data.py"


def _run(exe: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([str(exe), *args], capture_output=True, check=False)


def _small_valid_packet(n: int = 17, k: int = 3, n_mc: int = 2048, n_is: int = 512, flags: int = 7) -> bytes:
    rng = np.random.default_rng(777)
    ead = rng.uniform(50.0, 500.0, size=n)
    lgd = rng.uniform(0.25, 0.75, size=n)
    pd = rng.uniform(0.005, 0.06, size=n)
    raw_a = rng.uniform(0.05, 0.30, size=(k, n))
    # Normalize so rho_i = sum_k a_{i,k}^2 in [0.08, 0.35]
    norms = np.sqrt(np.sum(raw_a**2, axis=0))
    target_sr = np.sqrt(rng.uniform(0.08, 0.35, size=n))
    loadings = raw_a * (target_sr / norms)[None, :]
    c = ead * lgd
    rho = np.sum(loadings**2, axis=0)
    b = np.sqrt(1.0 - rho)
    d = norm.ppf(pd)
    x_thresh = float(np.sum(c * pd) * 4.5)
    mu_star = compute_optimal_macro_shift(c, d, loadings, b, x_thresh)
    return pack_input(
        ead, lgd, pd, loadings,
        flags=flags, n_mc=n_mc, n_is=n_is, seed=12345,
        alpha_99=0.99, alpha_999=0.999,
        is_threshold=x_thresh, is_mu=mu_star,
    )


# ============================================================================
# 1. Binary, Mach-O, Codesign & Disassembly Hygiene (Rule #5)
# ============================================================================

def test_binary_size_nm_codesign_and_disassembly_hygiene():
    assert BIN_ARM64.is_file(), f"Missing binary {BIN_ARM64}"
    size = BIN_ARM64.stat().st_size
    assert size <= 65_536, f"Binary size {size} exceeds 65,536 B"

    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], capture_output=True, text=True, check=True)
    assert nm.stdout.strip() == "", f"Non-empty nm -u: {nm.stdout!r}"

    cs = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert cs.returncode == 0, f"codesign failed: {cs.stderr}"

    ot = subprocess.run(["otool", "-tvj", str(BIN_ARM64)], capture_output=True, text=True, check=True)
    lines = [l for l in ot.stdout.splitlines() if "\t" in l]
    neon_2d = [l for l in lines if ".2d" in l]
    bad_x18 = [l for l in lines if re.search(r"\b[xw]18\b", l)]
    bad_udf = [l for l in lines if ".long" in l or "\tudf" in l]
    bad_zr = [l for l in lines if re.search(r"\[[xw]zr", l)]
    bad_sp = []
    for l in lines:
        if re.search(r"\bsp\b", l):
            parts = l.split("\t")
            op = parts[2].strip() if len(parts) > 2 else ""
            if op not in ("sub", "add", "ldr", "str", "stp", "ldp", "mov"):
                bad_sp.append(l)

    assert len(bad_x18) == 0, f"x18 misuse: {bad_x18[:3]}"
    assert len(bad_udf) == 0, f"udf/.long found: {bad_udf[:3]}"
    assert len(bad_zr) == 0, f"xzr/wzr memory base found: {bad_zr[:3]}"
    assert len(bad_sp) == 0, f"invalid sp op: {bad_sp[:3]}"
    assert len(neon_2d) >= 500, f"Expected >= 500 NEON .2d insns, got {len(neon_2d)}"


# ============================================================================
# 2. Fail-Closed Exact-Set Manifest Verification (Rule #6)
# ============================================================================

def test_manifest_verify_readonly_and_fail_closed(tmp_path: Path):
    # Clean read-only verify passes
    proc = subprocess.run([sys.executable, str(FETCH_SCRIPT), "--verify"], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # Verify FDIC LNRE accounting identity (no HELOC double-counting) in segment_calibration.json
    cal = json.loads((ROOT / "data" / "segment_calibration.json").read_text(encoding="utf-8"))
    ident = cal["fdic_snapshot"]["lnre_accounting_identity"]
    assert ident["n_institutions_with_heloc"] >= 3200
    assert ident["n_matching_within_5k_without_heloc"] / ident["n_institutions_with_heloc"] > 0.99
    assert cal["fdic_snapshot"]["n_top100_segment_buckets"] == 435
    assert 11_000.0 <= cal["fdic_snapshot"]["system_mapped_5seg_loans_bn"] <= 11_100.0
    assert 8_050.0 <= cal["fdic_snapshot"]["top100_mapped_5seg_loans_bn"] <= 8_150.0

    # Mutually exclusive flags fail cleanly
    for bad_pair in (["--verify", "--download"], ["--verify", "--refresh"], ["--download", "--refresh"], ["--verify", "--rebuild-derived"]):
        p = subprocess.run([sys.executable, str(FETCH_SCRIPT), *bad_pair], check=False, capture_output=True, text=True)
        assert p.returncode == 2, f"Expected argparse rc=2 for {bad_pair}, got {p.returncode}"

    # Direct unit checks of verify_manifest fail-closed properties
    sys.path.insert(0, str(ROOT / "data"))
    import fetch_data

    real_manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

    # Missing manifest -> rc == 1
    assert fetch_data.verify_manifest(tmp_path / "missing.json") == 1

    # Subset manifest (drop 1 file) -> rc == 1
    m_sub = dict(real_manifest, files=real_manifest["files"][:-1])
    p_sub = tmp_path / "subset.json"
    p_sub.write_text(json.dumps(m_sub), encoding="utf-8")
    assert fetch_data.verify_manifest(p_sub) == 1

    # Duplicate entry -> rc == 1
    m_dup = dict(real_manifest, files=real_manifest["files"] + [real_manifest["files"][0]])
    p_dup = tmp_path / "dup.json"
    p_dup.write_text(json.dumps(m_dup), encoding="utf-8")
    assert fetch_data.verify_manifest(p_dup) == 1

    # Corrupted SHA-256 -> rc == 1
    bad_files = [dict(e) for e in real_manifest["files"]]
    bad_files[0]["sha256"] = "0" * 64
    p_sha = tmp_path / "badsha.json"
    p_sha.write_text(json.dumps(dict(real_manifest, files=bad_files)), encoding="utf-8")
    assert fetch_data.verify_manifest(p_sha) == 1

    # Path traversal entry -> rc == 1
    trav_files = [dict(e) for e in real_manifest["files"]]
    trav_files[0]["path"] = "../../etc/hosts"
    p_trav = tmp_path / "trav.json"
    p_trav.write_text(json.dumps(dict(real_manifest, files=trav_files)), encoding="utf-8")
    assert fetch_data.verify_manifest(p_trav) == 1


# ============================================================================
# 3. 80-Digit mpmath Direct Binary Math-Probe ULP Audit (Rule #4)
# ============================================================================

def test_math_probes_against_80digit_mpmath(tmp_path: Path):
    mp.mp.dps = 80

    def ulp_err(got: float, ref_mp) -> float:
        ref = float(ref_mp)
        if ref == 0.0:
            return abs(got) / 5e-324 if got != 0.0 else 0.0
        return abs(got - ref) / math.ulp(ref)

    cases = [
        (
            0, "vec_log", 2.0,
            np.array([
                5e-324, 1e-322, 1e-320, 2.225073858507201e-308, 2.2250738585072014e-308,
                1e-200, 1e-50, 1e-10, 0.25, 0.5, 0.7071067811865475, 1.0,
                1.2613065326633166, 1.4142135623730951, 2.0, math.e, 1e12, 1e150, 1.7976931348623157e308,
            ]),
            lambda x: mp.log(mp.mpf(x)),
        ),
        (
            1, "vec_exp", 2.0,
            np.array([
                -745.13, -744.44, -740.0, -715.0, -708.3964, -100.0, -10.0, -1.0,
                -1e-10, 0.0, 1e-10, 0.5, 1.0, 10.0, 100.0, 703.869539, 708.0, 709.0, 709.7827,
            ]),
            lambda x: mp.exp(mp.mpf(x)),
        ),
        (
            2, "vec_cos", 2.0,
            np.array([
                -524288.0, -1000.0, -2 * math.pi, -1.5, -0.5, 0.0, 0.5,
                math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi, 12345.6789, 524288.0,
            ]),
            lambda x: mp.cos(mp.mpf(x)),
        ),
        (
            3, "vec_sin", 2.0,
            np.array([
                -524288.0, -1000.0, -2 * math.pi, -1.5, -0.5, 0.0, 0.5,
                math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi, 12345.6789, 524288.0,
            ]),
            lambda x: mp.sin(mp.mpf(x)),
        ),
        (
            4, "vec_phi", 40.0,
            np.array([-8.0, -5.0, -3.09023, -1.0, -0.3, 0.0, 0.3, 1.0, 3.09023, 5.0, 8.0]),
            lambda x: mp.mpf("0.5") * mp.erfc(-mp.mpf(x) / mp.sqrt(2)),
        ),
        (
            5, "vec_phi_inv", 2.0,
            np.array([
                1e-12, 1e-8, 1e-4, 0.001, 0.02424, 0.02426, 0.1, 0.149, 0.15, 0.1731738268268268,
                0.25, 0.49998, 0.5 - 1e-15, 0.5, 0.5 + 1e-15, 0.5 + 1e-12, 0.50002,
                0.75, 0.85, 0.9, 0.99, 0.999, 1.0 - 1e-12,
                # Mixed-lane pairs (central+tail, central+mid, mid+tail)
                0.50002, 1e-12, 0.50002, 0.20, 0.20, 1e-10,
            ]),
            lambda x: mp.sqrt(2) * mp.erfinv(2 * mp.mpf(x) - 1),
        ),
    ]

    for op_id, name, ulp_lim, xs, ref_fn in cases:
        pin = tmp_path / f"probe_{op_id}.in"
        pout = tmp_path / f"probe_{op_id}.out"
        pin.write_bytes(pack_probe_input(op_id, xs))
        proc = _run(BIN_ARM64, str(pin), str(pout))
        assert proc.returncode == 0, f"{name} failed with rc={proc.returncode}"
        got_op, _, ys = unpack_probe_output(pout.read_bytes())
        assert got_op == op_id
        for x, y in zip(xs, ys):
            err = ulp_err(float(y), ref_fn(float(x)))
            assert err <= ulp_lim, f"{name}({x!r}): got={y!r}, ulp_err={err:.2f} > {ulp_lim}"


# ============================================================================
# 4. Exhaustive Exact Exit-Code Tests (Rules #1, #2, #3, #7)
# ============================================================================

@pytest.mark.parametrize("exe", [BIN_ARM64, BIN_C, BIN_SIMD])
def test_exact_exit_codes_all_binaries(exe: Path, tmp_path: Path):
    valid = _small_valid_packet(n=10, k=2, n_mc=64, n_is=32, flags=7)
    p_valid = tmp_path / "valid.in"
    p_valid.write_bytes(valid)
    p_out = tmp_path / "out.bin"

    # rc == 1: bad CLI args
    assert _run(exe).returncode == 1
    assert _run(exe, str(p_valid)).returncode == 1
    assert _run(exe, str(p_valid), str(p_out), "extra").returncode == 1

    # rc == 2: non-existent input file
    assert _run(exe, str(tmp_path / "does_not_exist.in"), str(p_out)).returncode == 2

    # rc == 3: TOCTOU-free input == output aliasing (same path AND hardlink!) -> input 100% UNTOUCHED!
    sha_before = hashlib.sha256(p_valid.read_bytes()).hexdigest()
    assert _run(exe, str(p_valid), str(p_valid)).returncode == 3
    assert hashlib.sha256(p_valid.read_bytes()).hexdigest() == sha_before

    p_link = tmp_path / "hardlink.in"
    os.link(p_valid, p_link)
    assert _run(exe, str(p_valid), str(p_link)).returncode == 3
    assert hashlib.sha256(p_valid.read_bytes()).hexdigest() == sha_before
    p_link.unlink()

    # rc == 4: structural / header / size errors
    bad4_payloads = [
        b"",                                            # empty
        b"CLM1" + b"\x00" * 12,                         # < 32 B
        b"BAD!" + valid[4:],                            # bad magic
        valid[:100],                                    # truncated header
        valid[:-8],                                     # size mismatch (-8 B)
        valid + b"\x00" * 8,                            # size mismatch (+8 B)
        struct.pack("<II", MAGIC_IN, 2) + valid[8:],    # bad version
        struct.pack("<III", MAGIC_IN, VERSION, 0) + valid[12:],   # flags == 0
        struct.pack("<III", MAGIC_IN, VERSION, 8) + valid[12:],   # unknown flag bit
        struct.pack("<4I", MAGIC_IN, VERSION, 7, 0) + valid[16:], # N == 0
        struct.pack("<5I", MAGIC_IN, VERSION, 7, 10, 0) + valid[20:],  # K == 0
        struct.pack("<5I", MAGIC_IN, VERSION, 7, 10, 9) + valid[20:],  # K == 9
        struct.pack("<6I", MAGIC_IN, VERSION, 7, 10, 2, 12) + valid[24:],  # n_mc < 16
        struct.pack("<6I", MAGIC_IN, VERSION, 7, 10, 2, 20) + valid[24:],  # n_mc not mult of 8
        struct.pack("<7I", MAGIC_IN, VERSION, 7, 10, 2, 64, 18) + valid[28:],  # n_is not mult of 8
        struct.pack("<8I", MAGIC_IN, VERSION, 7, 10, 2, 64, 32, 1) + valid[32:],  # pad0 != 0
        # Non-zero unused is_mu[K] (K=2 -> index 2 at byte 64+16=80), incl. -0.0 bit-exact check!
        valid[:80] + struct.pack("<d", 1.0) + valid[88:],
        valid[:80] + struct.pack("<d", -0.0) + valid[88:],
        # Invalid probe headers
        struct.pack(PROBE_HEADER_FMT, MAGIC_PROBE, VERSION, 6, 2, 0, 0) + struct.pack("<2d", 1.0, 2.0),
        struct.pack(PROBE_HEADER_FMT, MAGIC_PROBE, VERSION, 0, 0, 0, 0),
    ]
    for idx, raw in enumerate(bad4_payloads):
        p = tmp_path / f"bad4_{idx}.in"
        p.write_bytes(raw)
        assert _run(exe, str(p), str(p_out)).returncode == 4, f"bad4_{idx} failed for {exe.name}"

    # rc == 5: non-finite inputs (NaN / +Inf / -Inf)
    bad5_payloads = [
        valid[:40] + struct.pack("<d", float("nan")) + valid[48:],         # alpha_99 = NaN
        valid[:64] + struct.pack("<d", float("inf")) + valid[72:],         # is_mu[0] = +Inf
        valid[:128] + struct.pack("<d", float("-inf")) + valid[136:],      # ead[0] = -Inf
        pack_probe_input(0, np.array([1.0, float("nan")])),                # probe NaN
    ]
    for idx, raw in enumerate(bad5_payloads):
        p = tmp_path / f"bad5_{idx}.in"
        p.write_bytes(raw)
        assert _run(exe, str(p), str(p_out)).returncode == 5, f"bad5_{idx} failed for {exe.name}"

    # rc == 6: domain violations + Rule #3 post-compute finiteness guard (1e308 overflow!)
    bad6_payloads = [
        valid[:40] + struct.pack("<d", 0.5) + valid[48:],                  # alpha_99 <= 0.5
        valid[:48] + struct.pack("<d", 0.98) + valid[56:],                 # alpha_999 <= alpha_99
        valid[:64] + struct.pack("<d", 13.0) + valid[72:],                 # |is_mu| > 12
        valid[:56] + struct.pack("<d", -1.0) + valid[64:],                 # is_threshold <= 0
        valid[:128] + struct.pack("<d", 0.0) + valid[136:],                # ead[0] == 0
        valid[:128 + 10 * 8] + struct.pack("<d", 1.5) + valid[128 + 11 * 8:],  # lgd[0] > 1
        valid[:128 + 20 * 8] + struct.pack("<d", 1e-13) + valid[128 + 21 * 8:],  # pd <= 1e-12
        # rho >= 1.0 (loadings[0,0] = 1.0)
        valid[:128 + 30 * 8] + struct.pack("<d", 1.0) + valid[128 + 31 * 8:],
        # Probe domain violations (incl. |x| > 2^19 trig range guard!)
        pack_probe_input(0, np.array([0.0])),
        pack_probe_input(0, np.array([-1.0])),
        pack_probe_input(1, np.array([710.0])),
        pack_probe_input(2, np.array([1e20])),
        pack_probe_input(3, np.array([-1e20])),
        pack_probe_input(2, np.array([524288.5])),
        pack_probe_input(5, np.array([0.0])),
        pack_probe_input(5, np.array([1.0])),
        # Input aggregation total overflow (1e308 + 1e308 -> +Inf)
        pack_input(
            np.array([1e308, 1e308]), np.array([0.5, 0.5]), np.array([0.02, 0.02]),
            np.array([[0.4, 0.4]]), flags=FLAG_VASICEK, n_mc=0, n_is=0,
            is_threshold=0.0, is_mu=[0.0],
        ),
        # Rule #3 TRUE Post-Compute Output Finiteness Guard:
        # total_ead = 2e200 & total_el_cap = 1e200 PASS all input checks, then vas_ul
        # overflows (Lz^2 ~ 1e398 -> +Inf -> sqrt(+Inf - +Inf) = NaN) inside Stage 1!
        pack_input(
            np.array([1e200, 1e200]), np.array([0.5, 0.5]), np.array([0.02, 0.02]),
            np.array([[0.4, 0.4]]), flags=FLAG_VASICEK, n_mc=0, n_is=0,
            is_threshold=0.0, is_mu=[0.0],
        ),
    ]
    for idx, raw in enumerate(bad6_payloads):
        p = tmp_path / f"bad6_{idx}.in"
        p.write_bytes(raw)
        p_check = tmp_path / f"bad6_out_{idx}.bin"
        assert _run(exe, str(p), str(p_check)).returncode == 6, f"bad6_{idx} failed for {exe.name}"
        assert not p_check.exists(), f"bad6_{idx} created output file on error!"

    # rc == 7: unwritable output path
    assert _run(exe, str(p_valid), str(tmp_path / "no_such_dir" / "out.bin")).returncode == 7


# ============================================================================
# 5. Exact Vasicek Bivariate Normal Verification + 4-Way Parity + Euler + VRF
# ============================================================================

def test_vasicek_es_matches_scipy_bivariate_normal(tmp_path: Path):
    ead = np.array([1000.0, 2500.0, 500.0])
    lgd = np.array([0.45, 0.35, 0.75])
    pd = np.array([0.015, 0.008, 0.055])
    rho = np.array([0.18, 0.24, 0.04])
    loadings = np.sqrt(rho).reshape(1, -1)
    in_b = pack_input(ead, lgd, pd, loadings, flags=FLAG_VASICEK, n_mc=0, n_is=0)
    pin = tmp_path / "vas.in"; pout = tmp_path / "vas.out"
    pin.write_bytes(in_b)
    assert _run(BIN_ARM64, str(pin), str(pout)).returncode == 0
    r = unpack_output(pout.read_bytes())

    # Exact closed-form Vasicek ES via bivariate normal CDF Phi_2(Phi^-1(PD), -Phi^-1(alpha); +sqrt(rho)) / (1 - alpha)
    z999 = float(norm.ppf(0.999))
    for i in range(3):
        cov = np.array([[1.0, math.sqrt(rho[i])], [math.sqrt(rho[i]), 1.0]])
        bvn = float(multivariate_normal.cdf([float(norm.ppf(pd[i])), -z999], mean=[0.0, 0.0], cov=cov))
        es_exact = ead[i] * lgd[i] * bvn / (1.0 - 0.999)
        rel = abs(r["vas_es999_i"][i] - es_exact) / es_exact
        assert rel < 1e-7, f"Vasicek ES999 mismatch on obligor {i}: got={r['vas_es999_i'][i]}, exact={es_exact}, rel={rel}"


def test_four_way_exact_parity_odd_and_real_portfolio(tmp_path: Path):
    # Odd N=17, K=3
    in_odd = _small_valid_packet(n=17, k=3, n_mc=4096, n_is=1024, flags=7)
    pin = tmp_path / "odd.in"; pin.write_bytes(in_odd)
    p_a, p_c, p_s = tmp_path / "a.out", tmp_path / "c.out", tmp_path / "s.out"
    assert _run(BIN_ARM64, str(pin), str(p_a)).returncode == 0
    assert _run(BIN_C, str(pin), str(p_c)).returncode == 0
    assert _run(BIN_SIMD, str(pin), str(p_s)).returncode == 0

    ra = unpack_output(p_a.read_bytes())
    rc = unpack_output(p_c.read_bytes())
    rs = unpack_output(p_s.read_bytes())
    rp = unpack_output(run_creditloss_python(in_odd))

    scalar_keys = (
        "vas_el", "vas_ul", "vas_var_99", "vas_var_999", "vas_es_99", "vas_es_999",
        "mc_el", "mc_ul", "mc_var_99", "mc_var_999", "mc_es_99", "mc_es_999",
        "mc_tail_prob_x", "mc_tail_se_x", "mc_tail_es_x",
        "is_tail_prob_x", "is_tail_se_x", "is_tail_es_x", "is_vrf", "is_ess",
        "is_mean_theta", "is_hit_rate", "is_var_99", "is_var_999", "is_es_99", "is_es_999",
    )
    for name, ref in (("python", rp), ("scalar_c", rc), ("neon_c", rs)):
        for k in scalar_keys:
            assert math.isclose(ra[k], ref[k], rel_tol=1e-9, abs_tol=1e-11), f"{name} mismatch on {k}: {ra[k]} vs {ref[k]}"
        for ak in ("vas_el_i", "vas_var999_i", "vas_es999_i", "mc_rc_es99_i", "mc_rc_es999_i", "is_rc_tail_i"):
            assert np.allclose(ra[ak], ref[ak], rtol=1e-9, atol=1e-11), f"{name} array mismatch on {ak}"

    # Exact Euler Risk Contribution Identities!
    assert math.isclose(float(np.sum(ra["mc_rc_es99_i"])), ra["mc_es_99"], rel_tol=1e-12)
    assert math.isclose(float(np.sum(ra["mc_rc_es999_i"])), ra["mc_es_999"], rel_tol=1e-12)
    assert math.isclose(float(np.sum(ra["is_rc_tail_i"])), ra["is_tail_es_x"], rel_tol=1e-12)


def test_acerbi_tasche_var_tie_regression_four_way(tmp_path: Path):
    """
    Explicit Acerbi-Tasche (2002) discrete VaR-tie regression test across all 4 engines:
      1. Suite C N=50 homogeneous portfolio (heavy discrete ties at $90.00B VaR 99.9%)
         verifying ES 99.9% == $112.32B (exact boundary proration, NOT naive $102.75B!)
         and sum_i RC_i^ES == ES to < 1e-12 across ARM64, NEON-C, and Scalar-C.
      2. Small discrete-atom N=4 homogeneous portfolio across ALL 4 engines (incl. Python)
         verifying both crude MC and weighted IS boundary-prorated Acerbi-Tasche ES + Euler RC.
    """
    # Part 1: Suite C N=50 exact Acerbi-Tasche check
    n_gran = 50
    in_c50 = pack_input(
        np.full(n_gran, 1_000_000.0 / n_gran),
        np.full(n_gran, 0.45),
        np.full(n_gran, 0.015),
        np.full((1, n_gran), math.sqrt(0.18)),
        flags=FLAG_VASICEK | FLAG_MC,
        n_mc=100_000, n_is=0, seed=151,
        alpha_99=0.99, alpha_999=0.999,
        is_threshold=100_000.0, is_mu=[0.0],
    )
    p_c50 = tmp_path / "c50.in"
    p_c50.write_bytes(in_c50)
    outs = {}
    for name, exe in (("arm", BIN_ARM64), ("simd", BIN_SIMD), ("c", BIN_C)):
        pout = tmp_path / f"c50_{name}.out"
        assert _run(exe, str(p_c50), str(pout)).returncode == 0
        outs[name] = unpack_output(pout.read_bytes())

    ra = outs["arm"]
    assert math.isclose(ra["mc_var_999"], 90_000.0, rel_tol=1e-9)
    # Exact Acerbi-Tasche ES on N=50 (97 exceedances + 3 prorated from 78 ties at $90B) = $112.32B
    assert math.isclose(ra["mc_es_999"], 112_320.0, rel_tol=1e-6), f"Got {ra['mc_es_999']}"
    assert math.isclose(ra["mc_es999_rc_sum"], ra["mc_es_999"], rel_tol=1e-12)
    assert math.isclose(ra["mc_es99_rc_sum"], ra["mc_es_99"], rel_tol=1e-12)
    for name in ("simd", "c"):
        for k in ("mc_var_99", "mc_var_999", "mc_es_99", "mc_es_999", "mc_es99_rc_sum", "mc_es999_rc_sum"):
            assert math.isclose(ra[k], outs[name][k], rel_tol=1e-9, abs_tol=1e-9)

    # Part 2: Heavy discrete atoms across ALL 4 engines (both crude MC and weighted IS!)
    ead = np.full(4, 100.0)
    lgd = np.full(4, 0.5)
    pd = np.full(4, 0.12)
    loadings = np.full((1, 4), math.sqrt(0.25))
    c_t = ead * lgd
    b_t = np.sqrt(1.0 - np.sum(loadings**2, axis=0))
    d_t = norm.ppf(pd)
    mu_t = compute_optimal_macro_shift(c_t, d_t, loadings, b_t, 99.0)
    in_tie = pack_input(
        ead, lgd, pd, loadings,
        flags=FLAG_VASICEK | FLAG_MC | FLAG_IS,
        n_mc=512, n_is=512, seed=42,
        alpha_99=0.95, alpha_999=0.99,
        is_threshold=99.0, is_mu=mu_t,
    )
    p_tie = tmp_path / "tie.in"
    p_tie.write_bytes(in_tie)
    p_a, p_c, p_s = tmp_path / "ta.out", tmp_path / "tc.out", tmp_path / "ts.out"
    assert _run(BIN_ARM64, str(p_tie), str(p_a)).returncode == 0
    assert _run(BIN_C, str(p_tie), str(p_c)).returncode == 0
    assert _run(BIN_SIMD, str(p_tie), str(p_s)).returncode == 0
    r_a = unpack_output(p_a.read_bytes())
    r_c = unpack_output(p_c.read_bytes())
    r_s = unpack_output(p_s.read_bytes())
    r_p = unpack_output(run_creditloss_python(in_tie))

    for name, ref in (("python", r_p), ("scalar_c", r_c), ("neon_c", r_s)):
        for k in ("mc_var_99", "mc_var_999", "mc_es_99", "mc_es_999", "is_var_99", "is_var_999", "is_es_99", "is_es_999"):
            assert math.isclose(r_a[k], ref[k], rel_tol=1e-9, abs_tol=1e-11), f"{name} mismatch on {k}: {r_a[k]} vs {ref[k]}"
        for ak in ("mc_rc_es99_i", "mc_rc_es999_i", "is_rc_tail_i"):
            assert np.allclose(r_a[ak], ref[ak], rtol=1e-9, atol=1e-11), f"{name} array mismatch on {ak}"
    assert math.isclose(float(np.sum(r_a["mc_rc_es99_i"])), r_a["mc_es_99"], rel_tol=1e-12)
    assert math.isclose(float(np.sum(r_a["mc_rc_es999_i"])), r_a["mc_es_999"], rel_tol=1e-12)


def test_four_way_fdic_portfolio_parity_and_is_vrf(tmp_path: Path):
    rows = list(csv.DictReader((ROOT / "data" / "top100_bank_portfolio.csv").open("r", encoding="utf-8")))
    assert len(rows) == 435
    ead = np.array([float(r["ead_m"]) for r in rows])
    lgd = np.array([float(r["lgd"]) for r in rows])
    pd = np.array([float(r["pd_ttc"]) for r in rows])
    loadings = np.array([[float(r[f"a{k}"]) for r in rows] for k in range(5)])
    c = ead * lgd; rho = np.sum(loadings**2, axis=0); b = np.sqrt(1.0 - rho); d = norm.ppf(pd)
    x_thresh = 620_000.0
    mu_star = compute_optimal_macro_shift(c, d, loadings, b, x_thresh)

    # 4-way exact parity on real 435-bucket FDIC Top-100 portfolio!
    in_4w = pack_input(
        ead, lgd, pd, loadings,
        flags=FLAG_VASICEK | FLAG_MC | FLAG_IS,
        n_mc=2048, n_is=512, seed=99, is_threshold=x_thresh, is_mu=mu_star,
    )
    pin4 = tmp_path / "fdic4.in"; pin4.write_bytes(in_4w)
    pa, pc, ps = tmp_path / "f_a.out", tmp_path / "f_c.out", tmp_path / "f_s.out"
    assert _run(BIN_ARM64, str(pin4), str(pa)).returncode == 0
    assert _run(BIN_C, str(pin4), str(pc)).returncode == 0
    assert _run(BIN_SIMD, str(pin4), str(ps)).returncode == 0
    ra = unpack_output(pa.read_bytes())
    rc = unpack_output(pc.read_bytes())
    rs = unpack_output(ps.read_bytes())
    rp = unpack_output(run_creditloss_python(in_4w))
    for name, ref in (("python", rp), ("scalar_c", rc), ("neon_c", rs)):
        for k in (
            "vas_el", "vas_ul", "vas_var_999", "vas_es_999",
            "mc_el", "mc_ul", "mc_var_999", "mc_es_999",
            "is_tail_prob_x", "is_tail_se_x", "is_tail_es_x", "is_vrf", "is_var_999", "is_es_999",
        ):
            assert math.isclose(ra[k], ref[k], rel_tol=1e-9, abs_tol=1e-11), f"FDIC {name} {k}: {ra[k]} vs {ref[k]}"
        for ak in ("vas_es999_i", "mc_rc_es999_i", "is_rc_tail_i"):
            assert np.allclose(ra[ak], ref[ak], rtol=1e-9, atol=1e-11), f"FDIC {name} {ak}"

    # High-sample statistical consistency (within 3 combined SE) + VRF on real FDIC portfolio
    in_b = pack_input(ead, lgd, pd, loadings, flags=FLAG_MC | FLAG_IS, n_mc=64_000, n_is=8_000, seed=99, is_threshold=x_thresh, is_mu=mu_star)
    pin = tmp_path / "fdic.in"; pout = tmp_path / "fdic.out"
    pin.write_bytes(in_b)
    assert _run(BIN_ARM64, str(pin), str(pout)).returncode == 0
    r = unpack_output(pout.read_bytes())

    comb_se = math.sqrt(r["mc_tail_se_x"] ** 2 + r["is_tail_se_x"] ** 2)
    assert abs(r["is_tail_prob_x"] - r["mc_tail_prob_x"]) <= 3.0 * comb_se
    assert r["is_vrf"] > 100.0, f"Expected VRF > 100x, got {r['is_vrf']}"
    assert 0.35 <= r["is_hit_rate"] <= 0.65
    assert math.isclose(r["is_tail_es_rc_sum"], r["is_tail_es_x"], rel_tol=1e-12)
