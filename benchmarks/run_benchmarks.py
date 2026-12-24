#!/usr/bin/env python3
"""
Benchmark & Empirical US Banking Credit-Risk Evaluation Suite for
deluair/creditloss-silicon.

Produces:
  - results/benchmark_results.json (grounded speeds, throughput, SHA-256 pins)
  - results/empirical_results.json (real 2026 Q3 FDIC Top-100 US banks +
    1991-2026 Q3 Fed CHGDEL multi-factor Vasicek/MC/Glasserman-Li IS study)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.python.creditloss_py import (
    FLAG_IS,
    FLAG_MC,
    FLAG_VASICEK,
    compute_optimal_macro_shift,
    pack_input,
    run_creditloss_python,
    unpack_output,
)

BIN_ARM64 = ROOT / "dist" / "creditloss_silicon"
BIN_C = ROOT / "baselines" / "c" / "creditloss_c"
BIN_SIMD = ROOT / "baselines" / "c" / "creditloss_c_simd"
RESULTS_DIR = ROOT / "results"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_cpu_brand() -> str:
    proc = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or platform.machine()


def get_neon_counts(bin_path: Path) -> dict[str, int]:
    proc = subprocess.run(
        ["otool", "-tvj", str(bin_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [l for l in proc.stdout.splitlines() if "\t" in l]
    neon_2d = sum(1 for l in lines if ".2d" in l)
    neon_16b = sum(1 for l in lines if ".16b" in l)
    bad_x18 = sum(1 for l in lines if re.search(r"\b[xw]18\b", l))
    return {
        "total_insns": len(lines),
        "neon_2d_insns": neon_2d,
        "neon_16b_insns": neon_16b,
        "neon_total_insns": neon_2d + neon_16b,
        "x18_violations": bad_x18,
    }


def run_native_median(exe: Path, in_path: Path, out_path: Path, n_runs: int = 5) -> dict:
    # 1 warmup run
    subprocess.run([str(exe), str(in_path), str(out_path)], check=True)
    runs = []
    for _ in range(n_runs):
        subprocess.run([str(exe), str(in_path), str(out_path)], check=True)
        runs.append(unpack_output(out_path.read_bytes()))
    runs.sort(key=lambda r: r["ns_total"])
    med = runs[len(runs) // 2]
    med["all_ns_total"] = [int(r["ns_total"]) for r in runs]
    med["min_ns_total"] = int(runs[0]["ns_total"])
    med["max_ns_total"] = int(runs[-1]["ns_total"])
    return med


def load_top100_portfolio(pd_col: str = "pd_ttc", use_basel_rho: bool = False):
    cal = json.loads((ROOT / "data" / "segment_calibration.json").read_text(encoding="utf-8"))
    chol = np.array(cal["sector_cholesky_L"], dtype=np.float64)
    rows = list(csv.DictReader((ROOT / "data" / "top100_bank_portfolio.csv").open("r", encoding="utf-8")))
    ead = np.array([float(r["ead_m"]) for r in rows], dtype=np.float64)
    lgd = np.array([float(r["lgd"]) for r in rows], dtype=np.float64)
    pd = np.array([float(r[pd_col]) for r in rows], dtype=np.float64)
    if use_basel_rho:
        loadings = np.zeros((5, len(rows)), dtype=np.float64)
        for i, r in enumerate(rows):
            seg_id = int(r["segment_id"])
            sr = math.sqrt(float(r["rho_basel"]))
            loadings[:, i] = sr * chol[seg_id, :]
    else:
        loadings = np.array([[float(r[f"a{k}"]) for r in rows] for k in range(5)], dtype=np.float64)
    return rows, cal, ead, lgd, pd, loadings


def run_benchmarks() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows, cal, ead, lgd, pd, loadings = load_top100_portfolio("pd_ttc", use_basel_rho=False)
    n_ob = len(rows)
    k_fac = 5
    c = ead * lgd
    rho = np.sum(loadings**2, axis=0)
    b = np.sqrt(1.0 - rho)
    d = norm.ppf(pd)

    # ---- Suite A: Full 3-Stage Benchmark (N=436, K=5, M_mc=100,000, M_is=10,000, x=$620B) ----
    x_bench = 620_000.0
    mu_bench = compute_optimal_macro_shift(c, d, loadings, b, x_bench)
    in_a = pack_input(
        ead, lgd, pd, loadings,
        flags=FLAG_VASICEK | FLAG_MC | FLAG_IS,
        n_mc=100_000, n_is=10_000, seed=20261224,
        alpha_99=0.99, alpha_999=0.999,
        is_threshold=x_bench, is_mu=mu_bench,
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pin_a = td_p / "suite_a.in"
        pin_a.write_bytes(in_a)

        print("Running Suite A (N=436, K=5, M_mc=100,000, M_is=10,000)...")
        r_arm_a = run_native_median(BIN_ARM64, pin_a, td_p / "a_arm.out", n_runs=5)
        r_simd_a = run_native_median(BIN_SIMD, pin_a, td_p / "a_simd.out", n_runs=5)
        r_c_a = run_native_median(BIN_C, pin_a, td_p / "a_c.out", n_runs=5)
        # Python reference: 1 timed run (already takes ~3-4s)
        r_py_a = unpack_output(run_creditloss_python(in_a))

        # Verify strict parity across all 4 engines
        for name, ref in (("python", r_py_a), ("scalar_c", r_c_a), ("neon_c", r_simd_a)):
            for field in ("vas_el", "vas_ul", "vas_var_999", "vas_es_999", "mc_el", "mc_var_999", "mc_es_999", "is_tail_prob_x", "is_tail_es_x"):
                rel = abs(r_arm_a[field] - ref[field]) / max(abs(ref[field]), 1e-12)
                assert rel < 1e-9, f"Parity mismatch vs {name} on {field}: arm={r_arm_a[field]}, ref={ref[field]}"

        # ---- Suite B: High-Throughput MC Sweep (N=436, K=5, M_mc=200,000 = 87.2M obligor-scenarios) ----
        in_b = pack_input(
            ead, lgd, pd, loadings,
            flags=FLAG_MC, n_mc=200_000, n_is=0, seed=20261224,
            alpha_99=0.99, alpha_999=0.999,
            is_threshold=x_bench, is_mu=np.zeros(5),
        )
        pin_b = td_p / "suite_b.in"
        pin_b.write_bytes(in_b)
        print("Running Suite B (MC throughput: N=436, K=5, M_mc=200,000 = 87.2M obligor-scenarios)...")
        r_arm_b = run_native_median(BIN_ARM64, pin_b, td_p / "b_arm.out", n_runs=5)
        r_simd_b = run_native_median(BIN_SIMD, pin_b, td_p / "b_simd.out", n_runs=5)
        r_c_b = run_native_median(BIN_C, pin_b, td_p / "b_c.out", n_runs=5)
        r_py_b = unpack_output(run_creditloss_python(in_b))

        # ---- Suite C: Vasicek ASRF Asymptotic Convergence (1-factor homogeneous, N=50..5000) ----
        print("Running Suite C (Vasicek ASRF limit convergence N=50..5,000)...")
        conv_rows = []
        tot_notional = 1_000_000.0  # $1T homogeneous corporate portfolio
        pd_h, lgd_h, rho_h = 0.015, 0.45, 0.18
        for n_gran in (50, 100, 250, 500, 1000, 2500, 5000):
            ead_h = np.full(n_gran, tot_notional / n_gran, dtype=np.float64)
            lgd_arr = np.full(n_gran, lgd_h, dtype=np.float64)
            pd_arr = np.full(n_gran, pd_h, dtype=np.float64)
            load_arr = np.full((1, n_gran), math.sqrt(rho_h), dtype=np.float64)
            m_conv = 100_000 if n_gran <= 1000 else 40_000
            in_c = pack_input(
                ead_h, lgd_arr, pd_arr, load_arr,
                flags=FLAG_VASICEK | FLAG_MC, n_mc=m_conv, n_is=0, seed=101 + n_gran,
                alpha_99=0.99, alpha_999=0.999,
                is_threshold=100_000.0, is_mu=[0.0],
            )
            pin_c = td_p / f"conv_{n_gran}.in"
            pout_c = td_p / f"conv_{n_gran}.out"
            pin_c.write_bytes(in_c)
            subprocess.run([str(BIN_ARM64), str(pin_c), str(pout_c)], check=True)
            rc = unpack_output(pout_c.read_bytes())
            conv_rows.append(
                {
                    "n_obligors": n_gran,
                    "n_mc": m_conv,
                    "vas_el": round(rc["vas_el"], 2),
                    "vas_var_99": round(rc["vas_var_99"], 2),
                    "vas_var_999": round(rc["vas_var_999"], 2),
                    "vas_es_999": round(rc["vas_es_999"], 2),
                    "mc_el": round(rc["mc_el"], 2),
                    "mc_var_99": round(rc["mc_var_99"], 2),
                    "mc_var_999": round(rc["mc_var_999"], 2),
                    "mc_es_999": round(rc["mc_es_999"], 2),
                    "granularity_addon_999": round(rc["mc_var_999"] - rc["vas_var_999"], 2),
                    "granularity_addon_pct": round(100.0 * (rc["mc_var_999"] - rc["vas_var_999"]) / rc["vas_var_999"], 3),
                    "ns_mc": int(rc["ns_mc"]),
                }
            )

        # ---- Empirical Study: Tail Loss Ladder (Glasserman-Li Two-Step IS), Regimes & Euler Attribution ----
        print("Running Empirical US Banking Credit-Risk Study...")
        tail_ladder = []
        for x_bn in (450, 520, 580, 620, 680, 750):
            x_m = float(x_bn) * 1000.0
            mu_x = compute_optimal_macro_shift(c, d, loadings, b, x_m)
            in_x = pack_input(
                ead, lgd, pd, loadings,
                flags=FLAG_MC | FLAG_IS, n_mc=100_000, n_is=10_000, seed=20261224,
                alpha_99=0.99, alpha_999=0.999,
                is_threshold=x_m, is_mu=mu_x,
            )
            pin_x = td_p / f"tail_{x_bn}.in"
            pout_x = td_p / f"tail_{x_bn}.out"
            pin_x.write_bytes(in_x)
            subprocess.run([str(BIN_ARM64), str(pin_x), str(pout_x)], check=True)
            rx = unpack_output(pout_x.read_bytes())
            tail_ladder.append(
                {
                    "threshold_bn": x_bn,
                    "mu_star": [round(float(v), 4) for v in mu_x],
                    "mu_norm": round(float(np.linalg.norm(mu_x)), 4),
                    "mc_prob": rx["mc_tail_prob_x"],
                    "mc_se": rx["mc_tail_se_x"],
                    "mc_es_bn": round(rx["mc_tail_es_x"] / 1000.0, 2),
                    "is_prob": rx["is_tail_prob_x"],
                    "is_se": rx["is_tail_se_x"],
                    "is_es_bn": round(rx["is_tail_es_x"] / 1000.0, 2),
                    "is_vrf": round(rx["is_vrf"], 2),
                    "is_ess": round(rx["is_ess"], 1),
                    "is_hit_rate": round(rx["is_hit_rate"], 4),
                    "is_mean_theta": rx["is_mean_theta"],
                    "ns_mc": int(rx["ns_mc"]),
                    "ns_is": int(rx["ns_is"]),
                }
            )

        # Regime Comparison: (1) Empirical TTC Multi-Factor, (2) Point-in-Time 2026 Q3, (3) Basel III CRE31 Correlations
        regimes = {}
        for rname, pd_col, use_basel in (
            ("empirical_ttc_multifactor", "pd_ttc", False),
            ("pit_2026q3_multifactor", "pd_2026q3", False),
            ("basel_cre31_correlations", "pd_ttc", True),
        ):
            _, _, r_ead, r_lgd, r_pd, r_load = load_top100_portfolio(pd_col, use_basel_rho=use_basel)
            r_c = r_ead * r_lgd
            r_rho = np.sum(r_load**2, axis=0)
            r_b = np.sqrt(1.0 - r_rho)
            r_d = norm.ppf(r_pd)
            # Pick rare-event threshold near Vasicek 99.9%
            r_x = float(np.sum(r_c * norm.cdf((r_d + np.sqrt(r_rho) * norm.ppf(0.999)) / r_b)))
            r_mu = compute_optimal_macro_shift(r_c, r_d, r_load, r_b, r_x)
            in_r = pack_input(
                r_ead, r_lgd, r_pd, r_load,
                flags=FLAG_VASICEK | FLAG_MC | FLAG_IS,
                n_mc=100_000, n_is=10_000, seed=20261224,
                alpha_99=0.99, alpha_999=0.999,
                is_threshold=r_x, is_mu=r_mu,
            )
            pin_r = td_p / f"reg_{rname}.in"
            pout_r = td_p / f"reg_{rname}.out"
            pin_r.write_bytes(in_r)
            subprocess.run([str(BIN_ARM64), str(pin_r), str(pout_r)], check=True)
            rr = unpack_output(pout_r.read_bytes())
            regimes[rname] = {
                "total_ead_bn": round(rr["total_ead"] / 1000.0, 2),
                "vas_el_bn": round(rr["vas_el"] / 1000.0, 2),
                "vas_ul_bn": round(rr["vas_ul"] / 1000.0, 2),
                "vas_var_99_bn": round(rr["vas_var_99"] / 1000.0, 2),
                "vas_var_999_bn": round(rr["vas_var_999"] / 1000.0, 2),
                "vas_es_999_bn": round(rr["vas_es_999"] / 1000.0, 2),
                "mc_el_bn": round(rr["mc_el"] / 1000.0, 2),
                "mc_ul_bn": round(rr["mc_ul"] / 1000.0, 2),
                "mc_var_99_bn": round(rr["mc_var_99"] / 1000.0, 2),
                "mc_var_999_bn": round(rr["mc_var_999"] / 1000.0, 2),
                "mc_es_99_bn": round(rr["mc_es_99"] / 1000.0, 2),
                "mc_es_999_bn": round(rr["mc_es_999"] / 1000.0, 2),
                "granularity_and_multifactor_diff_999_bn": round((rr["mc_var_999"] - rr["vas_var_999"]) / 1000.0, 2),
                "is_threshold_bn": round(r_x / 1000.0, 2),
                "is_tail_prob_x": rr["is_tail_prob_x"],
                "is_tail_se_x": rr["is_tail_se_x"],
                "is_vrf": round(rr["is_vrf"], 2),
                "mc_es999_pct_of_tier1": round(100.0 * (rr["mc_es_999"] / 1000.0) / cal["fdic_snapshot"]["top100_tier1_capital_bn"], 2),
            }

        # Aggregate Euler ES Risk Contributions from Suite A (100k MC + 10k IS at $620B)
        # By Loan Segment
        seg_agg: dict[str, dict[str, float]] = {}
        for i, r in enumerate(rows):
            code = r["segment_code"]
            if code not in seg_agg:
                seg_agg[code] = {
                    "ead_bn": 0.0, "vas_el_bn": 0.0, "vas_var999_bn": 0.0, "vas_es999_bn": 0.0,
                    "mc_rc_es99_bn": 0.0, "mc_rc_es999_bn": 0.0, "is_rc_tail_bn": 0.0,
                }
            seg_agg[code]["ead_bn"] += ead[i] / 1000.0
            seg_agg[code]["vas_el_bn"] += r_arm_a["vas_el_i"][i] / 1000.0
            seg_agg[code]["vas_var999_bn"] += r_arm_a["vas_var999_i"][i] / 1000.0
            seg_agg[code]["vas_es999_bn"] += r_arm_a["vas_es999_i"][i] / 1000.0
            seg_agg[code]["mc_rc_es99_bn"] += r_arm_a["mc_rc_es99_i"][i] / 1000.0
            seg_agg[code]["mc_rc_es999_bn"] += r_arm_a["mc_rc_es999_i"][i] / 1000.0
            seg_agg[code]["is_rc_tail_bn"] += r_arm_a["is_rc_tail_i"][i] / 1000.0

        tot_ead_bn = r_arm_a["total_ead"] / 1000.0
        tot_es999_bn = r_arm_a["mc_es_999"] / 1000.0
        tot_is_es_bn = r_arm_a["is_tail_es_x"] / 1000.0
        segment_attribution = []
        for seg_meta in cal["segments"]:
            code = seg_meta["code"]
            s = seg_agg[code]
            segment_attribution.append(
                {
                    "code": code,
                    "name": seg_meta["name"],
                    "ead_bn": round(s["ead_bn"], 2),
                    "ead_share_pct": round(100.0 * s["ead_bn"] / tot_ead_bn, 2),
                    "vas_el_bn": round(s["vas_el_bn"], 2),
                    "vas_var999_bn": round(s["vas_var999_bn"], 2),
                    "mc_rc_es99_bn": round(s["mc_rc_es99_bn"], 2),
                    "mc_rc_es999_bn": round(s["mc_rc_es999_bn"], 2),
                    "mc_rc_es999_share_pct": round(100.0 * s["mc_rc_es999_bn"] / tot_es999_bn, 2),
                    "is_rc_tail620_bn": round(s["is_rc_tail_bn"], 2),
                    "is_rc_tail620_share_pct": round(100.0 * s["is_rc_tail_bn"] / tot_is_es_bn, 2),
                    "rho_empirical": seg_meta["rho_empirical_vasicek"],
                    "rho_basel_cre31": seg_meta["rho_basel_cre31"],
                    "pd_ttc_pct": round(100.0 * seg_meta["pd_ttc_mean"], 2),
                    "lgd_pct": round(100.0 * seg_meta["lgd_ttc"], 1),
                }
            )

        # By Bank (Top-15 US Insured Banks)
        banks_meta = {
            int(b["cert"]): b
            for b in csv.DictReader((ROOT / "data" / "fdic_insured_banks.csv").open("r", encoding="utf-8"))
        }
        bank_agg: dict[int, dict[str, object]] = {}
        for i, r in enumerate(rows):
            cert = int(r["cert"])
            if cert not in bank_agg:
                bm = banks_meta[cert]
                bank_agg[cert] = {
                    "cert": cert,
                    "bank_rank": int(r["bank_rank"]),
                    "name": r["bank_name"],
                    "state": bm["state"],
                    "tier1_bn": round(float(bm["rbct1_m"]) / 1000.0, 2),
                    "cet1_pct": float(bm["cet1_pct"]),
                    "ead_bn": 0.0, "vas_el_bn": 0.0, "mc_rc_es99_bn": 0.0,
                    "mc_rc_es999_bn": 0.0, "is_rc_tail620_bn": 0.0,
                }
            bank_agg[cert]["ead_bn"] = float(bank_agg[cert]["ead_bn"]) + ead[i] / 1000.0
            bank_agg[cert]["vas_el_bn"] = float(bank_agg[cert]["vas_el_bn"]) + r_arm_a["vas_el_i"][i] / 1000.0
            bank_agg[cert]["mc_rc_es99_bn"] = float(bank_agg[cert]["mc_rc_es99_bn"]) + r_arm_a["mc_rc_es99_i"][i] / 1000.0
            bank_agg[cert]["mc_rc_es999_bn"] = float(bank_agg[cert]["mc_rc_es999_bn"]) + r_arm_a["mc_rc_es999_i"][i] / 1000.0
            bank_agg[cert]["is_rc_tail620_bn"] = float(bank_agg[cert]["is_rc_tail620_bn"]) + r_arm_a["is_rc_tail_i"][i] / 1000.0

        top15_banks = sorted(bank_agg.values(), key=lambda x: -float(x["ead_bn"]))[:15]
        for b_item in top15_banks:
            e_bn = float(b_item["ead_bn"])
            rc999 = float(b_item["mc_rc_es999_bn"])
            t1 = float(b_item["tier1_bn"])
            b_item["ead_bn"] = round(e_bn, 2)
            b_item["ead_share_pct"] = round(100.0 * e_bn / tot_ead_bn, 2)
            b_item["vas_el_bn"] = round(float(b_item["vas_el_bn"]), 2)
            b_item["mc_rc_es99_bn"] = round(float(b_item["mc_rc_es99_bn"]), 2)
            b_item["mc_rc_es999_bn"] = round(rc999, 2)
            b_item["mc_rc_es999_share_pct"] = round(100.0 * rc999 / tot_es999_bn, 2)
            b_item["is_rc_tail620_bn"] = round(float(b_item["is_rc_tail620_bn"]), 2)
            b_item["rc999_to_tier1_pct"] = round(100.0 * rc999 / max(t1, 0.01), 2)

    # Assemble benchmark_results.json
    ob_scens_b = n_ob * 200_000
    neon_info = get_neon_counts(BIN_ARM64)
    bench_json = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "cpu": get_cpu_brand(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.mac_ver()[0]}",
        },
        "binaries": {
            "creditloss_silicon": {
                "path": "dist/creditloss_silicon",
                "bytes": BIN_ARM64.stat().st_size,
                "sha256": sha256_file(BIN_ARM64),
                **neon_info,
            },
            "creditloss_c": {
                "path": "baselines/c/creditloss_c",
                "bytes": BIN_C.stat().st_size,
                "sha256": sha256_file(BIN_C),
                "flags": "-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror",
            },
            "creditloss_c_simd": {
                "path": "baselines/c/creditloss_c_simd",
                "bytes": BIN_SIMD.stat().st_size,
                "sha256": sha256_file(BIN_SIMD),
                "flags": "-O3 -mcpu=native -Wall -Wextra -Werror",
            },
        },
        "suite_a_full_3stage": {
            "n_obligors": n_ob,
            "n_factors": k_fac,
            "n_mc": 100_000,
            "n_is": 10_000,
            "is_threshold_bn": 620.0,
            "median_ms": {
                "python_numpy_scipy": {
                    "vasicek": round(r_py_a["ns_vasicek"] / 1e6, 3),
                    "mc": round(r_py_a["ns_mc"] / 1e6, 3),
                    "is": round(r_py_a["ns_is"] / 1e6, 3),
                    "total": round(r_py_a["ns_total"] / 1e6, 3),
                },
                "scalar_c": {
                    "vasicek": round(r_c_a["ns_vasicek"] / 1e6, 3),
                    "mc": round(r_c_a["ns_mc"] / 1e6, 3),
                    "is": round(r_c_a["ns_is"] / 1e6, 3),
                    "total": round(r_c_a["ns_total"] / 1e6, 3),
                },
                "neon_c": {
                    "vasicek": round(r_simd_a["ns_vasicek"] / 1e6, 3),
                    "mc": round(r_simd_a["ns_mc"] / 1e6, 3),
                    "is": round(r_simd_a["ns_is"] / 1e6, 3),
                    "total": round(r_simd_a["ns_total"] / 1e6, 3),
                },
                "creditloss_silicon": {
                    "vasicek": round(r_arm_a["ns_vasicek"] / 1e6, 3),
                    "mc": round(r_arm_a["ns_mc"] / 1e6, 3),
                    "is": round(r_arm_a["ns_is"] / 1e6, 3),
                    "total": round(r_arm_a["ns_total"] / 1e6, 3),
                    "min_total": round(r_arm_a["min_ns_total"] / 1e6, 3),
                    "max_total": round(r_arm_a["max_ns_total"] / 1e6, 3),
                },
            },
            "speedup_creditloss_silicon_vs": {
                "python_total": round(r_py_a["ns_total"] / r_arm_a["ns_total"], 2),
                "python_mc": round(r_py_a["ns_mc"] / r_arm_a["ns_mc"], 2),
                "python_is": round(r_py_a["ns_is"] / r_arm_a["ns_is"], 2),
                "scalar_c_total": round(r_c_a["ns_total"] / r_arm_a["ns_total"], 2),
                "scalar_c_mc": round(r_c_a["ns_mc"] / r_arm_a["ns_mc"], 2),
                "scalar_c_is": round(r_c_a["ns_is"] / r_arm_a["ns_is"], 2),
                "neon_c_total": round(r_simd_a["ns_total"] / r_arm_a["ns_total"], 2),
                "neon_c_mc": round(r_simd_a["ns_mc"] / r_arm_a["ns_mc"], 2),
                "neon_c_is": round(r_simd_a["ns_is"] / r_arm_a["ns_is"], 2),
            },
            "euler_identity_check": {
                "mc_es_99_bn": round(r_arm_a["mc_es_99"] / 1000.0, 4),
                "mc_es99_rc_sum_bn": round(r_arm_a["mc_es99_rc_sum"] / 1000.0, 4),
                "mc_es_999_bn": round(r_arm_a["mc_es_999"] / 1000.0, 4),
                "mc_es999_rc_sum_bn": round(r_arm_a["mc_es999_rc_sum"] / 1000.0, 4),
                "is_tail_es_x_bn": round(r_arm_a["is_tail_es_x"] / 1000.0, 4),
                "is_tail_es_rc_sum_bn": round(r_arm_a["is_tail_es_rc_sum"] / 1000.0, 4),
            },
        },
        "suite_b_mc_throughput_200k": {
            "n_obligors": n_ob,
            "n_factors": k_fac,
            "n_mc": 200_000,
            "total_obligor_scenarios": ob_scens_b,
            "median_ms": {
                "python_numpy_scipy": round(r_py_b["ns_mc"] / 1e6, 3),
                "scalar_c": round(r_c_b["ns_mc"] / 1e6, 3),
                "neon_c": round(r_simd_b["ns_mc"] / 1e6, 3),
                "creditloss_silicon": round(r_arm_b["ns_mc"] / 1e6, 3),
            },
            "million_obligor_scenarios_per_sec": {
                "python_numpy_scipy": round(ob_scens_b / (r_py_b["ns_mc"] / 1e3), 2),
                "scalar_c": round(ob_scens_b / (r_c_b["ns_mc"] / 1e3), 2),
                "neon_c": round(ob_scens_b / (r_simd_b["ns_mc"] / 1e3), 2),
                "creditloss_silicon": round(ob_scens_b / (r_arm_b["ns_mc"] / 1e3), 2),
            },
            "speedup_creditloss_silicon_vs": {
                "python": round(r_py_b["ns_mc"] / r_arm_b["ns_mc"], 2),
                "scalar_c": round(r_c_b["ns_mc"] / r_arm_b["ns_mc"], 2),
                "neon_c": round(r_simd_b["ns_mc"] / r_arm_b["ns_mc"], 2),
            },
        },
        "suite_c_vasicek_convergence": conv_rows,
    }
    (RESULTS_DIR / "benchmark_results.json").write_text(
        json.dumps(bench_json, indent=2) + "\n", encoding="utf-8"
    )

    emp_json = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fdic_snapshot": cal["fdic_snapshot"],
        "fed_chgdel_window": cal["fed_chgdel_window"],
        "regimes": regimes,
        "glasserman_li_tail_ladder": tail_ladder,
        "segment_attribution": segment_attribution,
        "top15_banks_euler_rc": top15_banks,
    }
    (RESULTS_DIR / "empirical_results.json").write_text(
        json.dumps(emp_json, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== SUITE A SPEEDUPS (N=436, K=5, M_mc=100k, M_is=10k) ===")
    print(json.dumps(bench_json["suite_a_full_3stage"]["median_ms"], indent=2))
    print(json.dumps(bench_json["suite_a_full_3stage"]["speedup_creditloss_silicon_vs"], indent=2))
    print("\n=== SUITE B MC THROUGHPUT (200k scenarios = 87.2M obligor-scenarios) ===")
    print(json.dumps(bench_json["suite_b_mc_throughput_200k"], indent=2))
    print("\n=== GLASSERMAN-LI TAIL LADDER ===")
    for row in tail_ladder:
        print(
            f"  x=${row['threshold_bn']}B | p_IS={row['is_prob']:.3e} +/- {row['is_se']:.2e} "
            f"| p_MC={row['mc_prob']:.3e} | hit={row['is_hit_rate']:.2f} | VRF={row['is_vrf']:,.1f}x"
        )


if __name__ == "__main__":
    run_benchmarks()
