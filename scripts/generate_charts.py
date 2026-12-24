#!/usr/bin/env python3
"""
Generate publication-grade matplotlib figures in docs/ grounded strictly in
results/benchmark_results.json and results/empirical_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"

BG_DARK = "#0d1522"
PANEL_BG = "#121d2f"
TEXT_MAIN = "#e8edf5"
TEXT_MUTED = "#98a9c0"
GRID_COL = "#24344d"
CYAN = "#38bdf8"
AMBER = "#f59e0b"
EMERALD = "#34d399"
CORAL = "#fb7185"
SLATE = "#64748b"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": GRID_COL,
            "axes.labelcolor": TEXT_MAIN,
            "axes.titlecolor": TEXT_MAIN,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_MAIN,
            "grid.color": GRID_COL,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "legend.facecolor": PANEL_BG,
            "legend.edgecolor": GRID_COL,
        }
    )


def chart_benchmark_speedup(bench: dict) -> None:
    sa = bench["suite_a_full_3stage"]
    sb = bench["suite_b_mc_throughput_200k"]
    ms = sa["median_ms"]
    sp = sa["speedup_creditloss_silicon_vs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=300)
    fig.subplots_adjust(wspace=0.34, top=0.83, bottom=0.16, left=0.08, right=0.97)

    engines = [
        "Python\nNumPy/SciPy",
        "Scalar C\n(-O3 no-vec)",
        "NEON-C\n(-O3 native)",
        "creditloss_silicon\n(Raw ARM64+NEON)",
    ]
    keys = ["python_numpy_scipy", "scalar_c", "neon_c", "creditloss_silicon"]
    mc_vals = [ms[k]["mc"] for k in keys]
    is_vals = [ms[k]["is"] for k in keys]
    tot_vals = [ms[k]["total"] for k in keys]

    x = np.arange(len(engines))
    w = 0.26
    b1 = ax1.bar(x - w, mc_vals, width=w, color=CYAN, label="Stage 2: 100k MC + Euler RC")
    b2 = ax1.bar(x, is_vals, width=w, color=AMBER, label="Stage 3: 10k Glasserman-Li IS")
    b3 = ax1.bar(x + w, tot_vals, width=w, color=EMERALD, label="Total 3-Stage Pipeline")

    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
    ax1.set_xticks(x)
    ax1.set_xticklabels(engines, fontsize=8.8)
    ax1.set_ylabel("Median Runtime (ms, log scale)")
    ax1.set_title(
        f"Full 3-Stage Pipeline Latency\n(N={sa['n_obligors']} FDIC Buckets, K={sa['n_factors']} Factors)",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    ax1.grid(axis="y", alpha=0.55)
    ax1.set_ylim(20, max(tot_vals) * 3.4)
    ax1.legend(loc="upper right", fontsize=8.4, framealpha=0.92)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:,.0f}" if h >= 100 else f"{h:.1f}"
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0, h * 1.12, lbl,
                ha="center", va="bottom", fontsize=7.6, color=TEXT_MAIN,
            )

    speed_txt = (
        f"Total Speedup (creditloss_silicon):\n"
        f"  vs Python/NumPy/SciPy  : {sp['python_total']:.1f}x\n"
        f"  vs Scalar C (no-vec)   : {sp['scalar_c_total']:.2f}x\n"
        f"  vs Matched NEON-C (-O3): {sp['neon_c_total']:.2f}x"
    )
    ax1.text(
        0.03, 0.04, speed_txt, transform=ax1.transAxes,
        fontsize=8.0, family="monospace", va="bottom", ha="left",
        bbox={"boxstyle": "round,pad=0.42", "facecolor": BG_DARK, "edgecolor": CYAN, "alpha": 0.94},
    )

    # Panel 2: Suite B MC Throughput
    tp = sb["million_obligor_scenarios_per_sec"]
    tp_vals = [tp[k] for k in keys]
    colors = [SLATE, "#60a5fa", AMBER, EMERALD]
    bars = ax2.barh(engines, tp_vals, color=colors, height=0.55)
    ax2.invert_yaxis()
    ax2.set_xlabel("Throughput (Million Obligor-Scenarios / sec)")
    pairs_m = sb["total_obligor_scenarios"] / 1e6
    ax2.set_title(
        f"Stage-2 Monte Carlo Throughput\n(200,000 Scenarios x {sb['n_obligors']} Exposures = {pairs_m:.1f}M Pairs)",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    ax2.grid(axis="x", alpha=0.55)
    ax2.set_xlim(0, max(tp_vals) * 1.30)

    for bar, val in zip(bars, tp_vals):
        ax2.text(
            val + max(tp_vals) * 0.02, bar.get_y() + bar.get_height() / 2.0,
            f"{val:,.1f} M/s", va="center", ha="left", fontsize=9.5, fontweight="bold", color=TEXT_MAIN,
        )

    sp_b = sb["speedup_creditloss_silicon_vs"]
    tp_txt = (
        f"Single-Core MC Speedup:\n"
        f"  vs Python : {sp_b['python']:.2f}x\n"
        f"  vs Scalar : {sp_b['scalar_c']:.2f}x\n"
        f"  vs NEON-C : {sp_b['neon_c']:.2f}x"
    )
    # Place cleanly in upper-right empty whitespace above the short Python/Scalar bars!
    ax2.text(
        0.97, 0.95, tp_txt, transform=ax2.transAxes,
        fontsize=8.4, family="monospace", va="top", ha="right",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": BG_DARK, "edgecolor": EMERALD, "alpha": 0.94},
    )

    cpu = bench["hardware"]["cpu"]
    bsize = bench["binaries"]["creditloss_silicon"]["bytes"]
    neon_n = bench["binaries"]["creditloss_silicon"]["neon_total_insns"]
    fig.suptitle(
        f"deluair/creditloss-silicon — Hardware-Timed Benchmark ({cpu}, {bsize:,} B Mach-O, {neon_n} NEON Insns)",
        fontsize=12.4, fontweight="bold", y=0.96, color=TEXT_MAIN,
    )
    fig.savefig(DOCS_DIR / "benchmark_speedup.png", dpi=300)
    plt.close(fig)


def chart_loss_distribution_is(bench: dict, emp: dict) -> None:
    conv = bench["suite_c_vasicek_convergence"]
    ladder = emp["glasserman_li_tail_ladder"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=300)
    fig.subplots_adjust(wspace=0.38, top=0.83, bottom=0.15, left=0.07, right=0.91)

    # Panel 1: Vasicek ASRF Limit Convergence (Acerbi-Tasche ES, uniform 100k MC + 1 SE error bars)
    ns = [r["n_obligors"] for r in conv]
    mc_var = [r["mc_var_999"] / 1000.0 for r in conv]
    mc_var_se = [r["mc_var_999_se"] / 1000.0 for r in conv]
    mc_es = [r["mc_es_999"] / 1000.0 for r in conv]
    mc_es_se = [r["mc_es_999_se"] / 1000.0 for r in conv]
    vas_var = conv[0]["vas_var_999"] / 1000.0
    vas_es = conv[0]["vas_es_999"] / 1000.0

    ax1.errorbar(
        ns, mc_es, yerr=mc_es_se, fmt="o-", color=AMBER, capsize=3,
        linewidth=2.2, markersize=6, label="Finite-N MC ES 99.9% (Acerbi-Tasche, +/-1 SE)",
    )
    ax1.axhline(vas_es, color=AMBER, linestyle="--", linewidth=1.4, alpha=0.85,
                label=f"Exact Vasicek ASRF ES 99.9% (USD {vas_es:.2f}B)")
    ax1.errorbar(
        ns, mc_var, yerr=mc_var_se, fmt="s-", color=CYAN, capsize=3,
        linewidth=2.2, markersize=6, label="Finite-N MC VaR 99.9% (100k MC, +/-1 SE)",
    )
    ax1.axhline(vas_var, color=CYAN, linestyle="--", linewidth=1.4, alpha=0.85,
                label=f"Exact Vasicek ASRF VaR 99.9% (USD {vas_var:.2f}B)")
    ax1.fill_between(ns, vas_var, mc_var, color=CYAN, alpha=0.14, label="Granularity / Name-Concentration Add-On")

    ax1.set_xscale("log")
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(v) for v in ns])
    ax1.set_xlabel("Homogeneous Obligors N (USD 1T Exposure, PD=1.5%, LGD=45%, rho=0.18, 100k MC)")
    ax1.set_ylabel("Portfolio Tail Loss (USD Billions)")
    ax1.set_title("Convergence to Exact Vasicek ASRF Limit", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylim(72, max(mc_es) + 8)
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # Panel 2: Glasserman-Li Two-Step IS Tail Probability & VRF
    xs = [r["threshold_bn"] for r in ladder]
    is_p = [r["is_prob"] for r in ladder]
    is_se = [r["is_se"] for r in ladder]
    mc_p = [r["mc_prob"] if r["mc_prob"] > 0 else np.nan for r in ladder]
    vrfs = [r["is_vrf"] for r in ladder]

    ax2_r = ax2.twinx()
    l1 = ax2.errorbar(
        xs, is_p, yerr=[2.0 * s for s in is_se], fmt="o-", color=CYAN, capsize=4,
        linewidth=2.2, markersize=6, label="Glasserman-Li IS P(L > x) (+/- 2 SE)", zorder=5,
    )
    l2 = ax2.plot(
        xs, mc_p, "x--", color=CORAL, linewidth=1.6, markersize=7,
        label="Crude MC 100k P(L > x)", zorder=4,
    )
    ax2.set_yscale("log")
    ax2.set_ylim(4e-5, 2.5e-2)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0e}".replace("e-0", "e-")))
    ax2.set_xlabel("US Top-100 Insured Banks Tail Loss Threshold x (USD Billions)")
    ax2.set_ylabel("Exceedance Probability P(L > x) (log)", color=CYAN)
    ax2.tick_params(axis="y", colors=CYAN)
    ax2.grid(True, alpha=0.45)

    l3 = ax2_r.bar(
        xs, vrfs, width=20, color=EMERALD, alpha=0.26, edgecolor=EMERALD, linewidth=1.2,
        label="Equal-Sample VRF vs Crude MC (right)", zorder=2,
    )
    ax2_r.set_yscale("log")
    ax2_r.set_ylim(20, max(vrfs) * 6.0)
    ax2_r.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}x"))
    ax2_r.set_ylabel("Equal-Sample VRF vs Crude MC (log)", color=EMERALD)
    ax2_r.tick_params(axis="y", colors=EMERALD)
    ax2_r.spines["right"].set_color(EMERALD)
    ax2_r.spines["left"].set_color(CYAN)

    for xv, vrf in zip(xs, vrfs):
        y_pos = vrf * 0.78 if xv == 580 else vrf * 1.18
        va = "top" if xv == 580 else "bottom"
        ax2_r.text(
            xv, y_pos, f"{vrf:,.0f}x", ha="center", va=va,
            fontsize=8.3, fontweight="bold", color=EMERALD,
        )

    ax2.set_title("Glasserman-Li Two-Step IS Tail Accuracy & VRF\n(Top-100 US FDIC Banks, K=5 Correlated Factors)", fontsize=11.5, fontweight="bold", pad=10)
    lines = [l1, l2[0], l3]
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper left", fontsize=7.9, framealpha=0.92)

    fig.suptitle(
        "Asymptotic Vasicek Reconciliation & Rare-Event Exponential-Tilting Importance Sampling",
        fontsize=12.4, fontweight="bold", y=0.96, color=TEXT_MAIN,
    )
    fig.savefig(DOCS_DIR / "loss_distribution_is.png", dpi=300)
    plt.close(fig)


def chart_us_banks_euler_rc(emp: dict) -> None:
    top10 = emp["top15_banks_euler_rc"][:10]
    segs = emp["segment_attribution"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=300)
    fig.subplots_adjust(wspace=0.30, top=0.83, bottom=0.14, left=0.17, right=0.96)

    clean_map = {
        "JPMORGAN CHASE BANK NA": "JPMorgan Chase",
        "BANK OF AMERICA NA": "Bank of America",
        "WELLS FARGO BANK NA": "Wells Fargo",
        "CITIBANK NATIONAL ASSN": "Citibank",
        "CAPITAL ONE NATIONAL ASSN": "Capital One",
        "U S BANK NATIONAL ASSN": "U.S. Bank",
        "PNC BANK NATIONAL ASSN": "PNC Bank",
        "TRUIST BANK": "Truist Bank",
        "HUNTINGTON NATIONAL BANK": "Huntington NB",
        "AMERICAN EXPRESS NB": "American Express NB",
    }
    names = [clean_map.get(b["name"], b["name"].title()[:20]) for b in top10]
    ead_sh = [b["ead_share_pct"] for b in top10]
    rc_sh = [b["mc_rc_es999_share_pct"] for b in top10]
    y = np.arange(len(names))
    h = 0.36

    ax1.barh(y - h / 2, ead_sh, height=h, color=SLATE, label="Share of Top-100 Mapped Loan EAD (%)")
    ax1.barh(y + h / 2, rc_sh, height=h, color=AMBER, label="Whole-Bank Share of 99.9% MC Euler ES (%)")
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.0)
    ax1.set_xlabel("Share of Top-100 System Total (%)")
    ax1.set_title("Top-10 US FDIC-Insured Institutions (2026 Q3)\nWhole-Bank Exposure vs 100k-MC Euler ES RC", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="x", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax1.set_xlim(0, max(max(ead_sh), max(rc_sh)) * 1.32)

    for yi, b in zip(y, top10):
        ax1.text(
            b["mc_rc_es999_share_pct"] + 0.35, yi + h / 2,
            f"USD {b['mc_rc_es999_bn']:.1f}B", va="center", ha="left",
            fontsize=7.8, color=AMBER, fontweight="bold",
        )

    scodes = [s["code"] for s in segs]
    s_ead = [s["ead_share_pct"] for s in segs]
    s_rc = [s["mc_rc_es999_share_pct"] for s in segs]
    sx = np.arange(len(scodes))
    sw = 0.34

    ax2.bar(sx - sw / 2, s_ead, width=sw, color=CYAN, alpha=0.85, label="Mapped EAD Share (%)")
    ax2.bar(sx + sw / 2, s_rc, width=sw, color=CORAL, alpha=0.90, label="99.9% MC Euler ES RC Share (%)")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(
        [f"{s['code']}\n(rho={s['rho_empirical']:.2f}\nvs B3={s['rho_basel_cre31']:.2f})" for s in segs],
        fontsize=8.2,
    )
    ax2.set_ylabel("Portfolio Share (%)")
    ax2.set_title("Segment Tail-Risk Attribution & Asset Correlation\n(Fed CHGDEL 1985-2026 Q3; 1991-2026 Q3 Common Window)", fontsize=10.6, fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.5)
    ax2.set_ylim(0, max(max(s_ead), max(s_rc)) * 1.24)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    for i, s in enumerate(segs):
        ax2.text(
            i + sw / 2, s["mc_rc_es999_share_pct"] + 0.9, f"USD {s['mc_rc_es999_bn']:.0f}B",
            ha="center", va="bottom", fontsize=8.2, color=CORAL, fontweight="bold",
        )

    snap = emp["fdic_snapshot"]
    reg = emp["regimes"]["empirical_ttc_multifactor"]
    decomp = emp["granularity_and_multifactor_decomposition"]
    fig.suptitle(
        f"US Top-100 Insured Institutions (2026 Q3 FDIC, USD {snap['top100_mapped_5seg_loans_bn']/1000:.2f}T Mapped Loans) — 100k-MC Euler ES99.9% = USD {reg['mc_es_999_bn']:.1f}B +/- {decomp['mc_5factor_es_999_se_bn']:.1f}B",
        fontsize=11.3, fontweight="bold", y=0.96, color=TEXT_MAIN,
    )
    fig.savefig(DOCS_DIR / "us_banks_euler_rc.png", dpi=300)
    plt.close(fig)


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    bench = json.loads((RESULTS_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    emp = json.loads((RESULTS_DIR / "empirical_results.json").read_text(encoding="utf-8"))
    chart_benchmark_speedup(bench)
    chart_loss_distribution_is(bench, emp)
    chart_us_banks_euler_rc(emp)
    for name in ("benchmark_speedup.png", "loss_distribution_is.png", "us_banks_euler_rc.png"):
        p = DOCS_DIR / name
        print(f"Generated docs/{name}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
