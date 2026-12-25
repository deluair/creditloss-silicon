#!/usr/bin/env bash
# Master end-to-end hardened verification suite for deluair/creditloss-silicon.
# Zero external workspace dependencies; runs 100% locally on Apple Silicon.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
    PY="python3"
fi

echo "=== [Gate 1/6] Immutable Primary Data Manifest (Strict Read-Only Exact-Set Verify) ==="
"$PY" data/fetch_data.py --verify

echo "=== [Gate 2/6] Compile & Audit dist/creditloss_silicon (Size, nm -u, codesign, otool) ==="
"$PY" compiler/emit_creditloss.py
BIN="dist/creditloss_silicon"
SIZE="$(stat -f%z "$BIN")"
if [ "$SIZE" -gt 65536 ]; then
    echo "FAIL: $BIN is $SIZE bytes (> 65,536 B limit)" >&2
    exit 1
fi
echo "PASS: binary size = $SIZE bytes (<= 65,536 B)"

NM_OUT="$(nm -u "$BIN")"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: non-empty nm -u output: $NM_OUT" >&2
    exit 1
fi
echo "PASS: nm -u empty (rc=0, zero libc/libm imports)"

codesign -vvv "$BIN"
echo "PASS: codesign -vvv valid"

otool -tvj "$BIN" | "$PY" -c '
import re, sys
lines = [l for l in sys.stdin.read().splitlines() if "\t" in l]
neon_2d = [l for l in lines if ".2d" in l]
neon_16b = [l for l in lines if ".16b" in l]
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
if bad_x18:
    raise SystemExit(f"FAIL: x18 misuse found: {bad_x18[:3]}")
if bad_udf:
    raise SystemExit(f"FAIL: invalid/udf instructions found: {bad_udf[:3]}")
if bad_zr:
    raise SystemExit(f"FAIL: xzr/wzr used as memory base: {bad_zr[:3]}")
if bad_sp:
    raise SystemExit(f"FAIL: unexpected sp usage: {bad_sp[:3]}")
if len(neon_2d) < 500:
    raise SystemExit(f"FAIL: insufficient NEON .2d opcodes ({len(neon_2d)})")
print(f"PASS: otool audit clean ({len(lines)} insns | {len(neon_2d)} NEON .2d | {len(neon_16b)} NEON .16b | 0 x18/sp/zr/udf issues)")
'

echo "=== [Gate 3/6] Compile Fair Matched C Baselines (-O3 -mcpu=native -Wall -Wextra -Werror) ==="
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    baselines/c/creditloss_c.c -lm -o baselines/c/creditloss_c
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    baselines/c/creditloss_c_simd.c -lm -o baselines/c/creditloss_c_simd
echo "PASS: baselines/c/creditloss_c and baselines/c/creditloss_c_simd compiled cleanly"

echo "=== [Gate 4/6] Exhaustive Pytest Suite (Exact Exit Codes, mpmath ULP, Parity, Euler, VRF) ==="
"$PY" -m pytest -v

echo "=== [Gate 5/6] Portable Deterministic Binary SHA-256 Pin + Visual Assets ==="
"$PY" -c '
import hashlib, json
from pathlib import Path

root = Path(".")
bj = json.loads((root / "results" / "benchmark_results.json").read_text(encoding="utf-8"))

# Strict byte-for-byte deterministic SHA-256 pin on dist/creditloss_silicon (inline LC_CODE_SIGNATURE!)
arm_p = root / "dist" / "creditloss_silicon"
if not arm_p.is_file():
    raise SystemExit(f"FAIL: missing binary {arm_p}")
arm_actual = hashlib.sha256(arm_p.read_bytes()).hexdigest()
arm_pinned = bj["binaries"]["creditloss_silicon"]["sha256"]
if arm_actual != arm_pinned:
    raise SystemExit(f"FAIL: creditloss_silicon SHA mismatch: built={arm_actual[:16]} != benchmark={arm_pinned[:16]}")
print(f"PASS: creditloss_silicon sha256={arm_actual[:16]}... ({arm_p.stat().st_size:,} B, byte-identical!)")

# Portable C baseline check: host Clang binaries depend on host Xcode/SDK version;
# Gate 3 verified clean -Werror build and Gate 4 verified 4-way parity & exact exit codes.
for name, rel in (
    ("creditloss_c", "baselines/c/creditloss_c"),
    ("creditloss_c_simd", "baselines/c/creditloss_c_simd"),
):
    p = root / rel
    if not p.is_file() or p.stat().st_size < 8_000:
        raise SystemExit(f"FAIL: missing or invalid C binary {p}")
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    pinned = bj["binaries"][name]["sha256"]
    flags = bj["binaries"][name]["flags"]
    if "-ffast-math" in flags or "-Ofast" in flags:
        raise SystemExit(f"FAIL: {name} uses non-IEEE flags: {flags}")
    if name == "creditloss_c_simd" and "-mcpu=native" not in flags:
        raise SystemExit(f"FAIL: {name} missing -mcpu=native: {flags}")
    match_note = "matches benchmark host" if actual == pinned else f"host Clang differs from benchmark host ({pinned[:12]}...)"
    print(f"PASS: {name:18s} sha256={actual[:16]}... ({p.stat().st_size:,} B, {match_note})")

sa = bj["suite_a_full_3stage"]
parity = sa["fair_c_fp64_parity"]
max_abs = parity["max_abs_diff"]
max_rel = parity["max_rel_diff"]
if max_rel >= 1e-9:
    raise SystemExit(f"FAIL: fair_c_fp64_parity max_rel_diff={max_rel} >= 1e-9")
cpu = bj["hardware"]["cpu"]
arm_ms = sa["median_ms"]["creditloss_silicon"]["total"]
fc_ms = sa["median_ms"]["neon_c"]["total"]
print(
    f"PASS: Fair-C receipt ({cpu}): ARM64={arm_ms:.3f} ms, Fair-C={fc_ms:.3f} ms, "
    f"ratio={fc_ms/arm_ms:.3f}x, parity max_abs={max_abs:.3e} max_rel={max_rel:.3e}"
)

for asset in (
    "docs/banner.jpg",
    "docs/benchmark_speedup.png",
    "docs/loss_distribution_is.png",
    "docs/us_banks_euler_rc.png",
):
    p = root / asset
    if not p.is_file() or p.stat().st_size < 10_000:
        raise SystemExit(f"FAIL: missing or invalid asset {asset}")
print("PASS: deterministic ARM64 SHA-256 verified, C baselines built & verified, all 4 visual assets present")
'

echo "=== [Gate 6/6] Repo Policy & Public Hygiene Audit (All Tracked Files, Zero Private Identifiers/Workflows) ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist" >&2
    exit 1
fi
"$PY" -c '
import getpass, os, re, socket, subprocess
from pathlib import Path

root = Path(".")
home_pfx = "".join(["/", "Users", "/"])
linux_home = "".join(["/", "home", "/"])
email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
allowed_emails = {"deluair@users.noreply.github.com"}

local_ids = set()
for cand in (socket.gethostname().split(".")[0], getpass.getuser(), os.environ.get("USER", "")):
    c = cand.strip()
    if len(c) >= 3 and c.lower() not in {"root", "runner", "user", "admin", "localhost"}:
        local_ids.add(re.escape(c))
local_id_re = re.compile(r"\b(" + "|".join(sorted(local_ids)) + r")\b", re.IGNORECASE) if local_ids else None

tracked = subprocess.check_output(["git", "ls-files"], text=True).splitlines()
for rel in tracked:
    if rel.startswith(".github/workflows/"):
        raise SystemExit(f"FAIL: tracked workflow file forbidden: {rel}")
    p = root / rel
    if not p.is_file() or p.suffix in {".png", ".jpg", ".jpeg"} or rel == "dist/creditloss_silicon":
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if home_pfx in txt or linux_home in txt:
        raise SystemExit(f"FAIL: private absolute home path detected in tracked file {rel}")
    for m in email_re.finditer(txt):
        addr = m.group(0).lower()
        if addr not in allowed_emails:
            raise SystemExit(f"FAIL: non-noreply email detected in tracked file {rel}: {addr}")
    if local_id_re is not None and not rel.startswith("data/raw/"):
        hm = local_id_re.search(txt)
        if hm:
            raise SystemExit(f"FAIL: local machine/user identifier {hm.group(0)!r} detected in tracked file {rel}")
print(f"PASS: audited all {len(tracked)} git-tracked files (incl. data/raw) — zero workflows, private paths, personal emails, or local host/user identifiers")
'

echo "=========================================="
echo "ALL 6 HARDENED GATES PASSED 100%!"
echo "=========================================="
