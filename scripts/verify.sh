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

echo "=== [Gate 5/6] Pin & Verify All 3 Binary SHA-256 Hashes + Chart Assets ==="
"$PY" -c '
import hashlib, json
from pathlib import Path

root = Path(".")
bj = json.loads((root / "results" / "benchmark_results.json").read_text(encoding="utf-8"))
bins = {
    "creditloss_silicon": root / "dist" / "creditloss_silicon",
    "creditloss_c": root / "baselines" / "c" / "creditloss_c",
    "creditloss_c_simd": root / "baselines" / "c" / "creditloss_c_simd",
}
for name, p in bins.items():
    if not p.is_file():
        raise SystemExit(f"FAIL: missing binary {p}")
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    pinned = bj["binaries"][name]["sha256"]
    if actual != pinned:
        raise SystemExit(f"FAIL: {name} SHA mismatch: built={actual[:16]} != benchmark={pinned[:16]}")
    print(f"PASS: {name:18s} sha256={actual[:16]}... ({p.stat().st_size:,} B)")

for asset in (
    "docs/banner.jpg",
    "docs/benchmark_speedup.png",
    "docs/loss_distribution_is.png",
    "docs/us_banks_euler_rc.png",
):
    p = root / asset
    if not p.is_file() or p.stat().st_size < 10_000:
        raise SystemExit(f"FAIL: missing or invalid asset {asset}")
print("PASS: all 3 binary SHA-256s verified and all 4 visual assets present")
'

echo "=== [Gate 6/6] Repo Policy & Public Hygiene Audit (Zero Private Paths/Emails/Workflows) ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows must not exist" >&2
    exit 1
fi
"$PY" -c '
import re
from pathlib import Path

root = Path(".")
home_pfx = "".join(["/", "Users", "/"])
linux_home = "".join(["/", "home", "/"])
email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
allowed_emails = {"deluair@users.noreply.github.com"}
exts = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".csv"}

for p in root.rglob("*"):
    if not p.is_file() or ".git" in p.parts or ".venv" in p.parts or p.suffix not in exts:
        continue
    if "raw" in p.parts:
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    if home_pfx in txt or linux_home in txt:
        raise SystemExit(f"FAIL: private absolute home path detected in {p}")
    for m in email_re.finditer(txt):
        addr = m.group(0).lower()
        if addr not in allowed_emails:
            raise SystemExit(f"FAIL: non-noreply email detected in {p}: {addr}")
print("PASS: zero .github/workflows, zero private home paths, zero personal emails across all files")
'

echo "=========================================="
echo "ALL 6 HARDENED GATES PASSED 100%!"
echo "=========================================="
