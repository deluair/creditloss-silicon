#!/usr/bin/env python3
"""
Zero-dependency Python-to-AArch64+NEON Mach-O compiler for
deluair/creditloss-silicon.

Emits a standalone ad-hoc codesigned Apple Silicon ARM64 Mach-O binary
(`dist/creditloss_silicon`, <= 65,536 B, zero libc/libm imports, `nm -u`
empty with rc=0, raw Darwin `svc #0x80` syscalls, genuine NEON `.2d` FP64).

Capabilities inside dist/creditloss_silicon:
  Stage 1 (FLAG_VASICEK = 1):
    Exact Analytic Vasicek ASRF benchmark (EL, UL via 64-pt composite
    Gauss-Legendre, VaR_99, VaR_999, ES_99 & ES_999 via 32-pt Gauss-Legendre).
  Stage 2 (FLAG_MC = 2):
    Multi-Factor Gaussian Copula Monte Carlo (8-scenario tiles, 4 permanent
    NEON `.2d` loss accumulators v28..v31, 2x-interleaved Xoshiro256** +
    Estrin Box-Muller `bm_pair_2x`, O(M) Quickselect VaR_99/VaR_999, and
    tail-only Pass-2 replay for exact Euler ES Risk Contributions).
  Stage 3 (FLAG_IS = 4):
    Glasserman-Li (2005) Two-Step Importance Sampling: Macro factor mean shift
    Z ~ N(mu*, I_K) + 4-obligor-interleaved NEON Newton-Raphson conditional
    exponential twisting theta*(Z) + 2-scenario-parallel NEON Xoshiro256**
    Bernoulli sampling + exact Radon-Nikodym likelihood ratio weights W,
    Variance Reduction Factor (VRF), ESS, weighted IS VaR/ES, and exact IS
    Euler Risk Contributions.
  Probe Mode (`CLMP`):
    Direct binary math-probe mode auditing shipped NEON `.2d` kernels:
      0=vec_log (subnormal-safe 2^54 scaling), 1=vec_exp (split-k [-745.13,
      +709.7827]), 2=cos, 3=sin, 4=vec_phi, 5=vec_phi_inv.

Hardened deterministic exit codes:
  0 = success
  1 = bad CLI arguments (expected: creditloss_silicon <in.bin> <out.bin>)
  2 = input open/fstat64/read/private-mmap error
  3 = input == output aliasing detected via fstat64(in_fd) vs fstat64(out_fd)
      BEFORE ftruncate (TOCTOU-free, never truncates input)
  4 = invalid header, unknown magic/version/flags, bad counts, or size mismatch
  5 = non-finite input (NaN or +/-Inf caught via IEEE-754 exponent 0x7FF)
  6 = domain violation OR post-compute non-finite output detected
  7 = output open/fstat64/ftruncate/write/close or scratch mmap error
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_BIN = ROOT / "dist" / "creditloss_silicon"

# Darwin ARM64 syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

O_RDONLY = 0
O_WRONLY_CREAT = 0x201  # O_WRONLY(1) | O_CREAT(0x200) — intentionally NO O_TRUNC!
PROT_RW = 3
MAP_PRIVATE_ANON = 0x1002

# Darwin struct stat64 offsets (sizeof == 144)
STAT_ST_DEV_OFF = 0
STAT_ST_INO_OFF = 8
STAT_ST_SIZE_OFF = 96

# Binary protocol constants
MAGIC_IN = 0x314D4C43     # "CLM1"
MAGIC_OUT = 0x4F4D4C43    # "CLMO"
MAGIC_PROBE = 0x504D4C43  # "CLMP"
VERSION = 1

MAX_OBLIGORS = 100_000
MAX_FACTORS = 8
MAX_MC = 2_000_000
MAX_IS = 2_000_000
MAX_PROBE = 1_000_000

GOLDEN_GAMMA = 0x9E3779B97F4A7C15
STAGE_TAG_IS = 0xD1B54A32D192ED03
SM_MUL1 = 0xBF58476D1CE4E5B9
SM_MUL2 = 0x94D049BB133111EB

SP = 31
XZR = 31

COND_MAP = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7, "hi": 0x8, "ls": 0x9,
    "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE,
}

# Main stack frame (4096 bytes, 16-byte aligned, pointed to by x29)
FRAME_SIZE = 4096

# Scalar metadata slots (0..255)
F_IN_PATH = 0
F_OUT_PATH = 8
F_IN_FD = 16
F_OUT_FD = 24
F_IN_BUF = 32
F_IN_SIZE = 40
F_OUT_BUF = 48
F_OUT_SIZE = 56
F_SCR_BUF = 64
F_SCR_SIZE = 72
F_FLAGS = 80
F_N = 88
F_K = 96
F_N_MC = 104
F_N_IS = 112
F_SEED = 120
F_NPAD = 128
F_FREQ = 136
F_T_TOT0 = 144
F_T_S1_0 = 152
F_T_S1_1 = 160
F_T_S2_0 = 168
F_T_S2_1 = 176
F_T_S3_0 = 184
F_T_S3_1 = 192
F_T_TOT1 = 200
F_A99 = 208
F_A999 = 216
F_XTHRESH = 224
F_TOT_EAD = 232
F_TOT_CAP = 240
F_CMAX = 248

# Derived scratch pointers (256..383)
F_C_PTR = 256
F_SR_PTR = 264
F_B_PTR = 272
F_DB_PTR = 280
F_SRB_PTR = 288
F_AT_PTR = 296
F_LRAW_PTR = 304
F_LWRK_PTR = 312
F_PC0_PTR = 320
F_QC0_PTR = 328
F_QC1_PTR = 336
F_DEF0_PTR = 344
F_DEF1_PTR = 352
F_PAIRS_PTR = 360
F_VASEL_I = 368
F_VASV999_I = 376
F_VASES999_I = 384
F_MCRC99_I = 392
F_MCRC999_I = 400
F_ISRC_I = 408

# Accumulators & misc slots (416..575)
F_VAS_EL = 416
F_VAS_UL = 424
F_VAS_V99 = 432
F_VAS_V999 = 440
F_VAS_E99 = 448
F_VAS_E999 = 456
F_MC_EL = 464
F_MC_UL = 472
F_MC_V99 = 480
F_MC_V999 = 488
F_MC_E99 = 496
F_MC_E999 = 504
F_MC_PX = 512
F_MC_SEX = 520
F_MC_ESX = 528
F_IS_PX = 536
F_IS_SEX = 544
F_IS_ESX = 552
F_IS_VRF = 560
F_IS_ESS = 568
F_IS_MTH = 576
F_IS_HIT = 584
F_IS_V99 = 592
F_IS_V999 = 600
F_IS_E99 = 608
F_IS_E999 = 616
F_MC_RC99_SUM = 624
F_MC_RC999_SUM = 632
F_IS_RC_SUM = 640
F_HALF_MU2 = 648
F_THETA_MAX = 656
F_Z99 = 664
F_Z999 = 672
F_TMP0 = 680
F_TMP1 = 688
F_TMP2 = 696
F_TMP3 = 704
F_TMP4 = 712
F_TMP5 = 720
F_TMP6 = 728
F_TMP7 = 736

# Stat structs & fixed arrays (768..4095)
F_ST_IN = 768       # 144 B (768..911)
F_ST_OUT = 928      # 144 B (928..1071)
F_IS_MU = 1088      # 64 B  (8 doubles)
F_MC_XO = 1152      # 256 B (4 x Xoshiro2d = 4 x 64 B)
F_MC_Z = 1408       # 512 B (8 factors x 4 pipes x 16 B)
F_ZQ99 = 1920       # 256 B (32 doubles)
F_WQ99 = 2176       # 256 B (32 doubles)
F_ZQ999 = 2432      # 256 B (32 doubles)
F_WQ999 = 2688      # 256 B (32 doubles)
F_IS_Z0 = 2944      # 64 B  (8 doubles, lane 0)
F_IS_Z1 = 3008      # 64 B  (8 doubles, lane 1)
F_IS_TH0 = 3072     # 8 B
F_IS_TH1 = 3080     # 8 B
F_IS_PSI0 = 3088    # 8 B
F_IS_PSI1 = 3096    # 8 B
F_IS_LWZ0 = 3104    # 8 B
F_IS_LWZ1 = 3112    # 8 B
F_QS_STK = 3136     # 768 B (48 pairs of (lo, hi) for iterative sort/quickselect)

GL32_POS_X = [
    0.048307665687738316235, 0.144471961582796493485,
    0.239287362252137074545, 0.331868602282127649780,
    0.421351276130635345364, 0.506899908932229390024,
    0.587715757240762329041, 0.663044266930215200975,
    0.732182118740289680387, 0.794483795967942406963,
    0.849367613732569970134, 0.896321155766052123965,
    0.934906075937739689171, 0.964762255587506430774,
    0.985611511545268335400, 0.997263861849481563545,
]
GL32_POS_W = [
    0.096540088514727800565, 0.095638720079274859419,
    0.093844399080804565639, 0.091173878695763884713,
    0.087652093004403811143, 0.083311924226946755222,
    0.078193895787070306472, 0.072345794108848506225,
    0.065822222776361846838, 0.058684093478535547145,
    0.050998059262376176196, 0.042835898022226680657,
    0.034273862913021433103, 0.025392065309262059456,
    0.016274394730905670605, 0.007018610009470096600,
]


def _chk_gpr(r: int, allow_31: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden Darwin platform register x18!")
    if not (0 <= r <= (31 if allow_31 else 30)):
        raise ValueError(f"Invalid GPR {r} (allow_31={allow_31})")
    return r


def _chk_vec(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid NEON register v{v}")
    return v


class AArch64Asm:
    """Strict AArch64+NEON assembler with label fixups & 16B-aligned const pool."""

    def __init__(self) -> None:
        self.insns: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []
        self.const_entries: list[tuple[str, bytes]] = []
        self.const_offsets: dict[str, int] = {}
        self._uid = 0

    def uid(self, pfx: str) -> str:
        self._uid += 1
        return f"{pfx}_{self._uid}"

    def pc(self) -> int:
        return len(self.insns) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label {name}")
        self.labels[name] = self.pc()

    def emit(self, word: int) -> None:
        self.insns.append(word & 0xFFFFFFFF)

    def add_const_f64(self, name: str, val: float) -> int:
        if name in self.const_offsets:
            return self.const_offsets[name]
        off = len(self.const_entries) * 16
        self.const_entries.append((name, struct.pack("<dd", val, val)))
        self.const_offsets[name] = off
        return off

    def add_const_u64(self, name: str, val: int) -> int:
        if name in self.const_offsets:
            return self.const_offsets[name]
        off = len(self.const_entries) * 16
        v = val & 0xFFFFFFFFFFFFFFFF
        self.const_entries.append((name, struct.pack("<QQ", v, v)))
        self.const_offsets[name] = off
        return off

    def add_const_pair_f64(self, name: str, v0: float, v1: float) -> int:
        if name in self.const_offsets:
            return self.const_offsets[name]
        off = len(self.const_entries) * 16
        self.const_entries.append((name, struct.pack("<dd", v0, v1)))
        self.const_offsets[name] = off
        return off

    def const_bytes(self) -> bytes:
        return b"".join(raw for _, raw in self.const_entries)

    # --- GPR / Control Flow ---
    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xD2800000 | ((shift // 16) << 21) | (imm16 << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xF2800000 | ((shift // 16) << 21) | (imm16 << 5) | rd)

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        _chk_gpr(rd)
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0x92800000 | ((shift // 16) << 21) | (imm16 << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        _chk_gpr(rd)
        v = val & 0xFFFFFFFFFFFFFFFF
        if v == 0xFFFFFFFFFFFFFFFF:
            self.movn(rd, 0, 0)
            return
        first = True
        for sh in (0, 16, 32, 48):
            chunk = (v >> sh) & 0xFFFF
            if chunk != 0 or (sh == 48 and first):
                if first:
                    self.movz(rd, chunk, sh)
                    first = False
                else:
                    self.movk(rd, chunk, sh)

    def mov_reg(self, rd: int, rm: int) -> None:
        _chk_gpr(rd)
        _chk_gpr(rm, allow_31=True)
        self.emit(0xAA0003E0 | (rm << 16) | rd)

    def mov_sp(self, rd: int, rn: int) -> None:
        """ADD Xd/SP, Xn/SP, #0 (explicit SP move)."""
        _chk_gpr(rd, allow_31=True)
        _chk_gpr(rn, allow_31=True)
        self.emit(0x91000000 | (rn << 5) | rd)

    def add_imm(self, rd: int, rn: int, imm12: int, allow_sp: bool = False) -> None:
        _chk_gpr(rd, allow_31=allow_sp)
        _chk_gpr(rn, allow_31=allow_sp)
        if 0 <= imm12 <= 0xFFF:
            self.emit(0x91000000 | (imm12 << 10) | (rn << 5) | rd)
        elif (imm12 & 0xFFF) == 0 and (imm12 >> 12) <= 0xFFF:
            self.emit(0x91400000 | ((imm12 >> 12) << 10) | (rn << 5) | rd)
        else:
            raise ValueError(f"add_imm out of range: {imm12}")

    def sub_imm(self, rd: int, rn: int, imm12: int, allow_sp: bool = False) -> None:
        _chk_gpr(rd, allow_31=allow_sp)
        _chk_gpr(rn, allow_31=allow_sp)
        if 0 <= imm12 <= 0xFFF:
            self.emit(0xD1000000 | (imm12 << 10) | (rn << 5) | rd)
        elif (imm12 & 0xFFF) == 0 and (imm12 >> 12) <= 0xFFF:
            self.emit(0xD1400000 | ((imm12 >> 12) << 10) | (rn << 5) | rd)
        else:
            raise ValueError(f"sub_imm out of range: {imm12}")

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        _chk_gpr(rd); _chk_gpr(rn); _chk_gpr(rm)
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        _chk_gpr(rd); _chk_gpr(rn); _chk_gpr(rm)
        assert 0 <= lsl <= 63
        self.emit(0xCB000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def mul(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0x9B007C00 | (rm << 16) | (rn << 5) | rd)

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        _chk_gpr(rd); _chk_gpr(rn); _chk_gpr(rm); _chk_gpr(ra)
        self.emit(0x9B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0x9AC00800 | (rm << 16) | (rn << 5) | rd)

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0x8A000000 | (rm << 16) | (rn << 5) | rd)

    def orr_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0xAA000000 | (rm << 16) | (rn << 5) | rd)

    def eor_reg(self, rd: int, rn: int, rm: int) -> None:
        _chk_gpr(rd); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0xCA000000 | (rm << 16) | (rn << 5) | rd)

    def lsl_imm(self, rd: int, rn: int, sh: int) -> None:
        _chk_gpr(rd); _chk_gpr(rn)
        assert 1 <= sh <= 63
        self.emit(0xD3400000 | (1 << 22) | (((-sh) & 63) << 16) | ((63 - sh) << 10) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, sh: int) -> None:
        _chk_gpr(rd); _chk_gpr(rn)
        assert 1 <= sh <= 63
        self.emit(0xD340FC00 | (1 << 22) | (sh << 16) | (rn << 5) | rd)

    def cmp_imm(self, rn: int, imm12: int) -> None:
        _chk_gpr(rn)
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF100001F | (imm12 << 10) | (rn << 5))

    def cmp_reg(self, rn: int, rm: int) -> None:
        _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0xEB00001F | (rm << 16) | (rn << 5))

    def cmp_w_reg(self, rn: int, rm: int) -> None:
        _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0x6B00001F | (rm << 16) | (rn << 5))

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | (imm16 << 5))

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntvct(self, rd: int) -> None:
        _chk_gpr(rd)
        self.emit(0xD53BE040 | rd)

    def mrs_cntfrq(self, rd: int) -> None:
        _chk_gpr(rd)
        self.emit(0xD53BE000 | rd)

    def b(self, lbl: str) -> None:
        self.fixups.append((len(self.insns), "b", lbl))
        self.emit(0x14000000)

    def bl(self, lbl: str) -> None:
        self.fixups.append((len(self.insns), "bl", lbl))
        self.emit(0x94000000)

    def b_cond(self, cond: str, lbl: str) -> None:
        self.fixups.append((len(self.insns), "b_cond", lbl))
        self.emit(0x54000000 | COND_MAP[cond])

    def cbz(self, rt: int, lbl: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), "cbz", lbl))
        self.emit(0xB4000000 | rt)

    def cbnz(self, rt: int, lbl: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), "cbnz", lbl))
        self.emit(0xB5000000 | rt)

    def tbz(self, rt: int, bit: int, lbl: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), "tbz", lbl))
        self.emit(0x36000000 | (((bit >> 5) & 1) << 31) | ((bit & 0x1F) << 19) | rt)

    def tbnz(self, rt: int, bit: int, lbl: str) -> None:
        _chk_gpr(rt)
        self.fixups.append((len(self.insns), "tbnz", lbl))
        self.emit(0x37000000 | (((bit >> 5) & 1) << 31) | ((bit & 0x1F) << 19) | rt)

    def adr(self, rd: int, lbl: str) -> None:
        _chk_gpr(rd)
        self.fixups.append((len(self.insns), "adr", lbl))
        self.emit(0x10000000 | rd)

    # --- Memory ---
    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt); _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True); _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt); _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) <= 0xFFF
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        _chk_gpr(rt, allow_31=True); _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 4 == 0 and (off // 4) <= 0xFFF
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldr_x_reg(self, rt: int, rn: int, rm: int) -> None:
        _chk_gpr(rt); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0xF8606800 | (rm << 16) | (rn << 5) | rt)

    def ldrb_reg(self, rt: int, rn: int, rm: int) -> None:
        _chk_gpr(rt); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0x38606800 | (rm << 16) | (rn << 5) | rt)

    def strb_reg(self, rt: int, rn: int, rm: int) -> None:
        _chk_gpr(rt, allow_31=True); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0x38206800 | (rm << 16) | (rn << 5) | rt)

    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt); _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt); _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 8 == 0 and (off // 8) <= 0xFFF
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldr_d_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0xFC606800 | (rm << 16) | (rn << 5) | vt)

    def str_d_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0xFC206800 | (rm << 16) | (rn << 5) | vt)

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt); _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) <= 0xFFF
        self.emit(0x3DC00000 | ((off // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        _chk_vec(vt); _chk_gpr(rn, allow_31=True)
        assert off >= 0 and off % 16 == 0 and (off // 16) <= 0xFFF
        self.emit(0x3D800000 | ((off // 16) << 10) | (rn << 5) | vt)

    def ldr_q_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0x3CE06800 | (rm << 16) | (rn << 5) | vt)

    def str_q_reg(self, vt: int, rn: int, rm: int) -> None:
        _chk_vec(vt); _chk_gpr(rn); _chk_gpr(rm)
        self.emit(0x3CA06800 | (rm << 16) | (rn << 5) | vt)

    def ldp_q(self, vt: int, vt2: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_vec(vt); _chk_vec(vt2); _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 16 == 0 and -1024 <= imm_bytes <= 1008
        self.emit(0xAD400000 | (((imm_bytes // 16) & 0x7F) << 15) | (vt2 << 10) | (rn << 5) | vt)

    def stp_q(self, vt: int, vt2: int, rn: int, imm_bytes: int = 0) -> None:
        _chk_vec(vt); _chk_vec(vt2); _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 16 == 0 and -1024 <= imm_bytes <= 1008
        self.emit(0xAD000000 | (((imm_bytes // 16) & 0x7F) << 15) | (vt2 << 10) | (rn << 5) | vt)

    def ldp_q_post(self, vt: int, vt2: int, rn: int, imm_bytes: int) -> None:
        _chk_vec(vt); _chk_vec(vt2); _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 16 == 0 and -1024 <= imm_bytes <= 1008
        self.emit(0xACC00000 | (((imm_bytes // 16) & 0x7F) << 15) | (vt2 << 10) | (rn << 5) | vt)

    def stp_q_post(self, vt: int, vt2: int, rn: int, imm_bytes: int) -> None:
        _chk_vec(vt); _chk_vec(vt2); _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 16 == 0 and -1024 <= imm_bytes <= 1008
        self.emit(0xAC800000 | (((imm_bytes // 16) & 0x7F) << 15) | (vt2 << 10) | (rn << 5) | vt)

    def ld1r_2d(self, vt: int, rn: int) -> None:
        _chk_vec(vt); _chk_gpr(rn)
        self.emit(0x4D40CC00 | (rn << 5) | vt)

    def stp_x_pre(self, rt: int, rt2: int, rn: int, imm_bytes: int) -> None:
        _chk_gpr(rt); _chk_gpr(rt2); _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 8 == 0 and -512 <= imm_bytes <= 504
        self.emit(0xA9800000 | (((imm_bytes // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt)

    def ldp_x_post(self, rt: int, rt2: int, rn: int, imm_bytes: int) -> None:
        _chk_gpr(rt); _chk_gpr(rt2); _chk_gpr(rn, allow_31=True)
        assert imm_bytes % 8 == 0 and -512 <= imm_bytes <= 504
        self.emit(0xA8C00000 | (((imm_bytes // 8) & 0x7F) << 15) | (rt2 << 10) | (rn << 5) | rt)

    # --- Scalar FP64 ---
    def fcmp_d(self, vn: int, vm: int) -> None:
        _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E602000 | (vm << 16) | (vn << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        _chk_vec(vn)
        self.emit(0x1E602008 | (vn << 5))

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E602800 | (vm << 16) | (vn << 5) | vd)

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E603800 | (vm << 16) | (vn << 5) | vd)

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E600800 | (vm << 16) | (vn << 5) | vd)

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E601800 | (vm << 16) | (vn << 5) | vd)

    def fsqrt_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E61C000 | (vn << 5) | vd)

    def fabs_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E60C000 | (vn << 5) | vd)

    def fneg_d(self, vd: int, vn: int) -> None:
        _chk_vec(vd); _chk_vec(vn)
        self.emit(0x1E614000 | (vn << 5) | vd)

    def fmax_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E604800 | (vm << 16) | (vn << 5) | vd)

    def fmin_d(self, vd: int, vn: int, vm: int) -> None:
        _chk_vec(vd); _chk_vec(vn); _chk_vec(vm)
        self.emit(0x1E605800 | (vm << 16) | (vn << 5) | vd)

    def fmov_x_d(self, rd: int, vn: int) -> None:
        _chk_gpr(rd); _chk_vec(vn)
        self.emit(0x9E660000 | (vn << 5) | rd)

    def fmov_d_x(self, vd: int, rn: int) -> None:
        _chk_vec(vd); _chk_gpr(rn, allow_31=True)
        self.emit(0x9E670000 | (rn << 5) | vd)

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        _chk_vec(vd); _chk_gpr(rn)
        self.emit(0x9E630000 | (rn << 5) | vd)

    def fcvtzu_x_d(self, rd: int, vn: int) -> None:
        _chk_gpr(rd); _chk_vec(vn)
        self.emit(0x9E790000 | (vn << 5) | rd)

    # --- NEON .2d Vector FP64 & 64-bit Integer SIMD ---
    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0CC00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE1F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fabs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0F800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def frintn_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E618800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def frintz_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE19800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcvtzs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE1B800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4E61D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmge_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60E400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def fcmge_zero_2d(self, vd: int, vn: int) -> None:
        self.emit(0x6EE0C800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def cmtst_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def shl_2d(self, vd: int, vn: int, sh: int) -> None:
        assert 1 <= sh <= 63
        self.emit(0x4F005400 | ((64 + sh) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ushr_2d(self, vd: int, vn: int, sh: int) -> None:
        assert 1 <= sh <= 63
        self.emit(0x6F000400 | ((128 - sh) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def sshr_2d(self, vd: int, vn: int, sh: int) -> None:
        assert 1 <= sh <= 63
        self.emit(0x4F000400 | ((128 - sh) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def orr_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EA01C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def mov_16b(self, vd: int, vn: int) -> None:
        self.orr_16b(vd, vn, vn)

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E601C00 | (_chk_vec(vm) << 16) | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def dup_2d_elem0(self, vd: int, vn: int) -> None:
        self.emit(0x4E080400 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ins_d(self, vd: int, idx: int, rn: int) -> None:
        assert idx in (0, 1)
        _chk_gpr(rn)
        self.emit((0x4E081C00 if idx == 0 else 0x4E181C00) | (rn << 5) | _chk_vec(vd))

    def umov_x(self, rd: int, vn: int, idx: int) -> None:
        assert idx in (0, 1)
        _chk_gpr(rd)
        self.emit((0x4E083C00 if idx == 0 else 0x4E183C00) | (_chk_vec(vn) << 5) | rd)

    def faddp_d(self, vd: int, vn: int) -> None:
        self.emit(0x7E70D800 | (_chk_vec(vn) << 5) | _chk_vec(vd))

    def ldr_const(self, vt: int, name: str) -> None:
        self.ldr_q(vt, 28, self.const_offsets[name])

    def ldr_const_d(self, vt: int, name: str) -> None:
        self.ldr_d(vt, 28, self.const_offsets[name])

    def resolve(self, extra_labels: dict[str, int] | None = None) -> bytes:
        all_labels = dict(self.labels)
        if extra_labels:
            all_labels.update(extra_labels)
        out = list(self.insns)
        for idx, kind, lbl in self.fixups:
            if lbl not in all_labels:
                raise KeyError(f"Unresolved label: {lbl}")
            delta = all_labels[lbl] - idx * 4
            if kind in ("b", "bl"):
                assert delta % 4 == 0
                out[idx] |= (delta // 4) & 0x03FFFFFF
            elif kind in ("b_cond", "cbz", "cbnz"):
                assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20), f"Branch range {lbl}: {delta}"
                out[idx] |= ((delta // 4) & 0x7FFFF) << 5
            elif kind in ("tbz", "tbnz"):
                assert delta % 4 == 0 and -(1 << 15) <= delta < (1 << 15), f"TBZ range {lbl}: {delta}"
                out[idx] |= ((delta // 4) & 0x3FFF) << 5
            elif kind == "adr":
                assert -(1 << 20) <= delta < (1 << 20)
                out[idx] |= ((delta & 0x3) << 29) | (((delta >> 2) & 0x7FFFF) << 5)
            else:
                raise ValueError(f"Unknown fixup {kind}")
        return struct.pack(f"<{len(out)}I", *out)


def register_constants(a: AArch64Asm) -> None:
    """Register all 16-byte splatted constants in __const (indexed by x28)."""
    a.add_const_f64("ZERO", 0.0)
    a.add_const_f64("HALF", 0.5)
    a.add_const_f64("ONE", 1.0)
    a.add_const_f64("TWO", 2.0)
    a.add_const_f64("NEG_HALF", -0.5)
    a.add_const_f64("NEG_TWO", -2.0)
    a.add_const_f64("SIXTEEN", 16.0)
    a.add_const_f64("INV_SIXTEEN", 0.0625)
    a.add_const_f64("HALF_W", 4.25)
    a.add_const_f64("NEG_HALF_W", -4.25)
    a.add_const_f64("FIFTY", 50.0)
    a.add_const_f64("TWELVE", 12.0)
    a.add_const_f64("EPS_1E12", 1e-12)
    a.add_const_f64("ONE_M_1E12", 1.0 - 1e-12)
    a.add_const_f64("EPS_1E10", 1e-10)
    a.add_const_f64("EPS_1E30", 1e-30)
    a.add_const_f64("EPS_1E300", 1e-300)
    a.add_const_f64("A99_MAX", 0.99999)
    a.add_const_f64("A999_MAX", 0.999999)

    # Subnormal-safe log & split-k exp constants
    a.add_const_f64("DBL_MIN", sys.float_info.min)
    a.add_const_f64("TWO_54", float(1 << 54))
    a.add_const_u64("U64_54", 54)
    a.add_const_u64("U64_1023", 1023)
    a.add_const_u64("U64_MANT_MASK", 0x000FFFFFFFFFFFFF)
    a.add_const_u64("U64_ONE_BITS", 0x3FF0000000000000)
    a.add_const_u64("U64_SIGN_BIT", 0x8000000000000000)
    a.add_const_u64("U64_ONE", 1)
    a.add_const_u64("U64_TWO", 2)

    a.add_const_f64("LN2_HI", 0.693147180369123816490)
    a.add_const_f64("LN2_LO", 1.90821492927058770002e-10)
    a.add_const_f64("INV_LN2", 1.44269504088896340736)
    a.add_const_f64("EXP_MIN", -745.1332191019412)
    a.add_const_f64("EXP_MAX_PROBE", 709.782712893384)
    a.add_const_f64("TRIG_MAX_PROBE", 524288.0)  # 2^19 Cody-Waite exact range guard
    a.add_const_f64("SQRT2", math.sqrt(2.0))

    # Estrin exp coefficients 1/k!
    for d in range(2, 14):
        a.add_const_f64(f"EXP_C{d}", 1.0 / math.factorial(d))

    # Estrin log odd coefficients 1/(2k+1)
    for denom in (3, 5, 7, 9, 11, 13, 15, 17, 19):
        a.add_const_f64(f"LOG_C{denom}", 1.0 / denom)

    # Sincos Cody-Waite & Estrin coefficients
    a.add_const_f64("TWO_PI", 2.0 * math.pi)
    a.add_const_f64("INV_PI_2", 2.0 / math.pi)
    a.add_const_f64("PIO2_HI", 1.5707963267341256)
    a.add_const_f64("PIO2_LO", 6.077100506303966e-11)
    a.add_const_f64("PIO2_LO2", 2.0222662487959506e-21)
    a.add_const_f64("SIN_C1", -1.0 / 6.0)
    a.add_const_f64("SIN_C2", 1.0 / 120.0)
    a.add_const_f64("SIN_C3", -1.0 / 5040.0)
    a.add_const_f64("SIN_C4", 1.0 / 362880.0)
    a.add_const_f64("SIN_C5", -1.0 / 39916800.0)
    a.add_const_f64("SIN_C6", 1.0 / 6227020800.0)
    a.add_const_f64("SIN_C7", -1.0 / 1307674368000.0)
    a.add_const_f64("COS_C1", -0.5)
    a.add_const_f64("COS_C2", 1.0 / 24.0)
    a.add_const_f64("COS_C3", -1.0 / 720.0)
    a.add_const_f64("COS_C4", 1.0 / 40320.0)
    a.add_const_f64("COS_C5", -1.0 / 3628800.0)
    a.add_const_f64("COS_C6", 1.0 / 479001600.0)
    a.add_const_f64("COS_C7", -1.0 / 87178291200.0)
    a.add_const_f64("COS_C8", 1.0 / 20922789888000.0)

    # Cody (1969) erfc / Phi & Acklam Phi^-1 constants
    a.add_const_f64("INV_SQRT2", 0.70710678118654752440)
    a.add_const_f64("INV_SQRTPI", 0.56418958354775628695)
    a.add_const_f64("INV_SQRT2PI", 0.39894228040143267794)
    a.add_const_f64("SQRT2PI", math.sqrt(2.0 * math.pi))
    a.add_const_f64("CODY_T1", 0.46875)
    a.add_const_f64("CODY_T2", 4.0)
    a.add_const_f64("CODY_MAX", 27.2)

    p1 = [3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
          3.20937758913846947e03, 1.85777706184603153e-01]
    q1 = [2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03,
          2.84423683343917062e03]
    for i, v in enumerate(p1):
        a.add_const_f64(f"P1_{i}", v)
    for i, v in enumerate(q1):
        a.add_const_f64(f"Q1_{i}", v)

    p2 = [5.64188496988670089e-01, 8.88314979438837594e00, 6.61191906371416295e01,
          2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
          2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-08]
    q2 = [1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
          1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
          3.43936767414372164e03, 1.23033935480374942e03]
    for i, v in enumerate(p2):
        a.add_const_f64(f"P2_{i}", v)
    for i, v in enumerate(q2):
        a.add_const_f64(f"Q2_{i}", v)

    p3 = [3.05326634961232344e-01, 3.60344899949804439e-01, 1.25781726111229246e-01,
          1.60837851487422766e-02, 6.58749161529837803e-04, 1.63153871373020978e-02]
    q3 = [2.56852019228982242e00, 1.87295284992346047e00, 5.27905102951428412e-01,
          6.05183413124413191e-02, 2.33520497626869185e-03]
    for i, v in enumerate(p3):
        a.add_const_f64(f"P3_{i}", v)
    for i, v in enumerate(q3):
        a.add_const_f64(f"Q3_{i}", v)

    a.add_const_f64("ACK_PLO", 0.02425)
    a.add_const_f64("PHI_CENTRAL_LIM", 0.25)
    a.add_const_f64("PHI_MID_LO", 0.15)
    a.add_const_f64("PHI_MID_CTR", 0.1875)  # 3/16 exact binary (Sterbenz-exact on [0.15, 0.25]!)
    # Degree-14 Chebyshev central polynomial for Phi^-1(0.5 + q) / q on u = q^2 in [0, 0.0625]
    # Achieves <= 2 ULP across [0.25, 0.75] with zero erfc/1-erf cancellation (1 ULP at p=0.50002!)
    phi_c = [
        2.5066282746310007, 2.6249349909537325, 5.772533538616466,
        15.667608961064932, 47.035788024239125, 149.82971696746384,
        496.2812436559208, 1689.365442529294, 5896.948624399793,
        19996.401498612726, 91673.99024987723, -17328.722770964832,
        4139273.3999760225, -18302245.349825058, 91138036.03140059,
    ]
    for i, v in enumerate(phi_c):
        a.add_const_f64(f"PHI_C{i}", v)
    # [6/6] Sterbenz-exact rational P(t)/Q(t) in t = pm - 0.1875 for pm in [0.15, 0.25) -> <= 2 ULP!
    phi_mp = [
        -0.8871465590188761, -6.876030980440683, -1.7094616632190627,
        76.86639519578026, 112.86513892553911, -55.81613964343198,
        -56.88112753197714,
    ]
    phi_mq = [
        1.0, 11.938621802570005, 45.02297209127762, 44.31049773292531,
        -49.37359505315269, -57.99839943837472, 8.243916326333903,
    ]
    for i, v in enumerate(phi_mp):
        a.add_const_f64(f"PHI_MP{i}", v)
    for i, v in enumerate(phi_mq):
        a.add_const_f64(f"PHI_MQ{i}", v)
    ack_a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    ack_b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01]
    ack_c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    ack_d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00]
    for i, v in enumerate(ack_a):
        a.add_const_f64(f"ACK_A{i}", v)
    for i, v in enumerate(ack_b):
        a.add_const_f64(f"ACK_B{i}", v)
    for i, v in enumerate(ack_c):
        a.add_const_f64(f"ACK_C{i}", v)
    for i, v in enumerate(ack_d):
        a.add_const_f64(f"ACK_D{i}", v)

    # 16 positive (x, w) pairs for 32-pt Gauss-Legendre stored contiguously (256 B)
    for q in range(16):
        a.add_const_pair_f64(f"GL32_{q}", GL32_POS_X[q], GL32_POS_W[q])


# ============================================================================
# Vectorized NEON FP64 Math Subroutines (Estrin, Subnormal-Safe, Split-k)
# ============================================================================

def emit_vec_log(a: AArch64Asm) -> None:
    """
    vec_log(v0.2d = x > 0) -> v0.2d = ln(x).
    Branchless 2^54 subnormal scaling (exact down to 5e-324!) + Estrin deg-19.
    Leaf: clobbers ONLY v0..v11, preserves v12..v31 and all GPRs.
    """
    a.label("vec_log")
    # Branchless subnormal handling: mask = (DBL_MIN > x)
    a.ldr_const(1, "DBL_MIN")
    a.fcmgt_2d(2, 1, 0)         # v2 = sub_mask (all-1s if x < DBL_MIN)
    a.ldr_const(3, "TWO_54")
    a.fmul_2d(4, 0, 3)          # v4 = x * 2^54
    a.mov_16b(3, 2)
    a.bsl_16b(3, 4, 0)          # v3 = x_adj (normal!)

    # Unbiased exponent e = (bits >> 52) - 1023 - (54 & sub_mask)
    a.ushr_2d(1, 3, 52)
    a.ldr_const(4, "U64_1023")
    a.sub_2d(1, 1, 4)
    a.ldr_const(4, "U64_54")
    a.and_16b(4, 4, 2)
    a.sub_2d(1, 1, 4)           # v1 = e (int64)

    # Mantissa m in [1, 2)
    a.ldr_const(4, "U64_MANT_MASK")
    a.ldr_const(5, "U64_ONE_BITS")
    a.and_16b(2, 3, 4)
    a.orr_16b(2, 2, 5)          # v2 = m

    # If m >= sqrt(2): m *= 0.5, e += 1
    a.ldr_const(4, "SQRT2")
    a.fcmge_2d(5, 2, 4)         # v5 = mask (-1 if m >= sqrt(2))
    a.ldr_const(6, "HALF")
    a.fmul_2d(6, 2, 6)
    a.mov_16b(3, 5)
    a.bsl_16b(3, 6, 2)          # v3 = m in [sqrt(2)/2, sqrt(2))
    a.sub_2d(1, 1, 5)           # v1 = e (int64)

    # u = (m - 1)/(m + 1), u2 = u*u, u4 = u2*u2, u8 = u4*u4
    a.ldr_const(4, "ONE")
    a.fsub_2d(5, 3, 4)
    a.fadd_2d(6, 3, 4)
    a.fdiv_2d(2, 5, 6)          # v2 = u
    a.fmul_2d(3, 2, 2)          # v3 = u2
    a.fmul_2d(10, 3, 3)         # v10 = u4
    a.fmul_2d(11, 10, 10)       # v11 = u8

    # Estrin degree-19 odd polynomial separated as 2*u + (2*u*u2) * (1/3 + u2/5 + ... + u16/19)
    # Eliminates 1 + u2/3 rounding loss -> <= 2 ULP everywhere!
    a.ldr_const(4, "LOG_C3")
    a.ldr_const(5, "LOG_C5")
    a.fmla_2d(4, 5, 3)          # v4 = p01 = 1/3 + u2/5
    a.ldr_const(5, "LOG_C7")
    a.ldr_const(6, "LOG_C9")
    a.fmla_2d(5, 6, 3)          # v5 = p23 = 1/7 + u2/9
    a.ldr_const(6, "LOG_C11")
    a.ldr_const(7, "LOG_C13")
    a.fmla_2d(6, 7, 3)          # v6 = p45 = 1/11 + u2/13
    a.ldr_const(7, "LOG_C15")
    a.ldr_const(8, "LOG_C17")
    a.fmla_2d(7, 8, 3)          # v7 = p67 = 1/15 + u2/17
    a.ldr_const(8, "LOG_C19")   # v8 = 1/19

    a.fmla_2d(4, 5, 10)         # v4 = q0 = p01 + u4*p23
    a.fmla_2d(6, 7, 10)         # v6 = q1 = p45 + u4*p67
    a.fmla_2d(6, 8, 11)         # v6 = q2 = q1 + u8*(1/19)
    a.fmla_2d(4, 6, 11)         # v4 = poly_tail = q0 + u8*q2

    a.ldr_const(5, "TWO")
    a.fmul_2d(0, 2, 5)          # v0 = t = 2*u
    a.fmul_2d(2, 0, 3)          # v2 = t * u2
    a.fmla_2d(0, 2, 4)          # v0 = 2*u + (2*u*u2)*poly_tail
    a.scvtf_2d(1, 1)            # v1 = float(e)
    a.ldr_const(6, "LN2_LO")
    a.ldr_const(7, "LN2_HI")
    a.fmla_2d(0, 1, 6)
    a.fmla_2d(0, 1, 7)
    a.ret()


def emit_vec_exp(a: AArch64Asm) -> None:
    """
    vec_exp(v0.2d = x) -> v0.2d = exp(x).
    Split-k 2^{k1} * 2^{k2} covering [-745.1332, +709.7827] + Estrin deg-13.
    Leaf: clobbers ONLY v0..v12, preserves v13..v31 and all GPRs.
    """
    a.label("vec_exp")
    a.ldr_const(12, "EXP_MIN")
    a.fcmge_2d(11, 0, 12)       # v11 = active mask (x >= EXP_MIN)
    a.fmax_2d(0, 0, 12)

    a.ldr_const(2, "INV_LN2")
    a.fmul_2d(1, 0, 2)
    a.frintn_2d(1, 1)           # v1 = kf

    a.ldr_const(3, "LN2_HI")
    a.ldr_const(4, "LN2_LO")
    a.mov_16b(2, 0)
    a.fmls_2d(2, 1, 3)
    a.fmls_2d(2, 1, 4)          # v2 = r

    a.fmul_2d(9, 2, 2)          # v9 = r2
    a.fmul_2d(10, 9, 9)         # v10 = r4
    a.fmul_2d(12, 10, 10)       # v12 = r8

    # Estrin degree-13
    a.ldr_const(3, "ONE")
    a.fadd_2d(3, 3, 2)          # v3 = e01 = 1 + r
    a.ldr_const(4, "EXP_C2")
    a.ldr_const(5, "EXP_C3")
    a.fmla_2d(4, 5, 2)          # v4 = e23
    a.ldr_const(5, "EXP_C4")
    a.ldr_const(6, "EXP_C5")
    a.fmla_2d(5, 6, 2)          # v5 = e45
    a.ldr_const(6, "EXP_C6")
    a.ldr_const(7, "EXP_C7")
    a.fmla_2d(6, 7, 2)          # v6 = e67
    a.ldr_const(7, "EXP_C8")
    a.ldr_const(8, "EXP_C9")
    a.fmla_2d(7, 8, 2)          # v7 = e89
    a.ldr_const(8, "EXP_C10")
    a.ldr_const(0, "EXP_C11")
    a.fmla_2d(8, 0, 2)          # v8 = eab
    a.ldr_const(0, "EXP_C12")
    a.fmla_2d(3, 4, 9)          # v3 = q0 = e01 + r2*e23
    a.fmla_2d(5, 6, 9)          # v5 = q1 = e45 + r2*e67
    a.fmla_2d(7, 8, 9)          # v7 = q2 = e89 + r2*eab
    a.ldr_const(4, "EXP_C13")
    a.fmla_2d(0, 4, 2)          # v0 = ecd = c12 + c13*r
    a.fmla_2d(3, 5, 10)         # v3 = lo = q0 + r4*q1
    a.fmla_2d(7, 0, 10)         # v7 = hi = q2 + r4*ecd
    a.fmla_2d(3, 7, 12)         # v3 = poly

    # Split-k scaling: k1 = k >> 1 (signed), k2 = k - k1
    a.fcvtzs_2d(1, 1)           # v1 = k (int64)
    a.sshr_2d(4, 1, 1)          # v4 = k1 = k >> 1
    a.sub_2d(5, 1, 4)           # v5 = k2 = k - k1
    a.ldr_const(6, "U64_1023")
    a.add_2d(4, 4, 6)
    a.add_2d(5, 5, 6)
    a.shl_2d(4, 4, 52)          # v4 = 2^k1
    a.shl_2d(5, 5, 52)          # v5 = 2^k2
    a.fmul_2d(0, 3, 4)
    a.fmul_2d(0, 0, 5)
    a.and_16b(0, 0, 11)         # zero out x < EXP_MIN
    a.ret()


def emit_vec_exp_2x(a: AArch64Asm) -> None:
    """
    2x-interleaved split-k Estrin vec_exp on (v0.2d, v1.2d) -> (v0.2d, v1.2d).
    Clobbers ONLY v0..v21, preserves v22..v31 and all GPRs!
    """
    a.label("vec_exp_2x")
    a.ldr_const(20, "EXP_MIN")
    a.fcmge_2d(18, 0, 20)
    a.fcmge_2d(19, 1, 20)
    a.fmax_2d(0, 0, 20)
    a.fmax_2d(1, 1, 20)

    a.ldr_const(20, "INV_LN2")
    a.fmul_2d(2, 0, 20)
    a.fmul_2d(3, 1, 20)
    a.frintn_2d(2, 2)           # kfa
    a.frintn_2d(3, 3)           # kfb

    a.ldr_const(20, "LN2_HI")
    a.ldr_const(21, "LN2_LO")
    a.fmls_2d(0, 2, 20)
    a.fmls_2d(1, 3, 20)
    a.fmls_2d(0, 2, 21)         # ra
    a.fmls_2d(1, 3, 21)         # rb

    a.fmul_2d(4, 0, 0)          # ra2
    a.fmul_2d(5, 1, 1)          # rb2
    a.fmul_2d(6, 4, 4)          # ra4
    a.fmul_2d(7, 5, 5)          # rb4

    # Estrin pairs interleaved for A & B
    a.ldr_const(20, "ONE")
    a.fadd_2d(8, 20, 0)         # e01a
    a.fadd_2d(9, 20, 1)         # e01b
    a.ldr_const(20, "EXP_C2")
    a.ldr_const(21, "EXP_C3")
    a.mov_16b(10, 20); a.mov_16b(11, 20)
    a.fmla_2d(10, 21, 0); a.fmla_2d(11, 21, 1)  # e23a, e23b
    a.fmla_2d(8, 10, 4); a.fmla_2d(9, 11, 5)    # q0a, q0b

    a.ldr_const(20, "EXP_C4"); a.ldr_const(21, "EXP_C5")
    a.mov_16b(10, 20); a.mov_16b(11, 20)
    a.fmla_2d(10, 21, 0); a.fmla_2d(11, 21, 1)  # e45a, e45b
    a.ldr_const(20, "EXP_C6"); a.ldr_const(21, "EXP_C7")
    a.mov_16b(12, 20); a.mov_16b(13, 20)
    a.fmla_2d(12, 21, 0); a.fmla_2d(13, 21, 1)  # e67a, e67b
    a.fmla_2d(10, 12, 4); a.fmla_2d(11, 13, 5)  # q1a, q1b
    a.fmla_2d(8, 10, 6); a.fmla_2d(9, 11, 7)    # loa, lob

    a.ldr_const(20, "EXP_C8"); a.ldr_const(21, "EXP_C9")
    a.mov_16b(10, 20); a.mov_16b(11, 20)
    a.fmla_2d(10, 21, 0); a.fmla_2d(11, 21, 1)  # e89a, e89b
    a.ldr_const(20, "EXP_C10"); a.ldr_const(21, "EXP_C11")
    a.mov_16b(12, 20); a.mov_16b(13, 20)
    a.fmla_2d(12, 21, 0); a.fmla_2d(13, 21, 1)  # eaba, eabb
    a.fmla_2d(10, 12, 4); a.fmla_2d(11, 13, 5)  # q2a, q2b

    a.ldr_const(20, "EXP_C12"); a.ldr_const(21, "EXP_C13")
    a.mov_16b(12, 20); a.mov_16b(13, 20)
    a.fmla_2d(12, 21, 0); a.fmla_2d(13, 21, 1)  # ecda, ecdb
    a.fmla_2d(10, 12, 6); a.fmla_2d(11, 13, 7)  # hia, hib

    a.fmul_2d(14, 6, 6); a.fmul_2d(15, 7, 7)    # ra8, rb8
    a.fmla_2d(8, 10, 14); a.fmla_2d(9, 11, 15)  # polya, polyb

    # Split-k scaling for both
    a.fcvtzs_2d(2, 2); a.fcvtzs_2d(3, 3)
    a.sshr_2d(10, 2, 1); a.sshr_2d(11, 3, 1)
    a.sub_2d(12, 2, 10); a.sub_2d(13, 3, 11)
    a.ldr_const(20, "U64_1023")
    a.add_2d(10, 10, 20); a.add_2d(11, 11, 20)
    a.add_2d(12, 12, 20); a.add_2d(13, 13, 20)
    a.shl_2d(10, 10, 52); a.shl_2d(11, 11, 52)
    a.shl_2d(12, 12, 52); a.shl_2d(13, 13, 52)
    a.fmul_2d(0, 8, 10); a.fmul_2d(1, 9, 11)
    a.fmul_2d(0, 0, 12); a.fmul_2d(1, 1, 13)
    a.and_16b(0, 0, 18); a.and_16b(1, 1, 19)
    a.ret()


def emit_vec_sincos(a: AArch64Asm) -> None:
    """
    vec_sincos(v0.2d = theta) -> v0.2d = cos(theta), v1.2d = sin(theta).
    Cody-Waite 3-part pi/2 reduction + Estrin deg-15/16.
    Leaf: clobbers ONLY v0..v13, preserves v14..v31 and all GPRs.
    """
    a.label("vec_sincos")
    a.ldr_const(2, "INV_PI_2")
    a.fmul_2d(1, 0, 2)
    a.frintn_2d(1, 1)           # v1 = kf
    a.ldr_const(3, "PIO2_HI")
    a.ldr_const(4, "PIO2_LO")
    a.ldr_const(5, "PIO2_LO2")
    a.mov_16b(2, 0)
    a.fmls_2d(2, 1, 3)
    a.fmls_2d(2, 1, 4)
    a.fmls_2d(2, 1, 5)          # v2 = r

    a.fmul_2d(3, 2, 2)          # v3 = r2
    a.fmul_2d(10, 3, 3)         # v10 = r4
    a.fmul_2d(11, 10, 10)       # v11 = r8

    # sin(r) = r * Estrin(r2)
    a.ldr_const(4, "ONE"); a.ldr_const(5, "SIN_C1"); a.fmla_2d(4, 5, 3)
    a.ldr_const(5, "SIN_C2"); a.ldr_const(6, "SIN_C3"); a.fmla_2d(5, 6, 3)
    a.ldr_const(6, "SIN_C4"); a.ldr_const(7, "SIN_C5"); a.fmla_2d(6, 7, 3)
    a.ldr_const(7, "SIN_C6"); a.ldr_const(8, "SIN_C7"); a.fmla_2d(7, 8, 3)
    a.fmla_2d(4, 5, 10)
    a.fmla_2d(6, 7, 10)
    a.fmla_2d(4, 6, 11)
    a.fmul_2d(12, 2, 4)         # v12 = sr

    # cos(r) = Estrin(r2) + r16 * COS_C8
    a.ldr_const(4, "ONE"); a.ldr_const(5, "COS_C1"); a.fmla_2d(4, 5, 3)
    a.ldr_const(5, "COS_C2"); a.ldr_const(6, "COS_C3"); a.fmla_2d(5, 6, 3)
    a.ldr_const(6, "COS_C4"); a.ldr_const(7, "COS_C5"); a.fmla_2d(6, 7, 3)
    a.ldr_const(7, "COS_C6"); a.ldr_const(8, "COS_C7"); a.fmla_2d(7, 8, 3)
    a.fmla_2d(4, 5, 10)
    a.fmla_2d(6, 7, 10)
    a.fmla_2d(4, 6, 11)
    a.fmul_2d(9, 11, 11)        # r16
    a.ldr_const(5, "COS_C8")
    a.fmla_2d(4, 9, 5)          # v4 = cr

    # Quadrant reconstruction
    a.fcvtzs_2d(1, 1)           # v1 = ki
    a.ldr_const(6, "U64_ONE")
    a.ldr_const(7, "U64_TWO")
    a.ldr_const(8, "U64_SIGN_BIT")
    a.cmtst_2d(2, 1, 6)         # v2 = swap_mask (ki & 1)
    a.cmtst_2d(3, 1, 7)         # v3 = sin_neg_mask (ki & 2)
    a.add_2d(5, 1, 6)           # ki + 1
    a.cmtst_2d(5, 5, 7)         # v5 = cos_neg_mask ((ki+1) & 2)
    a.and_16b(3, 3, 8)          # sin sign bit
    a.and_16b(5, 5, 8)          # cos sign bit

    a.mov_16b(0, 2)
    a.bsl_16b(0, 12, 4)         # v0 = swap ? sr : cr
    a.mov_16b(1, 2)
    a.bsl_16b(1, 4, 12)         # v1 = swap ? cr : sr
    a.eor_16b(0, 0, 5)          # v0 = cos(theta)
    a.eor_16b(1, 1, 3)          # v1 = sin(theta)
    a.ret()


def emit_vec_erf_small(a: AArch64Asm) -> None:
    """vec_erf_small(v0.2d = x, |x| <= 0.46875) -> v0.2d = erf(x). Clobbers v0..v7."""
    a.label("vec_erf_small")
    a.fmul_2d(1, 0, 0)
    a.ldr_const(2, "P1_4")
    for idx in (0, 1, 2, 3):
        a.ldr_const(3, f"P1_{idx}")
        a.fmla_2d(3, 2, 1)
        a.mov_16b(2, 3)
    a.ldr_const(4, "Q1_0")
    a.fadd_2d(4, 1, 4)
    for idx in (1, 2, 3):
        a.ldr_const(5, f"Q1_{idx}")
        a.fmla_2d(5, 4, 1)
        a.mov_16b(4, 5)
    a.fdiv_2d(2, 2, 4)
    a.fmul_2d(0, 0, 2)
    a.ret()


def emit_vec_erfc_pos(a: AArch64Asm) -> None:
    """
    vec_erfc_pos(v0.2d = x >= 0) -> v0.2d = erfc(x).
    Clobbers v0..v17, x0..x3. Preserves v18..v31, x4..x28.
    """
    a.label("vec_erfc_pos")
    a.stp_x_pre(29, 30, SP, -16)
    a.mov_16b(14, 0)            # v14 = x >= 0

    a.ldr_const(1, "CODY_T1")
    a.fcmge_2d(15, 1, 14)       # v15 = mask_r1 (x <= 0.46875)
    a.ldr_const(2, "CODY_T2")
    a.fcmgt_2d(16, 14, 2)       # v16 = mask_r3 (x > 4.0)

    a.orr_16b(3, 15, 16)
    a.umov_x(0, 3, 0)
    a.umov_x(1, 3, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "erfc_only_r2")

    a.umov_x(0, 15, 0)
    a.umov_x(1, 15, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "erfc_only_r1")

    a.ldr_const(17, "ZERO")

    a.orr_reg(2, 0, 1)
    a.cbz(2, "erfc_skip_r1")
    a.mov_16b(0, 14)
    a.bl("vec_erf_small")
    a.ldr_const(1, "ONE")
    a.fsub_2d(17, 1, 0)
    a.label("erfc_skip_r1")

    a.orr_16b(3, 15, 16)
    a.umov_x(0, 3, 0)
    a.umov_x(1, 3, 1)
    a.and_reg(2, 0, 1)
    a.cbnz(2, "erfc_skip_r2")
    a.mov_16b(0, 14)
    a.bl("erfc_eval_r2")
    a.mov_16b(1, 15)
    a.bsl_16b(1, 17, 0)
    a.mov_16b(17, 1)
    a.label("erfc_skip_r2")

    a.umov_x(0, 16, 0)
    a.umov_x(1, 16, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "erfc_done_mix")
    a.ldr_const(1, "CODY_T2")
    a.fmax_2d(0, 14, 1)
    a.bl("erfc_eval_r3")
    a.mov_16b(1, 16)
    a.bsl_16b(1, 0, 17)
    a.mov_16b(17, 1)

    a.label("erfc_done_mix")
    a.mov_16b(0, 17)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    a.label("erfc_only_r1")
    a.mov_16b(0, 14)
    a.bl("vec_erf_small")
    a.ldr_const(1, "ONE")
    a.fsub_2d(0, 1, 0)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    a.label("erfc_only_r2")
    a.mov_16b(0, 14)
    a.bl("erfc_eval_r2")
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    # erfc_eval_r2: uses vec_exp_2x to compute exp(-ysq^2) and exp(-del_x) in parallel!
    # Preserves v14..v18 and v22..v31!
    a.label("erfc_eval_r2")
    a.stp_x_pre(29, 30, SP, -16)
    a.sub_imm(SP, SP, 96, allow_sp=True)
    a.stp_q(14, 15, SP, 16)
    a.stp_q(16, 17, SP, 48)
    a.str_q(18, SP, 80)

    a.mov_16b(13, 0)
    a.ldr_const(1, "P2_8")
    for idx in range(8):
        a.ldr_const(2, f"P2_{idx}")
        a.fmla_2d(2, 1, 13)
        a.mov_16b(1, 2)
    a.ldr_const(3, "Q2_0")
    a.fadd_2d(3, 13, 3)
    for idx in range(1, 8):
        a.ldr_const(4, f"Q2_{idx}")
        a.fmla_2d(4, 3, 13)
        a.mov_16b(3, 4)
    a.fdiv_2d(1, 1, 3)          # v1 = P2/Q2
    a.str_q(1, SP, 0)           # save P2/Q2

    a.ldr_const(2, "SIXTEEN")
    a.ldr_const(3, "INV_SIXTEEN")
    a.fmul_2d(4, 13, 2)
    a.frintz_2d(4, 4)
    a.fmul_2d(4, 4, 3)          # ysq
    a.fsub_2d(5, 13, 4)
    a.fadd_2d(6, 13, 4)
    a.fmul_2d(1, 5, 6)
    a.fneg_2d(1, 1)             # v1 = -del_x
    a.fmul_2d(0, 4, 4)
    a.fneg_2d(0, 0)             # v0 = -ysq^2
    a.bl("vec_exp_2x")          # v0 = exp(-ysq^2), v1 = exp(-del_x) simultaneously!
    a.ldr_q(2, SP, 0)           # v2 = P2/Q2
    a.ldp_q(14, 15, SP, 16)
    a.ldp_q(16, 17, SP, 48)
    a.ldr_q(18, SP, 80)
    a.add_imm(SP, SP, 96, allow_sp=True)
    a.fmul_2d(0, 0, 1)
    a.fmul_2d(0, 0, 2)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    # erfc_eval_r3: uses vec_exp_2x to compute exp(-ysq^2) and exp(-del_x) in parallel!
    a.label("erfc_eval_r3")
    a.stp_x_pre(29, 30, SP, -16)
    a.sub_imm(SP, SP, 112, allow_sp=True)
    a.stp_q(14, 15, SP, 32)
    a.stp_q(16, 17, SP, 64)
    a.str_q(18, SP, 96)

    a.mov_16b(13, 0)            # x >= 4.0
    a.ldr_const(1, "ONE")
    a.fmul_2d(2, 13, 13)
    a.fdiv_2d(3, 1, 2)          # z = 1 / x^2

    a.ldr_const(4, "P3_5")
    for idx in range(5):
        a.ldr_const(5, f"P3_{idx}")
        a.fmla_2d(5, 4, 3)
        a.mov_16b(4, 5)
    a.ldr_const(6, "Q3_0")
    a.fadd_2d(6, 3, 6)
    for idx in range(1, 5):
        a.ldr_const(7, f"Q3_{idx}")
        a.fmla_2d(7, 6, 3)
        a.mov_16b(6, 7)
    a.fdiv_2d(4, 4, 6)
    a.ldr_const(5, "INV_SQRTPI")
    a.fmls_2d(5, 3, 4)          # v5 = rat = INV_SQRTPI - z*P3/Q3
    a.fdiv_2d(5, 5, 13)         # v5 = rat / x
    a.stp_q(5, 13, SP, 0)       # save (rat/x, x)

    a.ldr_const(2, "SIXTEEN")
    a.ldr_const(3, "INV_SIXTEEN")
    a.fmul_2d(4, 13, 2)
    a.frintz_2d(4, 4)
    a.fmul_2d(4, 4, 3)          # ysq
    a.fsub_2d(6, 13, 4)
    a.fadd_2d(7, 13, 4)
    a.fmul_2d(1, 6, 7)
    a.fneg_2d(1, 1)             # v1 = -del_x
    a.fmul_2d(0, 4, 4)
    a.fneg_2d(0, 0)             # v0 = -ysq^2
    a.bl("vec_exp_2x")          # v0 = exp(-ysq^2), v1 = exp(-del_x) simultaneously!
    a.ldp_q(2, 3, SP, 0)        # v2 = rat/x, v3 = x
    a.ldp_q(14, 15, SP, 32)
    a.ldp_q(16, 17, SP, 64)
    a.ldr_q(18, SP, 96)
    a.add_imm(SP, SP, 112, allow_sp=True)
    a.fmul_2d(0, 0, 1)
    a.fmul_2d(0, 0, 2)
    a.ldr_const(4, "CODY_MAX")
    a.fcmge_2d(4, 4, 3)         # mask (x <= 27.2)
    a.and_16b(0, 0, 4)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


def emit_vec_phi(a: AArch64Asm) -> None:
    """vec_phi(v0.2d = z) -> v0.2d = Phi(z). Clobbers v0..v18, x0..x3."""
    a.label("vec_phi")
    a.stp_x_pre(29, 30, SP, -16)
    a.fcmge_zero_2d(18, 0)      # v18 = mask(z >= 0)
    a.ldr_const(1, "INV_SQRT2")
    a.fmul_2d(0, 0, 1)
    a.fabs_2d(0, 0)
    a.bl("vec_erfc_pos")
    a.ldr_const(1, "HALF")
    a.fmul_2d(0, 0, 1)          # h = 0.5 * erfc(|z|/sqrt(2))
    a.ldr_const(2, "ONE")
    a.fsub_2d(2, 2, 0)          # 1 - h
    a.mov_16b(1, 18)
    a.bsl_16b(1, 2, 0)
    a.mov_16b(0, 1)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


def emit_vec_phi_inv(a: AArch64Asm) -> None:
    """
    vec_phi_inv(v0.2d = p in (0, 1)) -> v0.2d = Phi^-1(p).
    3-region Sterbenz-exact cancellation-free algorithm (<= 2 ULP everywhere on [1e-12, 1-1e-12]):
      - Central (|p - 0.5| <= 0.25): deg-14 Chebyshev polynomial in u = (p - 0.5)^2.
      - Mid-band (0.15 <= pm < 0.25): [6/6] rational in t = pm - 0.1875 (exact binary 3/16).
      - Tail (pm < 0.15): Acklam rational + 1 Halley step in erfc Region 2/3.
    Clobbers v0..v21, x0..x3. Preserves v22..v31, x4..x28.
    """
    a.label("vec_phi_inv")
    a.stp_x_pre(29, 30, SP, -16)
    a.sub_imm(SP, SP, 64, allow_sp=True)
    a.str_q(0, SP, 0)           # save original p

    # Central mask: |p - 0.5| <= 0.25
    a.ldr_const(1, "HALF")
    a.fsub_2d(2, 0, 1)          # v2 = q = p - 0.5 (bit-exact in [0.25, 0.75]!)
    a.fabs_2d(3, 2)             # |q|
    a.ldr_const(4, "PHI_CENTRAL_LIM")
    a.fcmge_2d(18, 4, 3)        # v18 = central_mask (0.25 >= |q|)
    a.str_q(18, SP, 16)         # save central_mask

    # Evaluate central polynomial if at least one lane is central
    a.umov_x(0, 18, 0)
    a.umov_x(1, 18, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "phi_inv_noncentral")

    # Horner for C14..C1 on u = q^2 -> v5, then x_central = q*C0 + (q*u)*v5
    a.fmul_2d(3, 2, 2)          # v3 = u = q^2
    a.ldr_const(5, "PHI_C14")
    for idx in range(13, 0, -1):
        a.ldr_const(6, f"PHI_C{idx}")
        a.fmla_2d(6, 5, 3)
        a.mov_16b(5, 6)
    a.ldr_const(6, "PHI_C0")
    a.fmul_2d(7, 2, 6)          # q * C0
    a.fmul_2d(8, 2, 3)          # q * u
    a.fmla_2d(7, 8, 5)          # v7 = x_central

    # Fast exit if BOTH lanes are central!
    a.and_reg(2, 0, 1)
    a.cbz(2, "phi_inv_save_c")
    a.mov_16b(0, 7)
    a.add_imm(SP, SP, 64, allow_sp=True)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()

    a.label("phi_inv_save_c")
    a.str_q(7, SP, 32)          # save x_central

    a.label("phi_inv_noncentral")
    a.ldr_q(0, SP, 0)           # restore original p
    a.ldr_const(1, "HALF")
    a.fcmgt_2d(19, 0, 1)        # v19 = upper mask (p > 0.5)
    a.ldr_const(2, "ONE")
    a.fsub_2d(2, 2, 0)          # 1 - p (bit-exact for p >= 0.5!)
    a.mov_16b(20, 19)
    a.bsl_16b(20, 2, 0)         # v20 = pm = min(p, 1-p)

    # Mid-band check: pm >= 0.15 (covers [0.15, 0.25) cleanly with [6/6] Sterbenz rational!)
    a.ldr_const(3, "PHI_MID_LO")
    a.fcmge_2d(17, 20, 3)       # v17 = mid_mask (pm >= 0.15)
    a.str_q(17, SP, 48)         # save mid_mask
    a.umov_x(0, 17, 0)
    a.umov_x(1, 17, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "phi_inv_tail_only")

    # Evaluate [6/6] rational in t = pm - 0.1875 -> v21 (signed for lower tail pm <= 0.5)
    a.ldr_const(3, "PHI_MID_CTR")
    a.fsub_2d(3, 20, 3)         # t = pm - 0.1875
    a.ldr_const(5, "PHI_MP6")
    for idx in range(5, -1, -1):
        a.ldr_const(6, f"PHI_MP{idx}")
        a.fmla_2d(6, 5, 3)
        a.mov_16b(5, 6)
    a.ldr_const(6, "PHI_MQ6")
    for idx in range(5, -1, -1):
        a.ldr_const(7, f"PHI_MQ{idx}")
        a.fmla_2d(7, 6, 3)
        a.mov_16b(6, 7)
    a.fdiv_2d(21, 5, 6)         # v21 = x_mid (for pm <= 0.5, negative)

    # Fast check: if BOTH lanes have pm >= 0.15 (either central or mid-band), skip tail+Halley!
    a.and_reg(2, 0, 1)
    a.cbnz(2, "phi_inv_apply_sign")

    # Save x_mid temporarily before tail overwrites v21
    a.sub_imm(SP, SP, 16, allow_sp=True)
    a.str_q(21, SP, 0)
    a.b("phi_inv_tail_mixed")

    a.label("phi_inv_tail_only")
    # Push dummy 16 B so stack offset matches mixed path, or handle directly
    a.sub_imm(SP, SP, 16, allow_sp=True)
    a.label("phi_inv_tail_mixed")
    # Acklam approximation for pm < 0.15 (0.02425 <= pm < 0.15 uses central Acklam; pm < 0.02425 uses log tail)
    a.ldr_const(1, "HALF")
    a.fsub_2d(3, 20, 1)
    a.fmul_2d(4, 3, 3)
    a.ldr_const(5, "ACK_A0")
    for idx in range(1, 6):
        a.ldr_const(6, f"ACK_A{idx}")
        a.fmla_2d(6, 5, 4)
        a.mov_16b(5, 6)
    a.fmul_2d(5, 5, 3)
    a.ldr_const(6, "ACK_B0")
    for idx in range(1, 5):
        a.ldr_const(7, f"ACK_B{idx}")
        a.fmla_2d(7, 6, 4)
        a.mov_16b(6, 7)
    a.ldr_const(7, "ONE")
    a.fmla_2d(7, 6, 4)
    a.fdiv_2d(21, 5, 7)

    a.ldr_const(1, "ACK_PLO")
    a.fcmgt_2d(18, 1, 20)
    a.umov_x(0, 18, 0)
    a.umov_x(1, 18, 1)
    a.orr_reg(2, 0, 1)
    a.cbz(2, "phi_inv_halley")

    a.mov_16b(0, 20)
    a.bl("vec_log")
    a.ldr_const(1, "NEG_TWO")
    a.fmul_2d(0, 0, 1)
    a.fsqrt_2d(3, 0)
    a.ldr_const(5, "ACK_C0")
    for idx in range(1, 6):
        a.ldr_const(6, f"ACK_C{idx}")
        a.fmla_2d(6, 5, 3)
        a.mov_16b(5, 6)
    a.ldr_const(6, "ACK_D0")
    for idx in range(1, 4):
        a.ldr_const(7, f"ACK_D{idx}")
        a.fmla_2d(7, 6, 3)
        a.mov_16b(6, 7)
    a.ldr_const(7, "ONE")
    a.fmla_2d(7, 6, 3)
    a.fdiv_2d(5, 5, 7)
    a.mov_16b(1, 18)
    a.bsl_16b(1, 5, 21)
    a.mov_16b(21, 1)

    a.label("phi_inv_halley")
    a.sub_imm(SP, SP, 48, allow_sp=True)
    a.stp_q(19, 20, SP, 0)
    a.str_q(21, SP, 32)
    a.mov_16b(0, 21)
    a.bl("vec_phi")
    a.ldp_q(19, 20, SP, 0)
    a.ldr_q(21, SP, 32)
    a.add_imm(SP, SP, 48, allow_sp=True)
    a.fsub_2d(18, 0, 20)
    a.fmul_2d(0, 21, 21)
    a.ldr_const(1, "HALF")
    a.fmul_2d(0, 0, 1)
    a.bl("vec_exp")
    a.ldr_const(1, "SQRT2PI")
    a.fmul_2d(2, 18, 1)
    a.fmul_2d(2, 2, 0)
    a.fmul_2d(3, 21, 2)
    a.ldr_const(4, "ONE")
    a.ldr_const(5, "HALF")
    a.fmla_2d(4, 3, 5)
    a.fdiv_2d(2, 2, 4)
    a.fsub_2d(21, 21, 2)        # v21 = x_tail (pm < 0.15)

    # Restore saved x_mid (if any lane was mid-band) and blend
    a.ldr_q(7, SP, 0)           # x_mid
    a.add_imm(SP, SP, 16, allow_sp=True)
    a.ldr_q(17, SP, 48)         # mid_mask
    a.umov_x(0, 17, 0); a.umov_x(1, 17, 1); a.orr_reg(2, 0, 1)
    a.cbz(2, "phi_inv_apply_sign")
    a.mov_16b(1, 17)
    a.bsl_16b(1, 7, 21)
    a.mov_16b(21, 1)

    a.label("phi_inv_apply_sign")
    a.fneg_2d(1, 21)
    a.mov_16b(0, 19)
    a.bsl_16b(0, 1, 21)         # upper ? -x : x

    # Blend with x_central if any lane was central!
    a.ldr_q(18, SP, 16)         # central_mask
    a.umov_x(1, 18, 0)
    a.umov_x(2, 18, 1)
    a.orr_reg(3, 1, 2)
    a.cbz(3, "phi_inv_ret")
    a.ldr_q(7, SP, 32)          # x_central
    a.mov_16b(1, 18)
    a.bsl_16b(1, 7, 0)
    a.mov_16b(0, 1)

    a.label("phi_inv_ret")
    a.add_imm(SP, SP, 64, allow_sp=True)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


# ============================================================================
# Xoshiro256** Seeding + 2x-Interleaved Fused Box-Muller (THE SPEED ENGINE!)
# ============================================================================

def emit_seed_xoshiro2d(a: AArch64Asm) -> None:
    """
    seed_xoshiro2d(x0 = dst_ptr (64 B), x1 = seed, x2 = stage_tag, x3 = idx0)
    Seeds a 2-lane Xoshiro256** state at [x0..x0+63] for scenarios (idx0, idx0+1)
    using exact SplitMix64. Clobbers x0..x12, v0..v3.
    """
    a.label("seed_xoshiro2d")
    a.mov_imm64(9, GOLDEN_GAMMA)
    a.mov_imm64(10, SM_MUL1)
    a.mov_imm64(11, SM_MUL2)

    # lane 0: sm0 = seed ^ tag ^ (idx0 * GOLDEN_GAMMA)
    a.eor_reg(4, 1, 2)
    a.mul(5, 3, 9)
    a.eor_reg(5, 4, 5)          # x5 = sm0

    # lane 1: sm1 = seed ^ tag ^ ((idx0 + 1) * GOLDEN_GAMMA)
    a.add_imm(6, 3, 1)
    a.mul(6, 6, 9)
    a.eor_reg(6, 4, 6)          # x6 = sm1

    for w in range(4):
        # lane 0 splitmix
        a.add_reg(5, 5, 9)
        a.lsr_imm(7, 5, 30); a.eor_reg(7, 5, 7); a.mul(7, 7, 10)
        a.lsr_imm(8, 7, 27); a.eor_reg(7, 7, 8); a.mul(7, 7, 11)
        a.lsr_imm(8, 7, 31); a.eor_reg(7, 7, 8)
        a.str_x(7, 0, w * 16)

        # lane 1 splitmix
        a.add_reg(6, 6, 9)
        a.lsr_imm(7, 6, 30); a.eor_reg(7, 6, 7); a.mul(7, 7, 10)
        a.lsr_imm(8, 7, 27); a.eor_reg(7, 7, 8); a.mul(7, 7, 11)
        a.lsr_imm(8, 7, 31); a.eor_reg(7, 7, 8)
        a.str_x(7, 0, w * 16 + 8)
    a.ret()


def emit_bm_pair_2x(a: AArch64Asm) -> None:
    """
    2x-INTERLEAVED FUSED Xoshiro256** + Estrin Box-Muller for 2 pipes (4 scenarios = 8 normals)!
    Input:  x0 = pointer to 2 consecutive Xoshiro2d states (128 bytes: pipe A at [x0], pipe B at [x0+64]).
    Output: v0 = z0_A, v1 = z1_A, v2 = z0_B, v3 = z1_B (8 independent FP64 normals!).
    Updates both Xoshiro2d states in place.
    CRITICAL: Preserves v24..v31 (so Stage 2's Lacc[0..3] stay in v28..v31 with ZERO spills!)
              and preserves all GPRs!
    """
    a.label("bm_pair_2x")
    # Load pipe A (v4..v7) and pipe B (v8..v11)
    a.ldp_q(4, 5, 0, 0)
    a.ldp_q(6, 7, 0, 32)
    a.ldp_q(8, 9, 0, 64)
    a.ldp_q(10, 11, 0, 96)

    def xoshiro_step_2x(out_a: int, out_b: int) -> None:
        # res_a = rotl(s1a*5, 7)*9, res_b = rotl(s1b*5, 7)*9 interleaved!
        a.shl_2d(12, 5, 2); a.shl_2d(13, 9, 2)
        a.add_2d(12, 5, 12); a.add_2d(13, 9, 13)            # t5a, t5b
        a.shl_2d(14, 12, 7); a.shl_2d(15, 13, 7)
        a.ushr_2d(16, 12, 57); a.ushr_2d(17, 13, 57)
        a.orr_16b(14, 14, 16); a.orr_16b(15, 15, 17)        # rot7a, rot7b
        a.shl_2d(16, 14, 3); a.shl_2d(17, 15, 3)
        a.add_2d(out_a, 14, 16); a.add_2d(out_b, 15, 17)    # res_a, res_b

        # Advance state A (v4..v7) and state B (v8..v11) interleaved
        a.shl_2d(12, 5, 17); a.shl_2d(13, 9, 17)
        a.eor_16b(6, 6, 4); a.eor_16b(10, 10, 8)
        a.eor_16b(7, 7, 5); a.eor_16b(11, 11, 9)
        a.eor_16b(5, 5, 6); a.eor_16b(9, 9, 10)
        a.eor_16b(4, 4, 7); a.eor_16b(8, 8, 11)
        a.eor_16b(6, 6, 12); a.eor_16b(10, 10, 13)
        a.shl_2d(14, 7, 45); a.shl_2d(15, 11, 45)
        a.ushr_2d(16, 7, 19); a.ushr_2d(17, 11, 19)
        a.orr_16b(7, 14, 16); a.orr_16b(11, 15, 17)

    # Draw r1a->v0, r1b->v1, then r2a->v2, r2b->v3
    xoshiro_step_2x(0, 1)
    xoshiro_step_2x(2, 3)

    # Store updated states back immediately (frees v4..v11!)
    a.stp_q(4, 5, 0, 0)
    a.stp_q(6, 7, 0, 32)
    a.stp_q(8, 9, 0, 64)
    a.stp_q(10, 11, 0, 96)

    # Convert r1->u1 in (0, 1] and r2->ang = 2*pi*u2 in [0, 2*pi)
    a.ldr_const(20, "U64_ONE_BITS")
    a.ldr_const(21, "TWO")
    a.ldr_const(22, "ONE")
    a.ldr_const(23, "TWO_PI")
    a.ushr_2d(0, 0, 12); a.ushr_2d(1, 1, 12)
    a.ushr_2d(2, 2, 12); a.ushr_2d(3, 3, 12)
    a.orr_16b(0, 0, 20); a.orr_16b(1, 1, 20)
    a.orr_16b(2, 2, 20); a.orr_16b(3, 3, 20)
    a.fsub_2d(0, 21, 0); a.fsub_2d(1, 21, 1)                # u1a, u1b in (0, 1] (never 0, never subnormal: >= 2^-52!)
    a.fsub_2d(2, 2, 22); a.fsub_2d(3, 3, 22)                # u2a, u2b in [0, 1)
    a.fmul_2d(18, 2, 23); a.fmul_2d(19, 3, 23)              # v18 = ang_a, v19 = ang_b

    # --- 2x-Interleaved Estrin ln(u1a), ln(u1b) (u1 >= 2^-52 is ALWAYS normal!) ---
    a.ushr_2d(4, 0, 52); a.ushr_2d(5, 1, 52)
    a.ldr_const(23, "U64_1023")
    a.sub_2d(4, 4, 23); a.sub_2d(5, 5, 23)                  # ea, eb
    a.ldr_const(23, "U64_MANT_MASK")
    a.and_16b(6, 0, 23); a.and_16b(7, 1, 23)
    a.orr_16b(6, 6, 20); a.orr_16b(7, 7, 20)                # ma, mb

    a.ldr_const(20, "SQRT2"); a.ldr_const(23, "HALF")
    a.fcmge_2d(8, 6, 20); a.fcmge_2d(9, 7, 20)
    a.fmul_2d(10, 6, 23); a.fmul_2d(11, 7, 23)
    a.mov_16b(12, 8); a.mov_16b(13, 9)
    a.bsl_16b(12, 10, 6); a.bsl_16b(13, 11, 7)              # m_adj_a, m_adj_b
    a.sub_2d(4, 4, 8); a.sub_2d(5, 5, 9)                    # ea, eb

    a.fsub_2d(6, 12, 22); a.fsub_2d(7, 13, 22)              # m-1
    a.fadd_2d(8, 12, 22); a.fadd_2d(9, 13, 22)              # m+1
    a.fdiv_2d(0, 6, 8); a.fdiv_2d(1, 7, 9)                  # ua, ub (2 fdivs overlapped!)
    # Hide fdiv latency: convert ea, eb AND pre-reduce ang_a, ang_b while fdiv runs!
    a.scvtf_2d(4, 4); a.scvtf_2d(5, 5)
    a.ldr_const(20, "INV_PI_2")
    a.fmul_2d(14, 18, 20); a.fmul_2d(15, 19, 20)
    a.frintn_2d(14, 14); a.frintn_2d(15, 15)                # v14=kfa, v15=kfb (saved across log!)
    a.ldr_const(20, "PIO2_HI"); a.ldr_const(23, "PIO2_LO")
    a.fmls_2d(18, 14, 20); a.fmls_2d(19, 15, 20)
    a.fmls_2d(18, 14, 23); a.fmls_2d(19, 15, 23)            # v18=ra, v19=rb (|k|<=4 -> exact!)

    a.fmul_2d(2, 0, 0); a.fmul_2d(3, 1, 1)                  # ua2, ub2
    a.fmul_2d(6, 2, 2); a.fmul_2d(7, 3, 3)                  # ua4, ub4
    a.fmul_2d(8, 6, 6); a.fmul_2d(9, 7, 7)                  # ua8, ub8

    # Estrin log odd deg-19 interleaved (v22 = ONE, v21 = TWO)
    a.ldr_const(20, "LOG_C3")
    a.mov_16b(10, 22); a.mov_16b(11, 22)
    a.fmla_2d(10, 20, 2); a.fmla_2d(11, 20, 3)              # p01a, p01b
    a.ldr_const(20, "LOG_C5"); a.ldr_const(23, "LOG_C7")
    a.mov_16b(12, 20); a.mov_16b(13, 20)
    a.fmla_2d(12, 23, 2); a.fmla_2d(13, 23, 3)              # p23a, p23b
    a.fmla_2d(10, 12, 6); a.fmla_2d(11, 13, 7)              # q0a, q0b

    a.ldr_const(20, "LOG_C9"); a.ldr_const(23, "LOG_C11")
    a.mov_16b(12, 20); a.mov_16b(13, 20)
    a.fmla_2d(12, 23, 2); a.fmla_2d(13, 23, 3)              # p45a, p45b
    a.ldr_const(20, "LOG_C13"); a.ldr_const(23, "LOG_C15")
    a.mov_16b(16, 20); a.mov_16b(17, 20)
    a.fmla_2d(16, 23, 2); a.fmla_2d(17, 23, 3)              # p67a, p67b
    a.fmla_2d(12, 16, 6); a.fmla_2d(13, 17, 7)              # q1a, q1b

    a.ldr_const(20, "LOG_C17"); a.ldr_const(23, "LOG_C19")
    a.mov_16b(16, 20); a.mov_16b(17, 20)
    a.fmla_2d(16, 23, 2); a.fmla_2d(17, 23, 3)              # p89a, p89b
    a.fmla_2d(12, 16, 8); a.fmla_2d(13, 17, 9)              # q2a, q2b
    a.fmla_2d(10, 12, 8); a.fmla_2d(11, 13, 9)              # polya, polyb

    a.fmul_2d(0, 0, 21); a.fmul_2d(1, 1, 21)                # 2*u
    a.fmul_2d(0, 0, 10); a.fmul_2d(1, 1, 11)
    a.ldr_const(20, "LN2_LO"); a.ldr_const(23, "LN2_HI")
    a.fmla_2d(0, 4, 20); a.fmla_2d(1, 5, 20)
    a.fmla_2d(0, 4, 23); a.fmla_2d(1, 5, 23)                # ln(u1a), ln(u1b)

    # rad_a -> v16, rad_b -> v17 (2 fsqrts overlapped with entire sincos below!)
    a.ldr_const(20, "NEG_TWO")
    a.fmul_2d(16, 0, 20); a.fmul_2d(17, 1, 20)
    a.fsqrt_2d(16, 16); a.fsqrt_2d(17, 17)

    # --- 2x-Interleaved Estrin sincos(ra = v18, rb = v19, kfa = v14, kfb = v15) ---
    a.mov_16b(2, 14); a.mov_16b(3, 15)                      # kfa, kfb
    a.fmul_2d(4, 18, 18); a.fmul_2d(5, 19, 19)              # ra2, rb2
    a.fmul_2d(6, 4, 4); a.fmul_2d(7, 5, 5)                  # ra4, rb4
    a.fmul_2d(8, 6, 6); a.fmul_2d(9, 7, 7)                  # ra8, rb8

    # sin(ra), sin(rb) interleaved -> v10, v11
    a.ldr_const(20, "SIN_C1")
    a.mov_16b(10, 22); a.mov_16b(11, 22)
    a.fmla_2d(10, 20, 4); a.fmla_2d(11, 20, 5)
    a.ldr_const(20, "SIN_C2"); a.ldr_const(23, "SIN_C3")
    a.mov_16b(12, 20); a.mov_16b(13, 20)
    a.fmla_2d(12, 23, 4); a.fmla_2d(13, 23, 5)
    a.fmla_2d(10, 12, 6); a.fmla_2d(11, 13, 7)
    a.ldr_const(20, "SIN_C4"); a.ldr_const(23, "SIN_C5")
    a.mov_16b(12, 20); a.mov_16b(13, 20)
    a.fmla_2d(12, 23, 4); a.fmla_2d(13, 23, 5)
    a.ldr_const(20, "SIN_C6"); a.ldr_const(23, "SIN_C7")
    a.mov_16b(14, 20); a.mov_16b(15, 20)
    a.fmla_2d(14, 23, 4); a.fmla_2d(15, 23, 5)
    a.fmla_2d(12, 14, 6); a.fmla_2d(13, 15, 7)
    a.fmla_2d(10, 12, 8); a.fmla_2d(11, 13, 9)
    a.fmul_2d(10, 18, 10); a.fmul_2d(11, 19, 11)            # sra, srb

    # cos(ra), cos(rb) interleaved -> v12, v13
    a.ldr_const(20, "COS_C1")
    a.mov_16b(12, 22); a.mov_16b(13, 22)
    a.fmla_2d(12, 20, 4); a.fmla_2d(13, 20, 5)
    a.ldr_const(20, "COS_C2"); a.ldr_const(23, "COS_C3")
    a.mov_16b(14, 20); a.mov_16b(15, 20)
    a.fmla_2d(14, 23, 4); a.fmla_2d(15, 23, 5)
    a.fmla_2d(12, 14, 6); a.fmla_2d(13, 15, 7)
    a.ldr_const(20, "COS_C4"); a.ldr_const(23, "COS_C5")
    a.mov_16b(14, 20); a.mov_16b(15, 20)
    a.fmla_2d(14, 23, 4); a.fmla_2d(15, 23, 5)
    a.ldr_const(20, "COS_C6"); a.ldr_const(23, "COS_C7")
    a.mov_16b(0, 20); a.mov_16b(1, 20)
    a.fmla_2d(0, 23, 4); a.fmla_2d(1, 23, 5)
    a.fmla_2d(14, 0, 6); a.fmla_2d(15, 1, 7)
    a.fmla_2d(12, 14, 8); a.fmla_2d(13, 15, 9)
    a.fmul_2d(4, 8, 8); a.fmul_2d(5, 9, 9)                  # r16a, r16b
    a.ldr_const(20, "COS_C8")
    a.fmla_2d(12, 4, 20); a.fmla_2d(13, 5, 20)              # cra, crb

    # Quadrant fixup for both A and B
    a.fcvtzs_2d(2, 2); a.fcvtzs_2d(3, 3)                    # kia, kib
    a.ldr_const(20, "U64_ONE"); a.ldr_const(21, "U64_TWO"); a.ldr_const(23, "U64_SIGN_BIT")
    a.cmtst_2d(4, 2, 20); a.cmtst_2d(5, 3, 20)              # swap_a, swap_b
    a.cmtst_2d(6, 2, 21); a.cmtst_2d(7, 3, 21)              # sin_neg_a, sin_neg_b
    a.add_2d(8, 2, 20); a.add_2d(9, 3, 20)
    a.cmtst_2d(8, 8, 21); a.cmtst_2d(9, 9, 21)              # cos_neg_a, cos_neg_b
    a.and_16b(6, 6, 23); a.and_16b(7, 7, 23)
    a.and_16b(8, 8, 23); a.and_16b(9, 9, 23)

    a.mov_16b(0, 4); a.bsl_16b(0, 10, 12)                   # cos_a
    a.mov_16b(1, 4); a.bsl_16b(1, 12, 10)                   # sin_a
    a.mov_16b(2, 5); a.bsl_16b(2, 11, 13)                   # cos_b
    a.mov_16b(3, 5); a.bsl_16b(3, 13, 11)                   # sin_b
    a.eor_16b(0, 0, 8); a.eor_16b(1, 1, 6)
    a.eor_16b(2, 2, 9); a.eor_16b(3, 3, 7)

    # Final Box-Muller outputs: z0_A, z1_A, z0_B, z1_B
    a.fmul_2d(0, 16, 0)
    a.fmul_2d(1, 16, 1)
    a.fmul_2d(2, 17, 2)
    a.fmul_2d(3, 17, 3)
    a.ret()


def emit_bm_pair_1x(a: AArch64Asm) -> None:
    """
    Single-pipe Xoshiro256** + Box-Muller (used for Stage 2 Pass-2 & Stage 3 Z draws).
    Input: x0 = ptr to Xoshiro2d (64 B).
    Output: v0 = z0, v1 = z1. Clobbers v0..v15, x1..x2. Preserves v16..v31, x0, x3..x28.
    """
    a.label("bm_pair_1x")
    a.stp_x_pre(29, 30, SP, -16)
    a.ldp_q(4, 5, 0, 0)
    a.ldp_q(6, 7, 0, 32)
    for out_v in (14, 15):
        a.shl_2d(8, 5, 2); a.add_2d(8, 5, 8)
        a.shl_2d(9, 8, 7); a.ushr_2d(10, 8, 57); a.orr_16b(9, 9, 10)
        a.shl_2d(10, 9, 3); a.add_2d(out_v, 9, 10)
        a.shl_2d(8, 5, 17)
        a.eor_16b(6, 6, 4); a.eor_16b(7, 7, 5); a.eor_16b(5, 5, 6); a.eor_16b(4, 4, 7)
        a.eor_16b(6, 6, 8)
        a.shl_2d(9, 7, 45); a.ushr_2d(10, 7, 19); a.orr_16b(7, 9, 10)
    a.stp_q(4, 5, 0, 0)
    a.stp_q(6, 7, 0, 32)

    a.ldr_const(8, "U64_ONE_BITS")
    a.ushr_2d(14, 14, 12); a.orr_16b(14, 14, 8)
    a.ushr_2d(15, 15, 12); a.orr_16b(15, 15, 8)
    a.ldr_const(9, "TWO"); a.fsub_2d(0, 9, 14)              # u1
    a.ldr_const(9, "ONE"); a.fsub_2d(15, 15, 9)
    a.ldr_const(9, "TWO_PI"); a.fmul_2d(15, 15, 9)          # v15 = ang (preserved by vec_log!)
    a.bl("vec_log")
    a.ldr_const(1, "NEG_TWO")
    a.fmul_2d(0, 0, 1)
    a.fsqrt_2d(14, 0)                                       # v14 = rad (preserved by vec_sincos!)
    a.mov_16b(0, 15)
    a.bl("vec_sincos")                                      # v0 = cos, v1 = sin
    a.fmul_2d(0, 14, 0)
    a.fmul_2d(1, 14, 1)
    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


# ============================================================================
# Helper Subroutines: Timer, Finiteness, Quickselect, Quicksort, Checked I/O
# ============================================================================

def emit_helpers(a: AArch64Asm) -> None:
    # ticks_to_ns(x0 = dt) -> x0 = (dt/freq)*1e9 + ((dt%freq)*1e9)/freq
    a.label("ticks_to_ns")
    a.ldr_x(1, 29, F_FREQ)
    a.mov_imm64(2, 1_000_000_000)
    a.udiv(3, 0, 1)             # q = dt / freq
    a.msub(4, 3, 1, 0)          # r = dt - q * freq
    a.mul(3, 3, 2)              # q * 1e9
    a.mul(4, 4, 2)              # r * 1e9
    a.udiv(4, 4, 1)             # (r * 1e9) / freq
    a.add_reg(0, 3, 4)
    a.ret()

    # check_finite_array(x0 = ptr, x1 = count) -> x0 = 0 if all finite, 1 if any Inf/NaN
    a.label("check_finite_array")
    a.movz(2, 0)
    a.mov_imm64(3, 0x7FF)
    a.label("cfa_loop")
    a.cmp_reg(2, 1)
    a.b_cond("hs", "cfa_ok")
    a.lsl_imm(4, 2, 3)
    a.ldr_x_reg(5, 0, 4)
    a.lsr_imm(5, 5, 52)
    a.and_reg(5, 5, 3)
    a.cmp_reg(5, 3)
    a.b_cond("eq", "cfa_bad")
    a.add_imm(2, 2, 1)
    a.b("cfa_loop")
    a.label("cfa_ok")
    a.movz(0, 0)
    a.ret()
    a.label("cfa_bad")
    a.movz(0, 1)
    a.ret()

    # quickselect_f64(x0 = double* arr, x1 = n, x2 = k) -> d0 = arr[k]
    a.label("quickselect_f64")
    a.movz(3, 0)                # lo = 0
    a.sub_imm(4, 1, 1)          # hi = n - 1
    a.label("qs_outer")
    a.cmp_reg(3, 4)
    a.b_cond("hs", "qs_done")
    a.sub_reg(5, 4, 3)
    a.lsr_imm(5, 5, 1)
    a.add_reg(5, 3, 5)          # mid = lo + ((hi - lo) >> 1)
    a.lsl_imm(6, 5, 3)
    a.ldr_d_reg(0, 0, 6)        # d0 = pivot
    a.mov_reg(7, 3)             # i = lo
    a.mov_reg(8, 4)             # j = hi
    a.label("qs_part")
    a.cmp_reg(7, 8)
    a.b_cond("hi", "qs_part_done")
    a.label("qs_inc_i")
    a.lsl_imm(6, 7, 3)
    a.ldr_d_reg(1, 0, 6)
    a.fcmp_d(1, 0)
    a.b_cond("ge", "qs_dec_j")
    a.add_imm(7, 7, 1)
    a.b("qs_inc_i")
    a.label("qs_dec_j")
    a.lsl_imm(9, 8, 3)
    a.ldr_d_reg(2, 0, 9)
    a.fcmp_d(2, 0)
    a.b_cond("le", "qs_cmp_ij")
    a.sub_imm(8, 8, 1)
    a.b("qs_dec_j")
    a.label("qs_cmp_ij")
    a.cmp_reg(7, 8)
    a.b_cond("hi", "qs_part_done")
    a.str_d_reg(2, 0, 6)
    a.str_d_reg(1, 0, 9)
    a.add_imm(7, 7, 1)
    a.cbz(8, "qs_part_done")
    a.sub_imm(8, 8, 1)
    a.b("qs_part")
    a.label("qs_part_done")
    a.cmp_reg(2, 8)
    a.b_cond("hi", "qs_chk_right")
    a.mov_reg(4, 8)             # hi = j
    a.b("qs_outer")
    a.label("qs_chk_right")
    a.cmp_reg(2, 7)
    a.b_cond("lo", "qs_done")
    a.mov_reg(3, 7)             # lo = i
    a.b("qs_outer")
    a.label("qs_done")
    a.lsl_imm(6, 2, 3)
    a.ldr_d_reg(0, 0, 6)
    a.ret()

    # sort_lw_desc(x0 = LWPair* arr (16B each: {L, W}), x1 = n)
    # Iterative Hoare quicksort descending by L, stack at [x29, #F_QS_STK] (always push larger first -> O(log n) stack!)
    a.label("sort_lw_desc")
    a.cmp_imm(1, 2)
    a.b_cond("lo", "sld_ret")
    a.add_imm(10, 29, F_QS_STK)
    a.movz(11, 0)               # sp_idx = 0 (bytes)
    a.movz(3, 0)
    a.sub_imm(4, 1, 1)
    a.str_x(3, 10, 0)
    a.str_x(4, 10, 8)
    a.add_imm(11, 11, 16)

    a.label("sld_pop")
    a.cbz(11, "sld_ret")
    a.sub_imm(11, 11, 16)
    a.add_reg(12, 10, 11)
    a.ldr_x(3, 12, 0)           # lo
    a.ldr_x(4, 12, 8)           # hi
    a.label("sld_loop")
    a.cmp_reg(3, 4)
    a.b_cond("hs", "sld_pop")
    a.sub_reg(5, 4, 3)
    a.lsr_imm(5, 5, 1)
    a.add_reg(5, 3, 5)
    a.lsl_imm(6, 5, 4)
    a.ldr_d_reg(0, 0, 6)        # pivot = arr[mid].L
    a.mov_reg(7, 3)             # i = lo
    a.mov_reg(8, 4)             # j = hi
    a.label("sld_part")
    a.cmp_reg(7, 8)
    a.b_cond("hi", "sld_pdone")
    a.label("sld_inc_i")
    a.lsl_imm(6, 7, 4)
    a.ldr_d_reg(1, 0, 6)
    a.fcmp_d(1, 0)              # descending: keep while arr[i].L > pivot
    a.b_cond("le", "sld_dec_j")
    a.add_imm(7, 7, 1)
    a.b("sld_inc_i")
    a.label("sld_dec_j")
    a.lsl_imm(9, 8, 4)
    a.ldr_d_reg(2, 0, 9)
    a.fcmp_d(2, 0)              # descending: keep while arr[j].L < pivot
    a.b_cond("ge", "sld_swap")
    a.sub_imm(8, 8, 1)
    a.b("sld_dec_j")
    a.label("sld_swap")
    a.cmp_reg(7, 8)
    a.b_cond("hi", "sld_pdone")
    # Swap full 16B LWPair via Q regs!
    a.ldr_q_reg(1, 0, 6)
    a.ldr_q_reg(2, 0, 9)
    a.str_q_reg(2, 0, 6)
    a.str_q_reg(1, 0, 9)
    a.add_imm(7, 7, 1)
    a.cbz(8, "sld_pdone")
    a.sub_imm(8, 8, 1)
    a.b("sld_part")
    a.label("sld_pdone")
    # Left = [lo, j], Right = [i, hi]. Push larger onto stack, tail-loop on smaller!
    # Check if left has >1 elem and right has >1 elem
    a.sub_reg(5, 8, 3)          # left_span = j - lo (if lo < j)
    a.sub_reg(6, 4, 7)          # right_span = hi - i (if i < hi)
    a.cmp_reg(3, 8)
    a.b_cond("hs", "sld_only_right")
    a.cmp_reg(7, 4)
    a.b_cond("hs", "sld_only_left")
    # Both non-empty: compare spans
    a.cmp_reg(5, 6)
    a.b_cond("lo", "sld_push_right")
    # Left larger: push [lo, j], loop on [i, hi]
    a.add_reg(12, 10, 11)
    a.str_x(3, 12, 0)
    a.str_x(8, 12, 8)
    a.add_imm(11, 11, 16)
    a.mov_reg(3, 7)
    a.b("sld_loop")
    a.label("sld_push_right")
    a.add_reg(12, 10, 11)
    a.str_x(7, 12, 0)
    a.str_x(4, 12, 8)
    a.add_imm(11, 11, 16)
    a.mov_reg(4, 8)
    a.b("sld_loop")
    a.label("sld_only_left")
    a.mov_reg(4, 8)
    a.b("sld_loop")
    a.label("sld_only_right")
    a.cmp_reg(7, 4)
    a.b_cond("hs", "sld_pop")
    a.mov_reg(3, 7)
    a.b("sld_loop")
    a.label("sld_ret")
    a.ret()

    # write_checked_output: Rule #1 TOCTOU-free O_WRONLY|O_CREAT -> fstat64 -> alias check -> ftruncate(0) -> write loop -> checked close!
    # Inputs in frame: F_OUT_PATH, F_OUT_BUF, F_OUT_SIZE, F_ST_IN. Exits 3 on alias, 7 on I/O error, returns on success.
    a.label("write_checked_output")
    a.ldr_x(0, 29, F_OUT_PATH)
    a.movz(1, O_WRONLY_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.str_x(0, 29, F_OUT_FD)

    a.add_imm(1, 29, F_ST_OUT)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cs", "wco_close_exit_7")

    # Compare (st_dev, st_ino) against open in_fd's st_in BEFORE ftruncate!
    a.ldr_w(1, 29, F_ST_IN + STAT_ST_DEV_OFF)
    a.ldr_w(2, 29, F_ST_OUT + STAT_ST_DEV_OFF)
    a.cmp_w_reg(1, 2)
    a.b_cond("ne", "wco_not_alias")
    a.ldr_x(1, 29, F_ST_IN + STAT_ST_INO_OFF)
    a.ldr_x(2, 29, F_ST_OUT + STAT_ST_INO_OFF)
    a.cmp_reg(1, 2)
    a.b_cond("eq", "wco_alias_exit_3")

    a.label("wco_not_alias")
    a.ldr_x(0, 29, F_OUT_FD)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond("cs", "wco_close_exit_7")

    # Write loop handling partial writes & EINTR (4)
    a.ldr_x(19, 29, F_OUT_BUF)
    a.ldr_x(20, 29, F_OUT_SIZE)
    a.movz(21, 0)
    a.label("wco_wloop")
    a.cmp_reg(21, 20)
    a.b_cond("hs", "wco_wdone")
    a.ldr_x(0, 29, F_OUT_FD)
    a.add_reg(1, 19, 21)
    a.sub_reg(2, 20, 21)
    a.movz(16, SYS_WRITE)
    a.svc()
    a.b_cond("cc", "wco_wok")
    a.cmp_imm(0, 4)             # EINTR
    a.b_cond("eq", "wco_wloop")
    a.b("wco_close_exit_7")
    a.label("wco_wok")
    a.cbz(0, "wco_close_exit_7")
    a.add_reg(21, 21, 0)
    a.b("wco_wloop")

    a.label("wco_wdone")
    # Check SYS_CLOSE return code!
    a.ldr_x(0, 29, F_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.ret()

    a.label("wco_alias_exit_3")
    a.ldr_x(0, 29, F_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b("exit_3")

    a.label("wco_close_exit_7")
    a.ldr_x(0, 29, F_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b("exit_7")


# ============================================================================
# Probe Mode (CLMP)
# ============================================================================

def emit_probe_mode(a: AArch64Asm) -> None:
    a.label("run_probe_mode")
    a.ldr_x(19, 29, F_IN_BUF)
    a.ldr_x(20, 29, F_IN_SIZE)
    a.cmp_imm(20, 32)
    a.b_cond("lo", "exit_4")

    a.ldr_w(1, 19, 4)           # version
    a.cmp_imm(1, VERSION)
    a.b_cond("ne", "exit_4")
    a.ldr_w(21, 19, 8)          # op_id
    a.cmp_imm(21, 5)
    a.b_cond("hi", "exit_4")
    a.ldr_w(22, 19, 12)         # count
    a.cbz(22, "exit_4")
    a.mov_imm64(1, MAX_PROBE)
    a.cmp_reg(22, 1)
    a.b_cond("hi", "exit_4")
    a.ldr_x(1, 19, 16)
    a.cbnz(1, "exit_4")
    a.ldr_x(1, 19, 24)
    a.cbnz(1, "exit_4")

    a.lsl_imm(1, 22, 3)
    a.add_imm(1, 1, 32)
    a.cmp_reg(20, 1)
    a.b_cond("ne", "exit_4")

    # Check input finiteness
    a.add_imm(0, 19, 32)
    a.mov_reg(1, 22)
    a.bl("check_finite_array")
    a.cbnz(0, "exit_5")

    # Domain checks per op_id
    a.add_imm(23, 19, 32)       # x ptr
    a.movz(2, 0)
    a.ldr_const_d(8, "ZERO")
    a.ldr_const_d(9, "ONE")
    a.ldr_const_d(10, "EXP_MAX_PROBE")
    a.ldr_const_d(11, "TRIG_MAX_PROBE")
    a.label("prb_dom_loop")
    a.cmp_reg(2, 22)
    a.b_cond("hs", "prb_dom_ok")
    a.lsl_imm(3, 2, 3)
    a.ldr_d_reg(0, 23, 3)
    a.cbnz(21, "prb_dom_not0")
    a.fcmp_d(0, 8)
    a.b_cond("le", "exit_6")
    a.b("prb_dom_next")
    a.label("prb_dom_not0")
    a.cmp_imm(21, 1)
    a.b_cond("ne", "prb_dom_not1")
    a.fcmp_d(0, 10)
    a.b_cond("gt", "exit_6")
    a.b("prb_dom_next")
    a.label("prb_dom_not1")
    a.cmp_imm(21, 2)
    a.b_cond("eq", "prb_dom_trig")
    a.cmp_imm(21, 3)
    a.b_cond("ne", "prb_dom_not23")
    a.label("prb_dom_trig")
    a.fabs_d(1, 0)
    a.fcmp_d(1, 11)
    a.b_cond("gt", "exit_6")
    a.b("prb_dom_next")
    a.label("prb_dom_not23")
    a.cmp_imm(21, 5)
    a.b_cond("ne", "prb_dom_next")
    a.fcmp_d(0, 8)
    a.b_cond("le", "exit_6")
    a.fcmp_d(0, 9)
    a.b_cond("ge", "exit_6")
    a.label("prb_dom_next")
    a.add_imm(2, 2, 1)
    a.b("prb_dom_loop")

    a.label("prb_dom_ok")
    # Allocate private output buffer via anonymous mmap
    a.movz(0, 0)
    a.mov_reg(1, 20)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, 0xFFFFFFFFFFFFFFFF)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.str_x(0, 29, F_OUT_BUF)
    a.str_x(20, 29, F_OUT_SIZE)
    a.mov_reg(24, 0)            # out_buf
    a.add_imm(25, 24, 32)       # y ptr

    a.isb()
    a.mrs_cntvct(26)            # t0

    a.movz(27, 0)               # i = 0
    a.label("prb_loop")
    a.cmp_reg(27, 22)
    a.b_cond("hs", "prb_done")
    a.add_imm(1, 27, 1)
    a.cmp_reg(1, 22)
    a.b_cond("hs", "prb_tail")
    a.lsl_imm(2, 27, 3)
    a.ldr_q_reg(0, 23, 2)
    a.b("prb_dispatch")
    a.label("prb_tail")
    a.lsl_imm(2, 27, 3)
    a.add_reg(3, 23, 2)
    a.ld1r_2d(0, 3)

    a.label("prb_dispatch")
    a.cbnz(21, "prb_d1")
    a.bl("vec_log"); a.b("prb_store")
    a.label("prb_d1")
    a.cmp_imm(21, 1); a.b_cond("ne", "prb_d2")
    a.bl("vec_exp"); a.b("prb_store")
    a.label("prb_d2")
    a.cmp_imm(21, 2); a.b_cond("ne", "prb_d3")
    a.bl("vec_sincos"); a.b("prb_store")
    a.label("prb_d3")
    a.cmp_imm(21, 3); a.b_cond("ne", "prb_d4")
    a.bl("vec_sincos"); a.mov_16b(0, 1); a.b("prb_store")
    a.label("prb_d4")
    a.cmp_imm(21, 4); a.b_cond("ne", "prb_d5")
    a.bl("vec_phi"); a.b("prb_store")
    a.label("prb_d5")
    a.bl("vec_phi_inv")

    a.label("prb_store")
    a.lsl_imm(2, 27, 3)
    a.add_imm(1, 27, 1)
    a.cmp_reg(1, 22)
    a.b_cond("hs", "prb_store1")
    a.str_q_reg(0, 25, 2)
    a.add_imm(27, 27, 2)
    a.b("prb_loop")
    a.label("prb_store1")
    a.str_d_reg(0, 25, 2)
    a.add_imm(27, 27, 1)
    a.b("prb_loop")

    a.label("prb_done")
    a.isb()
    a.mrs_cntvct(0)
    a.sub_reg(0, 0, 26)
    a.bl("ticks_to_ns")
    a.mov_reg(26, 0)

    # Rule #3: Post-compute finiteness check on ALL probe outputs
    a.mov_reg(0, 25)
    a.mov_reg(1, 22)
    a.bl("check_finite_array")
    a.cbnz(0, "exit_6")

    a.mov_imm64(1, MAGIC_PROBE); a.str_w(1, 24, 0)
    a.movz(1, VERSION); a.str_w(1, 24, 4)
    a.str_w(21, 24, 8)
    a.str_w(22, 24, 12)
    a.str_x(26, 24, 16)
    a.str_x(XZR, 24, 24)

    a.bl("write_checked_output")
    a.ldr_x(0, 29, F_IN_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cs", "exit_2")
    a.movz(0, 0)
    a.movz(16, SYS_EXIT)
    a.svc()


# ============================================================================
# Stage 1: Exact Vasicek ASRF + 32-pt GL ES & 64-pt Composite GL UL
# ============================================================================

def emit_stage1_vasicek(a: AArch64Asm) -> None:
    a.label("stage1_vasicek")
    a.stp_x_pre(29, 30, SP, -16)

    # Compute z99, z999 via vec_phi_inv
    a.ldr_d(0, 29, F_A99)
    a.ldr_x(1, 29, F_A999)
    a.ins_d(0, 1, 1)
    a.bl("vec_phi_inv")
    a.str_d(0, 29, F_Z99)
    a.umov_x(1, 0, 1)
    a.str_x(1, 29, F_Z999)

    # Build zq99[32], wq99[32], zq999[32], wq999[32]
    # inv_tail99 -> F_TMP0, inv_tail999 -> F_TMP1
    a.ldr_const_d(1, "ONE")
    a.ldr_d(2, 29, F_A99); a.fsub_d(2, 1, 2); a.fdiv_d(2, 1, 2); a.str_d(2, 29, F_TMP0)
    a.ldr_d(3, 29, F_A999); a.fsub_d(3, 1, 3); a.fdiv_d(3, 1, 3); a.str_d(3, 29, F_TMP1)

    a.movz(19, 0)               # q = 0..15
    a.add_imm(20, 28, a.const_offsets["GL32_0"])
    a.label("s1_gl_init")
    a.cmp_imm(19, 16)
    a.b_cond("hs", "s1_gl_done")
    a.lsl_imm(1, 19, 4)         # q * 16
    a.ldr_q_reg(14, 20, 1)      # v14 = {x_q, w_q}
    a.umov_x(2, 14, 0); a.fmov_d_x(15, 2)   # d15 = x_q
    a.umov_x(3, 14, 1); a.fmov_d_x(16, 3)   # d16 = w_q
    a.ldr_const_d(17, "HALF_W")
    a.fmul_d(15, 15, 17)        # d15 = half_w * x_q
    a.fmul_d(16, 16, 17)
    a.ldr_const_d(18, "INV_SQRT2PI")
    a.fmul_d(16, 16, 18)        # d16 = half_w * w_q * INV_SQRT2PI

    # 99% pair: z_m = z99 + half_w - dx, z_p = z99 + half_w + dx
    a.ldr_d(18, 29, F_Z99); a.fadd_d(18, 18, 17)
    a.fsub_d(0, 18, 15)
    a.fadd_d(1, 18, 15)
    a.fmov_x_d(2, 1); a.ins_d(0, 1, 2)      # v0 = {z_m, z_p}
    a.mov_16b(19, 0)                        # v19 = {z_m, z_p} (preserved by vec_exp!)
    a.fmul_2d(0, 0, 0); a.ldr_const(1, "NEG_HALF"); a.fmul_2d(0, 0, 1)
    a.bl("vec_exp")
    a.ldr_d(1, 29, F_TMP0); a.fmul_d(1, 1, 16); a.dup_2d_elem0(1, 1)
    a.fmul_2d(0, 0, 1)
    a.lsl_imm(2, 19, 4)         # BUG AVOIDANCE: q is in x19, v19 is vector — fine!
    a.add_imm(3, 29, F_ZQ99); a.str_q_reg(19, 3, 2)
    a.add_imm(3, 29, F_WQ99); a.str_q_reg(0, 3, 2)

    # 99.9% pair
    a.ldr_d(18, 29, F_Z999); a.fadd_d(18, 18, 17)
    a.fsub_d(0, 18, 15)
    a.fadd_d(1, 18, 15)
    a.fmov_x_d(2, 1); a.ins_d(0, 1, 2)
    a.mov_16b(19, 0)
    a.fmul_2d(0, 0, 0); a.ldr_const(1, "NEG_HALF"); a.fmul_2d(0, 0, 1)
    a.bl("vec_exp")
    a.ldr_d(1, 29, F_TMP1); a.fmul_d(1, 1, 16); a.dup_2d_elem0(1, 1)
    a.fmul_2d(0, 0, 1)
    a.lsl_imm(2, 19, 4)
    a.add_imm(3, 29, F_ZQ999); a.str_q_reg(19, 3, 2)
    a.add_imm(3, 29, F_WQ999); a.str_q_reg(0, 3, 2)

    a.add_imm(19, 19, 1)
    a.b("s1_gl_init")

    a.label("s1_gl_done")
    # Zero portfolio accumulators in frame
    for slot in (F_VAS_EL, F_VAS_V99, F_VAS_V999, F_VAS_E99, F_VAS_E999):
        a.str_x(XZR, 29, slot)

    # Loop obligors 2-wide in NEON .2d!
    a.ldr_x(19, 29, F_N)        # N
    a.movz(20, 0)               # i = 0
    a.ldr_x(21, 29, F_C_PTR)
    a.ldr_x(22, 29, F_DB_PTR)
    a.ldr_x(23, 29, F_SRB_PTR)
    a.ldr_x(24, 29, F_IN_BUF)
    a.add_imm(24, 24, 128)
    a.add_reg(24, 24, 19, lsl=4)  # pd = in_buf + 128 + 2*N*8

    a.label("s1_ob_loop")
    a.cmp_reg(20, 19)
    a.b_cond("hs", "s1_ul_phase")
    a.lsl_imm(4, 20, 3)
    a.ldr_q_reg(22, 21, 4)      # v22 = c[i..i+1] (padded 0 if odd)
    a.ldr_q_reg(23, 22, 4)      # v23 = d_over_b[i..i+1]
    a.ldr_q_reg(24, 23, 4)      # v24 = sr_over_b[i..i+1]

    # Load pd safely (handle odd tail)
    a.ldr_d_reg(25, 24, 4)
    a.add_imm(5, 20, 1)
    a.cmp_reg(5, 19)
    a.b_cond("hs", "s1_pd_odd")
    a.lsl_imm(6, 5, 3)
    a.ldr_x_reg(7, 24, 6)
    a.ins_d(25, 1, 7)
    a.b("s1_pd_ok")
    a.label("s1_pd_odd")
    a.movz(7, 0); a.ins_d(25, 1, 7)
    a.label("s1_pd_ok")

    # vel = c * pd
    a.fmul_2d(25, 22, 25)       # v25 = vas_el_i

    # vvar99 = c * Phi(d/b + sr/b * z99)
    a.ldr_d(0, 29, F_Z99); a.dup_2d_elem0(0, 0)
    a.mov_16b(1, 23); a.fmla_2d(1, 24, 0); a.mov_16b(0, 1)
    a.bl("vec_phi")
    a.fmul_2d(26, 22, 0)        # v26 = vas_var99

    # vvar999 = c * Phi(d/b + sr/b * z999)
    a.ldr_d(0, 29, F_Z999); a.dup_2d_elem0(0, 0)
    a.mov_16b(1, 23); a.fmla_2d(1, 24, 0); a.mov_16b(0, 1)
    a.bl("vec_phi")
    a.fmul_2d(27, 22, 0)        # v27 = vas_var999

    # ES99 & ES999 via 32-pt GL (accumulators v28 = es99, v29 = es999!)
    a.ldr_const(28, "ZERO")
    a.ldr_const(29, "ZERO")
    a.movz(25, 0)               # q = 0..31
    a.label("s1_q_loop")
    a.cmp_imm(25, 32)
    a.b_cond("hs", "s1_q_done")
    a.lsl_imm(4, 25, 3)
    a.add_imm(5, 29, F_ZQ99); a.add_reg(5, 5, 4); a.ld1r_2d(0, 5)
    a.mov_16b(1, 23); a.fmla_2d(1, 24, 0); a.mov_16b(0, 1)
    a.bl("vec_phi")
    a.lsl_imm(4, 25, 3)
    a.add_imm(5, 29, F_WQ99); a.add_reg(5, 5, 4); a.ld1r_2d(1, 5)
    a.fmla_2d(28, 1, 0)

    a.lsl_imm(4, 25, 3)
    a.add_imm(5, 29, F_ZQ999); a.add_reg(5, 5, 4); a.ld1r_2d(0, 5)
    a.mov_16b(1, 23); a.fmla_2d(1, 24, 0); a.mov_16b(0, 1)
    a.bl("vec_phi")
    a.lsl_imm(4, 25, 3)
    a.add_imm(5, 29, F_WQ999); a.add_reg(5, 5, 4); a.ld1r_2d(1, 5)
    a.fmla_2d(29, 1, 0)

    a.add_imm(25, 25, 1)
    a.b("s1_q_loop")

    a.label("s1_q_done")
    a.fmul_2d(28, 22, 28)       # es99_i
    a.fmul_2d(29, 22, 29)       # es999_i

    # Store per-obligor arrays (handle odd tail cleanly) & accumulate portfolio totals
    a.lsl_imm(4, 20, 3)
    a.ldr_x(5, 29, F_VASEL_I)
    a.ldr_x(6, 29, F_VASV999_I)
    a.ldr_x(7, 29, F_VASES999_I)
    a.add_imm(8, 20, 1)
    a.cmp_reg(8, 19)
    a.b_cond("hs", "s1_st_odd")
    a.str_q_reg(25, 5, 4)
    a.str_q_reg(27, 6, 4)
    a.str_q_reg(29, 7, 4)
    a.faddp_d(25, 25); a.faddp_d(26, 26); a.faddp_d(27, 27); a.faddp_d(28, 28); a.faddp_d(29, 29)
    a.b("s1_acc_tot")
    a.label("s1_st_odd")
    a.str_d_reg(25, 5, 4)
    a.str_d_reg(27, 6, 4)
    a.str_d_reg(29, 7, 4)
    a.label("s1_acc_tot")
    for reg_v, slot in ((25, F_VAS_EL), (26, F_VAS_V99), (27, F_VAS_V999), (28, F_VAS_E99), (29, F_VAS_E999)):
        a.ldr_d(0, 29, slot); a.fadd_d(0, 0, reg_v); a.str_d(0, 29, slot)

    a.add_imm(20, 20, 2)
    a.b("s1_ob_loop")

    # 64-pt composite Gauss-Legendre on [-8.5, 0] U [0, 8.5] for exact ASRF UL
    a.label("s1_ul_phase")
    a.str_x(XZR, 29, F_TMP2)    # e_l2 = 0.0
    a.movz(25, 0)               # q = 0..63 (bit 5 = half, bits 4..1 = gl_idx 0..15, bit 0 = sgn)
    a.add_imm(26, 28, a.const_offsets["GL32_0"])
    a.label("s1_ul_q")
    a.cmp_imm(25, 64)
    a.b_cond("hs", "s1_ul_done")
    a.lsr_imm(4, 25, 1)
    a.movz(5, 15); a.and_reg(4, 4, 5)       # gl_idx = (q >> 1) & 15
    a.lsl_imm(4, 4, 4)
    a.ldr_q_reg(14, 26, 4)                  # {x_q, w_q}
    a.umov_x(5, 14, 0); a.fmov_d_x(20, 5)   # x_q
    a.umov_x(5, 14, 1); a.fmov_d_x(26, 5)   # w_q (in v26 >= v22, preserved by vec_phi/vec_exp_2x!)
    a.ldr_const_d(22, "HALF_W")
    a.fmul_d(20, 20, 22)                    # dx = half_w * x_q
    a.fmul_d(26, 26, 22)
    a.ldr_const_d(23, "INV_SQRT2PI")
    a.fmul_d(26, 26, 23)                    # w_base
    # ctr = -4.25 if bit5==0 else +4.25
    a.tbz(25, 5, "s1_ul_negctr")
    a.ldr_const_d(23, "HALF_W")
    a.b("s1_ul_sgn")
    a.label("s1_ul_negctr")
    a.ldr_const_d(23, "NEG_HALF_W")
    a.label("s1_ul_sgn")
    a.tbnz(25, 0, "s1_ul_plus")
    a.fsub_d(20, 23, 20)
    a.b("s1_ul_eval")
    a.label("s1_ul_plus")
    a.fadd_d(20, 23, 20)

    a.label("s1_ul_eval")
    # d20 = z, compute w = w_base * exp(-0.5*z^2) -> d26 (preserved across vec_phi!)
    a.dup_2d_elem0(24, 20)                  # v24 = {z, z}
    a.fmul_2d(0, 24, 24); a.ldr_const(1, "NEG_HALF"); a.fmul_2d(0, 0, 1)
    a.bl("vec_exp")
    a.fmul_d(26, 26, 0)                     # d26 = w

    # Lz = sum_i c[i] * Phi(d/b + sr/b * z) in NEON .2d (acc in v25)
    a.ldr_const(25, "ZERO")
    a.movz(20, 0)
    a.ldr_x(19, 29, F_N)
    a.ldr_x(21, 29, F_C_PTR)
    a.ldr_x(22, 29, F_DB_PTR)
    a.ldr_x(23, 29, F_SRB_PTR)
    a.label("s1_ul_ob")
    a.cmp_reg(20, 19)
    a.b_cond("hs", "s1_ul_ob_done")
    a.lsl_imm(4, 20, 3)
    a.ldr_q_reg(0, 22, 4)
    a.ldr_q_reg(1, 23, 4)
    a.fmla_2d(0, 1, 24)
    a.bl("vec_phi")
    a.lsl_imm(4, 20, 3)
    a.ldr_q_reg(1, 21, 4)
    a.fmla_2d(25, 1, 0)
    a.add_imm(20, 20, 2)
    a.b("s1_ul_ob")

    a.label("s1_ul_ob_done")
    a.faddp_d(25, 25)
    a.fmul_d(25, 25, 25)
    a.fmul_d(25, 25, 26)
    a.ldr_d(0, 29, F_TMP2); a.fadd_d(0, 0, 25); a.str_d(0, 29, F_TMP2)

    a.add_imm(25, 25, 1)
    a.b("s1_ul_q")

    a.label("s1_ul_done")
    a.ldr_d(0, 29, F_TMP2)
    a.ldr_d(1, 29, F_VAS_EL)
    a.fmul_d(1, 1, 1)
    a.fsub_d(0, 0, 1)
    a.ldr_const_d(2, "ZERO")
    a.fmax_d(0, 0, 2)
    a.fsqrt_d(0, 0)
    a.str_d(0, 29, F_VAS_UL)

    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


# ============================================================================
# Stage 2: 8-Scenario-Tiled NEON Multi-Factor Gaussian Copula MC + Euler RC
# ============================================================================

def emit_stage2_mc(a: AArch64Asm) -> None:
    a.label("stage2_mc")
    a.stp_x_pre(29, 30, SP, -16)

    # Zero sums: F_TMP0=sum_L, F_TMP1=sum_L2, F_TMP2=sum_Lx, F_TMP3=n_x (u64)
    for slot in (F_TMP0, F_TMP1, F_TMP2, F_TMP3):
        a.str_x(XZR, 29, slot)

    a.movz(19, 0)               # m = 0; step 8
    a.label("mc_tile_loop")
    a.ldr_x(1, 29, F_N_MC)
    a.cmp_reg(19, 1)
    a.b_cond("hs", "mc_pass1_done")

    # Seed 4 Xoshiro2d states (8 scenarios m..m+7) at [x29, #F_MC_XO + p*64]
    a.movz(20, 0)               # p = 0..3
    a.label("mc_seed_loop")
    a.cmp_imm(20, 4)
    a.b_cond("hs", "mc_seed_done")
    a.add_imm(0, 29, F_MC_XO)
    a.add_reg(0, 0, 20, lsl=6)
    a.ldr_x(1, 29, F_SEED)
    a.movz(2, 0)                # STAGE_TAG_MC = 0
    a.add_reg(3, 19, 20, lsl=1) # m + 2*p
    a.bl("seed_xoshiro2d")
    a.add_imm(20, 20, 1)
    a.b("mc_seed_loop")

    a.label("mc_seed_done")
    # Draw K systematic factors into F_MC_Z[k][0..3] (64 B per factor k)
    a.ldr_x(21, 29, F_K)
    a.movz(20, 0)               # k = 0; step 2
    a.label("mc_z_loop")
    a.cmp_reg(20, 21)
    a.b_cond("hs", "mc_z_done")
    # Pipes 0, 1
    a.add_imm(0, 29, F_MC_XO)
    a.bl("bm_pair_2x")          # v0=z0_p0, v1=z1_p0, v2=z0_p1, v3=z1_p1
    a.add_imm(4, 29, F_MC_Z)
    a.add_reg(4, 4, 20, lsl=6)
    a.stp_q(0, 2, 4, 0)
    a.add_imm(5, 20, 1)
    a.cmp_reg(5, 21)
    a.b_cond("hs", "mc_z_p23")
    a.stp_q(1, 3, 4, 64)
    a.label("mc_z_p23")
    a.add_imm(0, 29, F_MC_XO + 128)
    a.bl("bm_pair_2x")
    a.add_imm(4, 29, F_MC_Z)
    a.add_reg(4, 4, 20, lsl=6)
    a.stp_q(0, 2, 4, 32)
    a.add_imm(5, 20, 1)
    a.cmp_reg(5, 21)
    a.b_cond("hs", "mc_z_next")
    a.stp_q(1, 3, 4, 96)
    a.label("mc_z_next")
    a.add_imm(20, 20, 2)
    a.b("mc_z_loop")

    a.label("mc_z_done")
    # Initialize 4 PERMANENT NEON loss accumulators in v28, v29, v30, v31!
    a.ldr_const(28, "ZERO")
    a.ldr_const(29, "ZERO")
    a.ldr_const(30, "ZERO")
    a.ldr_const(31, "ZERO")

    # Preload pointers for hot obligor-pair loop
    a.ldr_x(20, 29, F_N)        # N
    a.ldr_x(22, 29, F_C_PTR)    # c
    a.ldr_x(23, 29, F_DB_PTR)   # d_over_b
    a.ldr_x(24, 29, F_AT_PTR)   # a_tilde (obligor-major: K doubles per obligor!)
    a.lsl_imm(25, 21, 3)        # K * 8 bytes stride per obligor
    a.movz(26, 0)               # i = 0; step 2

    a.label("mc_ob_loop")
    a.cmp_reg(26, 20)
    a.b_cond("hs", "mc_ob_done")

    # ---- Pipes 0 & 1 (v28, v29) ----
    a.add_imm(0, 29, F_MC_XO)
    a.bl("bm_pair_2x")          # v0=e0_p0, v1=e1_p0, v2=e0_p1, v3=e1_p1

    # Obligor i on pipes 0 & 1
    a.lsl_imm(4, 26, 3)
    a.add_reg(5, 23, 4); a.ld1r_2d(4, 5)        # d_over_b[i]
    a.mov_16b(5, 4)
    a.add_reg(6, 22, 4); a.ld1r_2d(6, 6)        # c[i]
    a.mov_reg(7, 24)                            # a_tilde + i*K
    a.add_imm(8, 29, F_MC_Z)                    # Z[0][0..1]
    a.mov_reg(9, 21)                            # k_rem = K
    a.label("mc_k0a")
    a.ld1r_2d(7, 7)                             # a_tilde[i, k]
    a.ldp_q(8, 9, 8, 0)                         # Z[k][0], Z[k][1]
    a.fmls_2d(4, 7, 8)
    a.fmls_2d(5, 7, 9)
    a.add_imm(7, 7, 8)
    a.add_imm(8, 8, 64)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, "mc_k0a")
    a.fcmge_2d(4, 4, 0); a.fcmge_2d(5, 5, 2)
    a.and_16b(4, 4, 6); a.and_16b(5, 5, 6)
    a.fadd_2d(28, 28, 4); a.fadd_2d(29, 29, 5)

    # Obligor i+1 on pipes 0 & 1 (if i+1 < N)
    a.add_imm(10, 26, 1)
    a.cmp_reg(10, 20)
    a.b_cond("hs", "mc_p23_ob")
    a.lsl_imm(4, 10, 3)
    a.add_reg(5, 23, 4); a.ld1r_2d(4, 5)        # d_over_b[i+1]
    a.mov_16b(5, 4)
    a.add_reg(6, 22, 4); a.ld1r_2d(6, 6)        # c[i+1]
    a.add_reg(7, 24, 25)                        # a_tilde + (i+1)*K
    a.add_imm(8, 29, F_MC_Z)
    a.mov_reg(9, 21)
    a.label("mc_k1a")
    a.ld1r_2d(7, 7)
    a.ldp_q(8, 9, 8, 0)
    a.fmls_2d(4, 7, 8)
    a.fmls_2d(5, 7, 9)
    a.add_imm(7, 7, 8)
    a.add_imm(8, 8, 64)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, "mc_k1a")
    a.fcmge_2d(4, 4, 1); a.fcmge_2d(5, 5, 3)
    a.and_16b(4, 4, 6); a.and_16b(5, 5, 6)
    a.fadd_2d(28, 28, 4); a.fadd_2d(29, 29, 5)

    # ---- Pipes 2 & 3 (v30, v31) ----
    a.label("mc_p23_ob")
    a.add_imm(0, 29, F_MC_XO + 128)
    a.bl("bm_pair_2x")          # v0=e0_p2, v1=e1_p2, v2=e0_p3, v3=e1_p3

    # Obligor i on pipes 2 & 3
    a.lsl_imm(4, 26, 3)
    a.add_reg(5, 23, 4); a.ld1r_2d(4, 5)
    a.mov_16b(5, 4)
    a.add_reg(6, 22, 4); a.ld1r_2d(6, 6)
    a.mov_reg(7, 24)
    a.add_imm(8, 29, F_MC_Z + 32)               # Z[0][2..3]
    a.mov_reg(9, 21)
    a.label("mc_k0b")
    a.ld1r_2d(7, 7)
    a.ldp_q(8, 9, 8, 0)
    a.fmls_2d(4, 7, 8)
    a.fmls_2d(5, 7, 9)
    a.add_imm(7, 7, 8)
    a.add_imm(8, 8, 64)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, "mc_k0b")
    a.fcmge_2d(4, 4, 0); a.fcmge_2d(5, 5, 2)
    a.and_16b(4, 4, 6); a.and_16b(5, 5, 6)
    a.fadd_2d(30, 30, 4); a.fadd_2d(31, 31, 5)

    # Obligor i+1 on pipes 2 & 3
    a.add_imm(10, 26, 1)
    a.cmp_reg(10, 20)
    a.b_cond("hs", "mc_ob_next")
    a.lsl_imm(4, 10, 3)
    a.add_reg(5, 23, 4); a.ld1r_2d(4, 5)
    a.mov_16b(5, 4)
    a.add_reg(6, 22, 4); a.ld1r_2d(6, 6)
    a.add_reg(7, 24, 25)
    a.add_imm(8, 29, F_MC_Z + 32)
    a.mov_reg(9, 21)
    a.label("mc_k1b")
    a.ld1r_2d(7, 7)
    a.ldp_q(8, 9, 8, 0)
    a.fmls_2d(4, 7, 8)
    a.fmls_2d(5, 7, 9)
    a.add_imm(7, 7, 8)
    a.add_imm(8, 8, 64)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, "mc_k1b")
    a.fcmge_2d(4, 4, 1); a.fcmge_2d(5, 5, 3)
    a.and_16b(4, 4, 6); a.and_16b(5, 5, 6)
    a.fadd_2d(30, 30, 4); a.fadd_2d(31, 31, 5)

    a.label("mc_ob_next")
    a.add_reg(24, 24, 25, lsl=1)                # a_tilde += 2*K*8
    a.add_imm(26, 26, 2)
    a.b("mc_ob_loop")

    # Store 8 scenario losses to L_raw & L_work and update sums
    a.label("mc_ob_done")
    a.ldr_x(4, 29, F_LRAW_PTR); a.add_reg(4, 4, 19, lsl=3)
    a.ldr_x(5, 29, F_LWRK_PTR); a.add_reg(5, 5, 19, lsl=3)
    a.stp_q(28, 29, 4, 0); a.stp_q(30, 31, 4, 32)
    a.stp_q(28, 29, 5, 0); a.stp_q(30, 31, 5, 32)

    # Vectorized sum_L & sum_L2 across the 8 scenarios!
    a.fadd_2d(0, 28, 29); a.fadd_2d(1, 30, 31); a.fadd_2d(0, 0, 1); a.faddp_d(0, 0)
    a.ldr_d(2, 29, F_TMP0); a.fadd_d(2, 2, 0); a.str_d(2, 29, F_TMP0)
    a.fmul_2d(0, 28, 28); a.fmla_2d(0, 29, 29); a.fmla_2d(0, 30, 30); a.fmla_2d(0, 31, 31)
    a.faddp_d(0, 0)
    a.ldr_d(2, 29, F_TMP1); a.fadd_d(2, 2, 0); a.str_d(2, 29, F_TMP1)

    # Tail threshold L > is_threshold (vectorized mask check!)
    a.ldr_d(3, 29, F_XTHRESH); a.dup_2d_elem0(3, 3)
    a.fcmgt_2d(4, 28, 3); a.fcmgt_2d(5, 29, 3); a.fcmgt_2d(6, 30, 3); a.fcmgt_2d(7, 31, 3)
    a.orr_16b(8, 4, 5); a.orr_16b(9, 6, 7); a.orr_16b(8, 8, 9)
    a.umov_x(6, 8, 0); a.umov_x(7, 8, 1); a.orr_reg(6, 6, 7)
    a.cbz(6, "mc_tile_next")
    # At least one hit: sum masked Lx & count hits
    a.and_16b(10, 28, 4); a.and_16b(11, 29, 5); a.and_16b(12, 30, 6); a.and_16b(13, 31, 7)
    a.fadd_2d(10, 10, 11); a.fadd_2d(12, 12, 13); a.fadd_2d(10, 10, 12); a.faddp_d(10, 10)
    a.ldr_d(2, 29, F_TMP2); a.fadd_d(2, 2, 10); a.str_d(2, 29, F_TMP2)
    a.ldr_const(14, "U64_ONE")
    a.and_16b(4, 4, 14); a.and_16b(5, 5, 14); a.and_16b(6, 6, 14); a.and_16b(7, 7, 14)
    a.add_2d(4, 4, 5); a.add_2d(6, 6, 7); a.add_2d(4, 4, 6)
    a.umov_x(6, 4, 0); a.umov_x(7, 4, 1); a.add_reg(6, 6, 7)
    a.ldr_x(8, 29, F_TMP3); a.add_reg(8, 8, 6); a.str_x(8, 29, F_TMP3)

    a.label("mc_tile_next")
    a.add_imm(19, 19, 8)
    a.b("mc_tile_loop")

    # --- Pass 1 summary + Quickselect VaR_99 & VaR_999 ---
    a.label("mc_pass1_done")
    a.ldr_x(19, 29, F_N_MC)
    a.ucvtf_d_x(10, 19)         # d10 = float(M)
    a.ldr_d(0, 29, F_TMP0); a.fdiv_d(0, 0, 10); a.str_d(0, 29, F_MC_EL)
    a.ldr_d(1, 29, F_TMP1); a.fdiv_d(1, 1, 10)
    a.fmul_d(2, 0, 0); a.fsub_d(1, 1, 2)
    a.ldr_const_d(3, "ZERO"); a.fmax_d(1, 1, 3); a.fsqrt_d(1, 1); a.str_d(1, 29, F_MC_UL)

    # Tail prob x, SE, ES_x
    a.ldr_x(20, 29, F_TMP3)     # n_x
    a.ucvtf_d_x(4, 20); a.fdiv_d(5, 4, 10); a.str_d(5, 29, F_MC_PX)
    a.ldr_const_d(6, "ONE"); a.fsub_d(6, 6, 5); a.fmul_d(6, 6, 5); a.fdiv_d(6, 6, 10)
    a.fmax_d(6, 6, 3); a.fsqrt_d(6, 6); a.str_d(6, 29, F_MC_SEX)
    a.cbz(20, "mc_no_x")
    a.ldr_d(7, 29, F_TMP2); a.fdiv_d(7, 7, 4); a.str_d(7, 29, F_MC_ESX)
    a.b("mc_qs_var")
    a.label("mc_no_x")
    a.str_x(XZR, 29, F_MC_ESX)

    a.label("mc_qs_var")
    # k99 = min(floor(alpha_99 * M), M - 1)
    a.ldr_d(0, 29, F_A99); a.fmul_d(0, 0, 10); a.fcvtzu_x_d(2, 0)
    a.sub_imm(3, 19, 1)
    a.cmp_reg(2, 3); a.b_cond("ls", "mc_k99_ok"); a.mov_reg(2, 3)
    a.label("mc_k99_ok")
    a.ldr_x(0, 29, F_LWRK_PTR); a.mov_reg(1, 19)
    a.bl("quickselect_f64")
    a.str_d(0, 29, F_MC_V99)

    a.ldr_x(19, 29, F_N_MC); a.ucvtf_d_x(10, 19)
    a.ldr_d(0, 29, F_A999); a.fmul_d(0, 0, 10); a.fcvtzu_x_d(2, 0)
    a.sub_imm(3, 19, 1)
    a.cmp_reg(2, 3); a.b_cond("ls", "mc_k999_ok"); a.mov_reg(2, 3)
    a.label("mc_k999_ok")
    a.ldr_x(0, 29, F_LWRK_PTR); a.mov_reg(1, 19)
    a.bl("quickselect_f64")
    a.str_d(0, 29, F_MC_V999)

    # --- Exact Acerbi-Tasche (2002) discrete ES & boundary-tie proration ---
    # Linear scan over L_raw[0..M-1] counting strict exceedances (L > VaR) & ties (L == VaR)
    # for both 99% and 99.9%.
    a.ldr_x(19, 29, F_N_MC)
    a.ldr_x(20, 29, F_LRAW_PTR)
    a.ldr_d(10, 29, F_MC_V99)
    a.ldr_d(11, 29, F_MC_V999)
    a.ldr_const_d(12, "ZERO")   # sum_gt99
    a.ldr_const_d(13, "ZERO")   # sum_gt999
    a.movz(21, 0)               # n99_gt
    a.movz(22, 0)               # n99_eq
    a.movz(23, 0)               # n999_gt
    a.movz(24, 0)               # n999_eq
    a.movz(25, 0)               # m = 0..M-1
    a.label("mc_at_scan")
    a.cmp_reg(25, 19)
    a.b_cond("hs", "mc_at_calc")
    a.lsl_imm(2, 25, 3)
    a.ldr_d_reg(0, 20, 2)
    a.fcmp_d(0, 10)
    a.b_cond("lt", "mc_at_next")
    a.b_cond("eq", "mc_at_eq99")
    a.add_imm(21, 21, 1)
    a.fadd_d(12, 12, 0)
    a.b("mc_at_chk999")
    a.label("mc_at_eq99")
    a.add_imm(22, 22, 1)
    a.label("mc_at_chk999")
    a.fcmp_d(0, 11)
    a.b_cond("lt", "mc_at_next")
    a.b_cond("eq", "mc_at_eq999")
    a.add_imm(23, 23, 1)
    a.fadd_d(13, 13, 0)
    a.b("mc_at_next")
    a.label("mc_at_eq999")
    a.add_imm(24, 24, 1)
    a.label("mc_at_next")
    a.add_imm(25, 25, 1)
    a.b("mc_at_scan")

    a.label("mc_at_calc")
    # Compute (theta99, eff99, mc_es_99) -> (F_TMP4, F_TMP5, F_MC_E99)
    # and     (theta999, eff999, mc_es_999) -> (F_TMP6, F_TMP7, F_MC_E999)
    a.ucvtf_d_x(14, 19)         # d14 = float(M)
    a.ldr_const_d(15, "ONE")
    a.ldr_const_d(16, "ZERO")

    # 99%: rem = clamp(M*(1 - a99) - n_gt, 0, n_eq)
    a.ldr_d(0, 29, F_A99); a.fsub_d(0, 15, 0); a.fmul_d(0, 0, 14)   # d0 = M*(1-a99)
    a.ucvtf_d_x(1, 21)          # d1 = n99_gt
    a.ucvtf_d_x(2, 22)          # d2 = n99_eq
    a.fsub_d(3, 0, 1); a.fmax_d(3, 3, 16); a.fmin_d(3, 3, 2)        # d3 = rem99
    a.fadd_d(4, 1, 3)           # d4 = eff99 = n99_gt + rem99
    a.str_d(4, 29, F_TMP5)
    a.cbz(22, "mc_at_th99_z")
    a.fdiv_d(5, 3, 2); a.str_d(5, 29, F_TMP4); a.b("mc_at_es99")
    a.label("mc_at_th99_z")
    a.str_x(XZR, 29, F_TMP4)
    a.label("mc_at_es99")
    a.fcmp_d_zero(4); a.b_cond("le", "mc_at_es99_z")
    a.fmul_d(6, 3, 10); a.fadd_d(6, 6, 12); a.fdiv_d(6, 6, 4); a.str_d(6, 29, F_MC_E99)
    a.b("mc_at_do999")
    a.label("mc_at_es99_z")
    a.str_x(XZR, 29, F_MC_E99)

    # 99.9%: rem = clamp(M*(1 - a999) - n_gt, 0, n_eq)
    a.label("mc_at_do999")
    a.ldr_d(0, 29, F_A999); a.fsub_d(0, 15, 0); a.fmul_d(0, 0, 14)
    a.ucvtf_d_x(1, 23)          # d1 = n999_gt
    a.ucvtf_d_x(2, 24)          # d2 = n999_eq
    a.fsub_d(3, 0, 1); a.fmax_d(3, 3, 16); a.fmin_d(3, 3, 2)        # d3 = rem999
    a.fadd_d(4, 1, 3)           # d4 = eff999 = n999_gt + rem999
    a.str_d(4, 29, F_TMP7)
    a.cbz(24, "mc_at_th999_z")
    a.fdiv_d(5, 3, 2); a.str_d(5, 29, F_TMP6); a.b("mc_at_es999")
    a.label("mc_at_th999_z")
    a.str_x(XZR, 29, F_TMP6)
    a.label("mc_at_es999")
    a.fcmp_d_zero(4); a.b_cond("le", "mc_at_es999_z")
    a.fmul_d(6, 3, 11); a.fadd_d(6, 6, 13); a.fdiv_d(6, 6, 4); a.str_d(6, 29, F_MC_E999)
    a.b("mc_pass2_start")
    a.label("mc_at_es999_z")
    a.str_x(XZR, 29, F_MC_E999)

    # --- Pass 2: Tail-only replay (2-scenario pairs) with exact boundary-prorated Euler weights ---
    # v20 = {var99, var99}, v21 = {var999, var999}, v24 = {theta99, theta99}, v25 = {theta999, theta999}
    # (all v20..v25 preserved by bm_pair_1x which preserves v16..v31!)
    a.label("mc_pass2_start")
    a.ldr_d(20, 29, F_MC_V99); a.dup_2d_elem0(20, 20)
    a.ldr_d(21, 29, F_MC_V999); a.dup_2d_elem0(21, 21)
    a.ldr_d(24, 29, F_TMP4); a.dup_2d_elem0(24, 24)
    a.ldr_d(25, 29, F_TMP6); a.dup_2d_elem0(25, 25)

    a.movz(19, 0)               # m = 0; step 2
    a.label("mc2_loop")
    a.ldr_x(1, 29, F_N_MC)
    a.cmp_reg(19, 1)
    a.b_cond("hs", "mc2_done")
    a.ldr_x(2, 29, F_LRAW_PTR)
    a.lsl_imm(3, 19, 3)
    a.ldr_q_reg(0, 2, 3)        # {L[m], L[m+1]}
    a.fcmge_2d(1, 0, 20)        # ge99 = (L >= var99)
    a.umov_x(4, 1, 0); a.umov_x(5, 1, 1); a.orr_reg(6, 4, 5)
    a.cbz(6, "mc2_next")

    # Build exact Acerbi-Tasche per-scenario weights in v22 (w99) & v23 (w999):
    # w = 1.0 if L > var, theta if L == var, 0.0 if L < var (branchless!)
    a.ldr_const(6, "ONE")
    a.fcmgt_2d(2, 0, 20)        # gt99
    a.eor_16b(3, 1, 2)          # eq99 = ge99 ^ gt99
    a.and_16b(3, 3, 24)         # eq99 ? theta99 : 0.0
    a.mov_16b(22, 2)
    a.bsl_16b(22, 6, 3)         # v22 = {w99_0, w99_1}

    a.fcmge_2d(1, 0, 21)        # ge999
    a.fcmgt_2d(2, 0, 21)        # gt999
    a.eor_16b(3, 1, 2)          # eq999
    a.and_16b(3, 3, 25)         # eq999 ? theta999 : 0.0
    a.mov_16b(23, 2)
    a.bsl_16b(23, 6, 3)         # v23 = {w999_0, w999_1}

    # Seed single Xoshiro2d at F_MC_XO
    a.add_imm(0, 29, F_MC_XO)
    a.ldr_x(1, 29, F_SEED)
    a.movz(2, 0)
    a.mov_reg(3, 19)
    a.bl("seed_xoshiro2d")

    # Draw K factors into F_MC_Z[k*16]
    a.ldr_x(21, 29, F_K)
    a.movz(20, 0)
    a.label("mc2_z_loop")
    a.cmp_reg(20, 21)
    a.b_cond("hs", "mc2_z_done")
    a.add_imm(0, 29, F_MC_XO)
    a.bl("bm_pair_1x")          # preserves v16..v31!
    a.add_imm(4, 29, F_MC_Z)
    a.add_reg(4, 4, 20, lsl=4)
    a.str_q(0, 4, 0)
    a.add_imm(5, 20, 1)
    a.cmp_reg(5, 21)
    a.b_cond("hs", "mc2_z_next")
    a.str_q(1, 4, 16)
    a.label("mc2_z_next")
    a.add_imm(20, 20, 2)
    a.b("mc2_z_loop")

    a.label("mc2_z_done")
    # Replay obligor pairs & accumulate exact prorated Euler RC into mc_rc_es99_i, mc_rc_es999_i
    a.ldr_x(20, 29, F_N)
    a.ldr_x(22, 29, F_C_PTR)
    a.ldr_x(23, 29, F_DB_PTR)
    a.ldr_x(24, 29, F_AT_PTR)
    a.lsl_imm(25, 21, 3)
    a.movz(26, 0)               # i = 0; step 2
    a.label("mc2_ob_loop")
    a.cmp_reg(26, 20)
    a.b_cond("hs", "mc2_next")
    a.add_imm(0, 29, F_MC_XO)
    a.bl("bm_pair_1x")          # v0=e0, v1=e1 (preserves v20..v25!)
    a.mov_16b(16, 0); a.mov_16b(17, 1)

    for sub in (0, 1):
        lbl_k = a.uid("mc2_k")
        lbl_done_sub = a.uid("mc2_sub_done")
        if sub == 1:
            a.add_imm(10, 26, 1)
            a.cmp_reg(10, 20)
            a.b_cond("hs", "mc2_ob_next")
        else:
            a.mov_reg(10, 26)
        a.lsl_imm(4, 10, 3)
        a.add_reg(5, 23, 4); a.ld1r_2d(4, 5)        # d_over_b
        a.mov_reg(7, 24)
        if sub == 1:
            a.add_reg(7, 7, 25)
        a.add_imm(8, 29, F_MC_Z)
        a.mov_reg(9, 21)
        a.label(lbl_k)
        a.ld1r_2d(5, 7)
        a.ldr_q(6, 8, 0)
        a.fmls_2d(4, 5, 6)
        a.add_imm(7, 7, 8); a.add_imm(8, 8, 16)
        a.sub_imm(9, 9, 1); a.cbnz(9, lbl_k)

        a.fcmge_2d(4, 4, 16 if sub == 0 else 17)    # hit mask
        a.and_16b(5, 4, 22); a.faddp_d(5, 5)        # d5 = hit_w99_sum
        a.and_16b(6, 4, 23); a.faddp_d(6, 6)        # d6 = hit_w999_sum
        a.lsl_imm(4, 10, 3)
        a.ldr_d_reg(7, 22, 4)                       # d7 = c[idx]
        a.fmul_d(5, 5, 7)
        a.ldr_x(8, 29, F_MCRC99_I); a.ldr_d_reg(9, 8, 4); a.fadd_d(9, 9, 5); a.str_d_reg(9, 8, 4)
        a.fmul_d(6, 6, 7)
        a.ldr_x(8, 29, F_MCRC999_I); a.ldr_d_reg(9, 8, 4); a.fadd_d(9, 9, 6); a.str_d_reg(9, 8, 4)
        a.label(lbl_done_sub)

    a.label("mc2_ob_next")
    a.add_reg(24, 24, 25, lsl=1)
    a.add_imm(26, 26, 2)
    a.b("mc2_ob_loop")

    a.label("mc2_next")
    a.add_imm(19, 19, 2)
    a.b("mc2_loop")

    # Normalize mc_rc_es99_i by eff99 (F_TMP5) and mc_rc_es999_i by eff999 (F_TMP7)
    a.label("mc2_done")
    a.ldr_const_d(12, "ONE")
    a.ldr_d(10, 29, F_TMP5)     # eff99
    a.fcmp_d_zero(10); a.b_cond("le", "mc2_z99")
    a.fdiv_d(10, 12, 10); a.b("mc2_chk999")
    a.label("mc2_z99")
    a.ldr_const_d(10, "ZERO")
    a.label("mc2_chk999")
    a.ldr_d(11, 29, F_TMP7)     # eff999
    a.fcmp_d_zero(11); a.b_cond("le", "mc2_z999")
    a.fdiv_d(11, 12, 11); a.b("mc2_norm_rc")
    a.label("mc2_z999")
    a.ldr_const_d(11, "ZERO")

    a.label("mc2_norm_rc")
    a.ldr_x(21, 29, F_N)
    a.ldr_x(22, 29, F_MCRC99_I)
    a.ldr_x(23, 29, F_MCRC999_I)
    a.ldr_const_d(14, "ZERO"); a.ldr_const_d(15, "ZERO")
    a.movz(24, 0)
    a.label("mc2_nloop")
    a.cmp_reg(24, 21)
    a.b_cond("hs", "mc2_ndone")
    a.lsl_imm(4, 24, 3)
    a.ldr_d_reg(0, 22, 4); a.fmul_d(0, 0, 10); a.str_d_reg(0, 22, 4); a.fadd_d(14, 14, 0)
    a.ldr_d_reg(1, 23, 4); a.fmul_d(1, 1, 11); a.str_d_reg(1, 23, 4); a.fadd_d(15, 15, 1)
    a.add_imm(24, 24, 1)
    a.b("mc2_nloop")
    a.label("mc2_ndone")
    a.str_d(14, 29, F_MC_RC99_SUM)
    a.str_d(15, 29, F_MC_RC999_SUM)

    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


# ============================================================================
# Stage 3: Glasserman-Li (2005) Two-Step Importance Sampling
# (4-Obligor Interleaved NEON Newton-Raphson + 2-Scenario Parallel NEON Draws!)
# ============================================================================

def emit_stage3_is(a: AArch64Asm) -> None:
    a.label("stage3_is")
    a.stp_x_pre(29, 30, SP, -16)

    # Precompute half_mu2 = 0.5 * sum(mu_k^2) and theta_max = 50 / max(c_max, 1e-12)
    a.ldr_x(19, 29, F_K)
    a.ldr_const_d(0, "ZERO")
    a.movz(2, 0)
    a.label("is_mu2_loop")
    a.cmp_reg(2, 19)
    a.b_cond("hs", "is_mu2_done")
    a.lsl_imm(3, 2, 3)
    a.add_imm(4, 29, F_IS_MU); a.ldr_d_reg(1, 4, 3)
    a.fmul_d(1, 1, 1); a.fadd_d(0, 0, 1)
    a.add_imm(2, 2, 1)
    a.b("is_mu2_loop")
    a.label("is_mu2_done")
    a.ldr_const_d(1, "HALF"); a.fmul_d(0, 0, 1); a.str_d(0, 29, F_HALF_MU2)

    a.ldr_d(0, 29, F_CMAX); a.ldr_const_d(1, "EPS_1E12"); a.fmax_d(0, 0, 1)
    a.ldr_const_d(2, "FIFTY"); a.fdiv_d(0, 2, 0); a.str_d(0, 29, F_THETA_MAX)

    # Zero IS accumulators: F_TMP0=sum_w_hit, F_TMP1=sum_w2_hit, F_TMP2=sum_wl_hit, F_TMP3=sum_theta, F_TMP4=n_hits(u64)
    for slot in (F_TMP0, F_TMP1, F_TMP2, F_TMP3, F_TMP4):
        a.str_x(XZR, 29, slot)

    # Process IS scenarios in pairs (m, m+1)!
    a.movz(19, 0)               # m = 0; step 2
    a.label("is_pair_loop")
    a.ldr_x(1, 29, F_N_IS)
    a.cmp_reg(19, 1)
    a.b_cond("hs", "is_all_done")

    # Seed 2-lane Xoshiro2d at F_MC_XO with independent STAGE_TAG_IS (disjoint from MC streams!)
    a.add_imm(0, 29, F_MC_XO)
    a.ldr_x(1, 29, F_SEED)
    a.mov_imm64(2, STAGE_TAG_IS)
    a.mov_reg(3, 19)
    a.bl("seed_xoshiro2d")

    # Draw shifted Z for lane 0 -> F_IS_Z0[0..K-1], lane 1 -> F_IS_Z1[0..K-1]
    a.ldr_x(21, 29, F_K)
    a.movz(20, 0)
    a.label("is_z_loop")
    a.cmp_reg(20, 21)
    a.b_cond("hs", "is_z_done")
    a.add_imm(0, 29, F_MC_XO)
    a.bl("bm_pair_1x")          # v0 = {z0_l0, z0_l1}, v1 = {z1_l0, z1_l1}
    a.lsl_imm(4, 20, 3)
    a.add_imm(5, 29, F_IS_MU); a.add_reg(5, 5, 4); a.ld1r_2d(2, 5)
    a.fadd_2d(0, 0, 2)
    a.add_imm(6, 29, F_IS_Z0); a.str_d_reg(0, 6, 4)
    a.umov_x(7, 0, 1); a.add_imm(6, 29, F_IS_Z1); a.add_reg(6, 6, 4); a.str_x(7, 6, 0)
    a.add_imm(8, 20, 1)
    a.cmp_reg(8, 21)
    a.b_cond("hs", "is_z_next")
    a.lsl_imm(4, 8, 3)
    a.add_imm(5, 29, F_IS_MU); a.add_reg(5, 5, 4); a.ld1r_2d(2, 5)
    a.fadd_2d(1, 1, 2)
    a.add_imm(6, 29, F_IS_Z0); a.str_d_reg(1, 6, 4)
    a.umov_x(7, 1, 1); a.add_imm(6, 29, F_IS_Z1); a.add_reg(6, 6, 4); a.str_x(7, 6, 0)
    a.label("is_z_next")
    a.add_imm(20, 20, 2)
    a.b("is_z_loop")

    a.label("is_z_done")
    # Compute (q_cond, theta, psi, log_wz) for lane = 0 then lane = 1!
    a.movz(20, 0)               # lane = 0, 1
    a.label("is_lane_prep")
    a.cmp_imm(20, 2)
    a.b_cond("hs", "is_sample_both")

    # Select lane's Z ptr (x22) and q_cond ptr (x23)
    a.cbnz(20, "is_lp_l1")
    a.add_imm(22, 29, F_IS_Z0)
    a.ldr_x(23, 29, F_QC0_PTR)
    a.b("is_lp_lwz")
    a.label("is_lp_l1")
    a.add_imm(22, 29, F_IS_Z1)
    a.ldr_x(23, 29, F_QC1_PTR)

    a.label("is_lp_lwz")
    # log_wz = half_mu2 - sum_k mu_k * Z_k
    a.ldr_d(0, 29, F_HALF_MU2)
    a.movz(2, 0)
    a.label("is_lwz_k")
    a.cmp_reg(2, 21)
    a.b_cond("hs", "is_lwz_done")
    a.lsl_imm(3, 2, 3)
    a.add_imm(4, 29, F_IS_MU); a.ldr_d_reg(1, 4, 3)
    a.ldr_d_reg(2, 22, 3)
    a.fmul_d(1, 1, 2); a.fsub_d(0, 0, 1)
    a.add_imm(2, 2, 1)
    a.b("is_lwz_k")
    a.label("is_lwz_done")
    a.cbnz(20, "is_st_lwz1")
    a.str_d(0, 29, F_IS_LWZ0); a.b("is_pcond_start")
    a.label("is_st_lwz1")
    a.str_d(0, 29, F_IS_LWZ1)

    # Compute p_cond[0..N-1] in NEON .2d + mu_l = sum c[i]*p_cond[i]
    a.label("is_pcond_start")
    a.ldr_x(24, 29, F_N)
    a.ldr_x(25, 29, F_PC0_PTR)
    a.ldr_x(26, 29, F_AT_PTR)
    a.lsl_imm(27, 21, 3)        # K*8
    a.ldr_const(24, "ZERO")     # v24 = mu_l acc (preserved by vec_phi!)
    a.movz(10, 0)               # i = 0; step 2 (NOTE: preserve x10 across vec_phi -> use x25? Wait: vec_phi clobbers x0..x3 ONLY!)
    a.label("is_pc_loop")
    a.cmp_reg(10, 24)
    a.b_cond("hs", "is_pc_done")
    # Compute dot0, dot1 for obligors i, i+1
    a.ldr_const_d(19, "ZERO")   # dot0 (v19..v23 preserved by vec_phi!)
    a.ldr_const_d(20, "ZERO")   # dot1
    a.mov_reg(4, 26)            # at0
    a.add_reg(5, 26, 27)        # at1
    a.mov_reg(6, 22)            # Z
    a.mov_reg(7, 21)            # k_rem
    a.label("is_pc_k")
    a.ldr_d(1, 6, 0)
    a.ldr_d(2, 4, 0); a.fmul_d(2, 2, 1); a.fadd_d(19, 19, 2)
    a.ldr_d(3, 5, 0); a.fmul_d(3, 3, 1); a.fadd_d(20, 20, 3)
    a.add_imm(4, 4, 8); a.add_imm(5, 5, 8); a.add_imm(6, 6, 8)
    a.sub_imm(7, 7, 1); a.cbnz(7, "is_pc_k")

    a.fmov_x_d(4, 20); a.ins_d(19, 1, 4)    # v19 = {dot0, dot1}
    a.lsl_imm(4, 10, 3)
    a.ldr_x(5, 29, F_DB_PTR); a.ldr_q_reg(0, 5, 4)
    a.fsub_2d(0, 0, 19)
    a.bl("vec_phi")                         # v0 = {p_i, p_{i+1}} (clobbers x0..x3, v0..v18)
    a.lsl_imm(4, 10, 3)
    a.str_q_reg(0, 25, 4)
    a.ldr_x(5, 29, F_C_PTR); a.ldr_q_reg(1, 5, 4)
    a.fmla_2d(24, 1, 0)
    a.add_reg(26, 26, 27, lsl=1)
    a.add_imm(10, 10, 2)
    a.b("is_pc_loop")

    a.label("is_pc_done")
    a.faddp_d(24, 24)           # d24 = mu_l
    a.ldr_d(0, 29, F_XTHRESH)
    a.fcmp_d(24, 0)
    a.b_cond("ge", "is_no_twist")

    # --- 4-OBLIGOR-INTERLEAVED NEON NEWTON-RAPHSON FOR theta*(Z) ---
    a.ldr_const_d(22, "ZERO")   # d22 = theta = 0.0 (preserved by vec_exp_2x: v22..v31!)
    a.movz(11, 0)               # it = 0..11
    a.ldr_x(12, 29, F_C_PTR)
    a.ldr_x(13, 29, F_PC0_PTR)
    a.ldr_const(23, "ONE")      # v23 = ONE (preserved by vec_exp_2x!)

    a.label("is_nr_iter")
    a.cmp_imm(11, 12)
    a.b_cond("hs", "is_nr_done")
    a.dup_2d_elem0(24, 22)      # v24 = {theta, theta}
    a.ldr_const(25, "ZERO")     # vd1_a
    a.ldr_const(26, "ZERO")     # vd1_b
    a.ldr_const(27, "ZERO")     # vd2_a
    a.ldr_const(28, "ZERO")     # vd2_b
    a.movz(10, 0)               # i = 0; step 4!

    a.label("is_nr_ob4")
    a.add_imm(4, 10, 2)
    a.cmp_reg(4, 24)            # if i + 2 >= N, jump to 2-wide tail
    a.b_cond("hs", "is_nr_ob2")
    a.lsl_imm(5, 10, 3)
    a.add_reg(6, 12, 5); a.ldp_q(29, 30, 6, 0)      # v29 = c[i..i+1], v30 = c[i+2..i+3]
    a.fmul_2d(0, 24, 29); a.fmul_2d(1, 24, 30)
    a.bl("vec_exp_2x")                              # v0 = ec_a, v1 = ec_b (clobbers v0..v21 only!)
    a.lsl_imm(5, 10, 3)
    a.add_reg(6, 13, 5); a.ldp_q(2, 3, 6, 0)        # v2 = p_a, v3 = p_b
    a.fsub_2d(4, 0, 23); a.fsub_2d(5, 1, 23)        # ec - 1
    a.mov_16b(6, 23); a.mov_16b(7, 23)
    a.fmla_2d(6, 2, 4); a.fmla_2d(7, 3, 5)          # den_a, den_b
    a.fmul_2d(8, 2, 0); a.fmul_2d(9, 3, 1)          # p * ec
    a.fdiv_2d(8, 8, 6); a.fdiv_2d(9, 9, 7)          # q_a, q_b (2 fdivs overlapped!)
    a.fmul_2d(10, 29, 8); a.fmul_2d(11, 30, 9)      # c*q
    a.fadd_2d(25, 25, 10); a.fadd_2d(26, 26, 11)    # d1_a, d1_b
    a.fsub_2d(12, 23, 8); a.fsub_2d(13, 23, 9)      # 1 - q
    a.fmul_2d(10, 10, 29); a.fmul_2d(11, 11, 30)    # c^2 * q
    a.fmla_2d(27, 10, 12); a.fmla_2d(28, 11, 13)    # d2_a, d2_b
    a.add_imm(10, 10, 4)
    a.b("is_nr_ob4")

    a.label("is_nr_ob2")
    a.cmp_reg(10, 24)
    a.b_cond("hs", "is_nr_step")
    a.lsl_imm(5, 10, 3)
    a.ldr_q_reg(29, 12, 5)
    a.fmul_2d(0, 24, 29)
    a.bl("vec_exp")
    a.lsl_imm(5, 10, 3)
    a.ldr_q_reg(2, 13, 5)
    a.fsub_2d(4, 0, 23)
    a.mov_16b(6, 23); a.fmla_2d(6, 2, 4)
    a.fmul_2d(8, 2, 0); a.fdiv_2d(8, 8, 6)
    a.fmul_2d(10, 29, 8); a.fadd_2d(25, 25, 10)
    a.fsub_2d(12, 23, 8); a.fmul_2d(10, 10, 29); a.fmla_2d(27, 10, 12)
    a.add_imm(10, 10, 2)
    a.b("is_nr_ob2")

    a.label("is_nr_step")
    a.fadd_2d(25, 25, 26); a.faddp_d(25, 25)        # d25 = d1
    a.fadd_2d(27, 27, 28); a.faddp_d(27, 27)        # d27 = d2
    a.ldr_d(0, 29, F_XTHRESH)
    a.fsub_d(1, 25, 0)                              # d1 = err = d1 - x
    a.fabs_d(2, 1)
    a.ldr_const_d(3, "EPS_1E10"); a.fmul_d(3, 3, 0)
    a.fcmp_d(2, 3)
    a.b_cond("le", "is_nr_done")
    a.ldr_const_d(3, "EPS_1E30")
    a.fcmp_d(27, 3)
    a.b_cond("le", "is_nr_done")
    a.fdiv_d(1, 1, 27)
    a.fsub_d(2, 22, 1)                              # tnew = theta - err / d2
    a.fcmp_d_zero(2)
    a.b_cond("ge", "is_nr_chkmax")
    a.ldr_const_d(3, "HALF"); a.fmul_d(22, 22, 3)
    a.b("is_nr_next")
    a.label("is_nr_chkmax")
    a.ldr_d(3, 29, F_THETA_MAX)
    a.fcmp_d(2, 3)
    a.b_cond("le", "is_nr_set")
    a.fmov_x_d(4, 3); a.fmov_d_x(2, 4)
    a.label("is_nr_set")
    a.fmov_x_d(4, 2); a.fmov_d_x(22, 4)
    a.label("is_nr_next")
    a.add_imm(11, 11, 1)
    a.b("is_nr_iter")

    # Compute final q_cond[0..N-1] and psi = sum ln(1 + p_i*(exp(theta*c_i) - 1)) in 4-obligor steps!
    a.label("is_nr_done")
    a.dup_2d_elem0(24, 22)      # v24 = {theta, theta}
    a.ldr_const(25, "ZERO")     # v25 = psi acc
    a.movz(10, 0)
    a.label("is_psi_loop4")
    a.add_imm(4, 10, 2)
    a.cmp_reg(4, 24)
    a.b_cond("hs", "is_psi_loop")
    a.lsl_imm(5, 10, 3)
    a.add_reg(6, 12, 5); a.ldp_q(29, 30, 6, 0)      # c_a, c_b
    a.fmul_2d(0, 24, 29); a.fmul_2d(1, 24, 30)
    a.bl("vec_exp_2x")                              # v0=ec_a, v1=ec_b
    a.lsl_imm(5, 10, 3)
    a.add_reg(6, 13, 5); a.ldp_q(2, 3, 6, 0)        # p_a, p_b
    a.fsub_2d(4, 0, 23); a.fsub_2d(5, 1, 23)
    a.mov_16b(26, 23); a.mov_16b(27, 23)
    a.fmla_2d(26, 2, 4); a.fmla_2d(27, 3, 5)        # v26=den_a, v27=den_b (preserved by vec_log!)
    a.fmul_2d(8, 2, 0); a.fmul_2d(9, 3, 1)
    a.fdiv_2d(8, 8, 26); a.fdiv_2d(9, 9, 27)        # q_a, q_b (2 fdivs overlapped!)
    a.add_reg(6, 23, 5); a.stp_q(8, 9, 6, 0)
    a.mov_16b(0, 26); a.bl("vec_log"); a.fadd_2d(25, 25, 0)
    a.mov_16b(0, 27); a.bl("vec_log"); a.fadd_2d(25, 25, 0)
    a.add_imm(10, 10, 4)
    a.b("is_psi_loop4")

    a.label("is_psi_loop")
    a.cmp_reg(10, 24)
    a.b_cond("hs", "is_psi_done")
    a.lsl_imm(5, 10, 3)
    a.ldr_q_reg(29, 12, 5)      # c
    a.fmul_2d(0, 24, 29)
    a.bl("vec_exp")             # v0 = ec
    a.lsl_imm(5, 10, 3)
    a.ldr_q_reg(2, 13, 5)       # p
    a.fsub_2d(4, 0, 23)         # ec - 1
    a.mov_16b(26, 23); a.fmla_2d(26, 2, 4)          # v26 = den (preserved by vec_log!)
    a.fmul_2d(8, 2, 0); a.fdiv_2d(8, 8, 26)
    a.str_q_reg(8, 23, 5)                           # store q_cond[i..i+1]
    a.mov_16b(0, 26)
    a.bl("vec_log")
    a.fadd_2d(25, 25, 0)
    a.add_imm(10, 10, 2)
    a.b("is_psi_loop")

    a.label("is_psi_done")
    a.faddp_d(25, 25)           # d25 = psi
    a.b("is_store_th_psi")

    a.label("is_no_twist")
    a.ldr_const_d(22, "ZERO")   # theta = 0
    a.ldr_const_d(25, "ZERO")   # psi = 0
    # Copy p_cond -> q_cond in 16B chunks
    a.movz(10, 0)
    a.label("is_cp_loop")
    a.cmp_reg(10, 24)
    a.b_cond("hs", "is_store_th_psi")
    a.lsl_imm(5, 10, 3)
    a.ldr_q_reg(0, 25, 5)
    a.str_q_reg(0, 23, 5)
    a.add_imm(10, 10, 2)
    a.b("is_cp_loop")

    a.label("is_store_th_psi")
    a.cbnz(20, "is_st_tp1")
    a.str_d(22, 29, F_IS_TH0); a.str_d(25, 29, F_IS_PSI0)
    a.b("is_lane_next")
    a.label("is_st_tp1")
    a.str_d(22, 29, F_IS_TH1); a.str_d(25, 29, F_IS_PSI1)

    a.label("is_lane_next")
    a.add_imm(20, 20, 1)
    a.b("is_lane_prep")

    # --- 2-SCENARIO PARALLEL NEON XOSHIRO256** BERNOULLI SAMPLING! ---
    a.label("is_sample_both")
    a.add_imm(0, 29, F_MC_XO)
    a.ldp_q(4, 5, 0, 0)         # s0, s1 (2 scenarios in parallel!)
    a.ldp_q(6, 7, 0, 32)        # s2, s3
    a.ldr_const(16, "U64_ONE_BITS")
    a.ldr_const(17, "ONE")
    a.ldr_const(18, "ZERO")     # v18 = {loss_0, loss_1}

    a.ldr_x(20, 29, F_N)
    a.ldr_x(21, 29, F_C_PTR)
    a.ldr_x(22, 29, F_QC0_PTR)
    a.ldr_x(23, 29, F_QC1_PTR)
    a.ldr_x(24, 29, F_DEF0_PTR)
    a.ldr_x(25, 29, F_DEF1_PTR)
    a.movz(10, 0)               # i = 0..N-1

    a.label("is_draw_loop")
    a.cmp_reg(10, 20)
    a.b_cond("hs", "is_draw_done")
    # Inline 2-scenario Xoshiro256** step -> v12
    a.shl_2d(8, 5, 2); a.add_2d(8, 5, 8)
    a.shl_2d(9, 8, 7); a.ushr_2d(11, 8, 57); a.orr_16b(9, 9, 11)
    a.shl_2d(11, 9, 3); a.add_2d(12, 9, 11)
    a.shl_2d(8, 5, 17)
    a.eor_16b(6, 6, 4); a.eor_16b(7, 7, 5); a.eor_16b(5, 5, 6); a.eor_16b(4, 4, 7)
    a.eor_16b(6, 6, 8)
    a.shl_2d(9, 7, 45); a.ushr_2d(11, 7, 19); a.orr_16b(7, 9, 11)

    # u = (1.0 | (res >> 12)) - 1.0 in [0, 1)
    a.ushr_2d(12, 12, 12); a.orr_16b(12, 12, 16); a.fsub_2d(12, 12, 17)
    # Load {q0[i], q1[i]} into v13 and {c[i], c[i]} into v14
    a.lsl_imm(2, 10, 3)
    a.ldr_x_reg(3, 22, 2); a.ldr_x_reg(11, 23, 2)
    a.ins_d(13, 0, 3); a.ins_d(13, 1, 11)
    a.add_reg(3, 21, 2); a.ld1r_2d(14, 3)

    # Default iff q > u (i.e. u < q): mask = fcmgt(q, u)
    a.fcmgt_2d(15, 13, 12)
    a.and_16b(14, 14, 15)
    a.fadd_2d(18, 18, 14)

    # Store 1-byte default indicators for Euler RC
    a.umov_x(3, 15, 0); a.movz(12, 1); a.and_reg(3, 3, 12); a.strb_reg(3, 24, 10)
    a.umov_x(3, 15, 1); a.and_reg(3, 3, 12); a.strb_reg(3, 25, 10)

    a.add_imm(10, 10, 1)
    a.b("is_draw_loop")

    a.label("is_draw_done")
    # Compute W = exp(log_wz - theta * loss + psi) for BOTH lanes simultaneously in vec_exp!
    a.ldr_d(19, 29, F_IS_LWZ0); a.ldr_x(1, 29, F_IS_LWZ1); a.ins_d(19, 1, 1)
    a.ldr_d(20, 29, F_IS_TH0);  a.ldr_x(1, 29, F_IS_TH1);  a.ins_d(20, 1, 1)
    a.ldr_d(21, 29, F_IS_PSI0); a.ldr_x(1, 29, F_IS_PSI1); a.ins_d(21, 1, 1)
    # sum_theta += th0 + th1
    a.faddp_d(1, 20); a.ldr_d(2, 29, F_TMP3); a.fadd_d(2, 2, 1); a.str_d(2, 29, F_TMP3)

    a.fadd_2d(0, 19, 21)
    a.fmls_2d(0, 20, 18)        # log_wz + psi - theta * loss
    a.bl("vec_exp")             # v0 = {W_0, W_1} (preserves v18!)

    # Store pairs[m] = {L_0, W_0}, pairs[m+1] = {L_1, W_1}
    a.ldr_x(2, 29, F_PAIRS_PTR)
    a.lsl_imm(3, 19, 4)
    a.add_reg(2, 2, 3)
    a.umov_x(4, 18, 0); a.umov_x(5, 0, 0)
    a.str_x(4, 2, 0); a.str_x(5, 2, 8)
    a.umov_x(6, 18, 1); a.umov_x(7, 0, 1)
    a.str_x(6, 2, 16); a.str_x(7, 2, 24)

    # Update tail hit stats & IS Euler RC for lane 0 (L_0=x4, W_0=x5) and lane 1 (L_1=x6, W_1=x7)
    a.mov_16b(19, 0)            # save {W_0, W_1} in v19
    a.ldr_d(22, 29, F_XTHRESH)
    for lane in (0, 1):
        lbl_skip = a.uid("is_hit_skip")
        lbl_rc = a.uid("is_rc_loop")
        a.umov_x(1, 18, lane); a.fmov_d_x(20, 1)    # d20 = L_lane
        a.umov_x(1, 19, lane); a.fmov_d_x(21, 1)    # d21 = W_lane
        a.fcmp_d(20, 22)
        a.b_cond("le", lbl_skip)
        a.ldr_x(2, 29, F_TMP4); a.add_imm(2, 2, 1); a.str_x(2, 29, F_TMP4)
        a.ldr_d(2, 29, F_TMP0); a.fadd_d(2, 2, 21); a.str_d(2, 29, F_TMP0)
        a.fmul_d(3, 21, 21); a.ldr_d(2, 29, F_TMP1); a.fadd_d(2, 2, 3); a.str_d(2, 29, F_TMP1)
        a.fmul_d(3, 21, 20); a.ldr_d(2, 29, F_TMP2); a.fadd_d(2, 2, 3); a.str_d(2, 29, F_TMP2)

        a.ldr_x(10, 29, F_N)
        a.ldr_x(11, 29, F_C_PTR)
        a.ldr_x(12, 29, F_ISRC_I)
        a.ldr_x(13, 29, F_DEF0_PTR if lane == 0 else F_DEF1_PTR)
        a.movz(14, 0)
        a.label(lbl_rc)
        a.cmp_reg(14, 10)
        a.b_cond("hs", lbl_skip)
        a.ldrb_reg(15, 13, 14)
        lbl_no_def = a.uid("is_nd")
        a.cbz(15, lbl_no_def)
        a.lsl_imm(2, 14, 3)
        a.ldr_d_reg(3, 11, 2); a.fmul_d(3, 3, 21)
        a.ldr_d_reg(4, 12, 2); a.fadd_d(4, 4, 3); a.str_d_reg(4, 12, 2)
        a.label(lbl_no_def)
        a.add_imm(14, 14, 1)
        a.b(lbl_rc)
        a.label(lbl_skip)

    a.add_imm(19, 19, 2)
    a.b("is_pair_loop")

    # --- Finalize Stage 3 stats + sort_lw_desc for weighted IS VaR/ES ---
    a.label("is_all_done")
    a.ldr_x(19, 29, F_N_IS)
    a.ucvtf_d_x(10, 19)         # d10 = float(M_is)
    a.ldr_const_d(11, "ZERO")
    a.ldr_const_d(12, "ONE")

    a.ldr_d(0, 29, F_TMP0)      # sum_w_hit
    a.ldr_d(1, 29, F_TMP1)      # sum_w2_hit
    a.fdiv_d(2, 0, 10); a.str_d(2, 29, F_IS_PX)     # is_tail_prob_x
    a.fdiv_d(3, 1, 10); a.fmul_d(4, 2, 2); a.fsub_d(3, 3, 4)
    a.fmax_d(3, 3, 11); a.fdiv_d(3, 3, 10); a.fsqrt_d(3, 3)
    a.str_d(3, 29, F_IS_SEX)

    a.ldr_d(4, 29, F_TMP3); a.fdiv_d(4, 4, 10); a.str_d(4, 29, F_IS_MTH)
    a.ldr_x(5, 29, F_TMP4); a.ucvtf_d_x(5, 5); a.fdiv_d(5, 5, 10); a.str_d(5, 29, F_IS_HIT)

    # Zero defaults for es_x, ess, vrf, rc_sum
    for slot in (F_IS_ESX, F_IS_ESS, F_IS_VRF, F_IS_RC_SUM):
        a.str_x(XZR, 29, slot)

    a.fcmp_d_zero(0)
    a.b_cond("le", "is_sort_phase")
    a.ldr_d(5, 29, F_TMP2); a.fdiv_d(5, 5, 0); a.str_d(5, 29, F_IS_ESX)
    # ESS = sum_w^2 / max(sum_w2, 1e-300)
    a.fmul_d(6, 0, 0); a.ldr_const_d(7, "EPS_1E300"); a.fmax_d(7, 1, 7)
    a.fdiv_d(6, 6, 7); a.str_d(6, 29, F_IS_ESS)

    # Normalize is_rc_tail_i /= sum_w_hit and compute sum
    a.fdiv_d(14, 12, 0)         # inv_sum_w
    a.ldr_const_d(15, "ZERO")
    a.ldr_x(20, 29, F_N)
    a.ldr_x(21, 29, F_ISRC_I)
    a.movz(22, 0)
    a.label("is_nrc_loop")
    a.cmp_reg(22, 20)
    a.b_cond("hs", "is_nrc_done")
    a.lsl_imm(4, 22, 3)
    a.ldr_d_reg(5, 21, 4); a.fmul_d(5, 5, 14); a.str_d_reg(5, 21, 4); a.fadd_d(15, 15, 5)
    a.add_imm(22, 22, 1)
    a.b("is_nrc_loop")
    a.label("is_nrc_done")
    a.str_d(15, 29, F_IS_RC_SUM)

    # VRF = (p*(1-p)/M_is) / (se^2) when se > 0 and 0 < p < 1
    a.fcmp_d_zero(3); a.b_cond("le", "is_sort_phase")
    a.fcmp_d_zero(2); a.b_cond("le", "is_sort_phase")
    a.fcmp_d(2, 12); a.b_cond("ge", "is_sort_phase")
    a.fsub_d(6, 12, 2); a.fmul_d(6, 6, 2); a.fdiv_d(6, 6, 10)
    a.fmul_d(7, 3, 3); a.fdiv_d(6, 6, 7); a.str_d(6, 29, F_IS_VRF)

    # Sort pairs descending by L & extract exact Acerbi-Tasche weighted IS VaR/ES at 99% & 99.9%
    a.label("is_sort_phase")
    a.ldr_x(0, 29, F_PAIRS_PTR)
    a.ldr_x(1, 29, F_N_IS)
    a.bl("sort_lw_desc")

    a.ldr_x(19, 29, F_N_IS)
    a.ucvtf_d_x(10, 19)         # float(M_is)
    a.ldr_const_d(11, "ONE")

    for alpha_slot, var_slot, es_slot in (
        (F_A99, F_IS_V99, F_IS_E99),
        (F_A999, F_IS_V999, F_IS_E999),
    ):
        lbl_f = a.uid("is_q_find")
        lbl_fd = a.uid("is_q_found")
        lbl_s = a.uid("is_q_sum")
        lbl_eq = a.uid("is_q_eq")
        lbl_sd = a.uid("is_q_sdone")
        lbl_fb = a.uid("is_q_fb")
        lbl_ok = a.uid("is_q_ok")

        # target_w = M_is * (1.0 - alpha) -> d12
        a.ldr_d(12, 29, alpha_slot); a.fsub_d(12, 11, 12); a.fmul_d(12, 12, 10)
        a.ldr_x(22, 29, F_PAIRS_PTR)
        a.sub_imm(24, 19, 1)    # M_is - 1

        # Pass 1: find VaR = pairs[idx].L at first cum_w >= target_w (or M_is - 1)
        a.ldr_const_d(14, "ZERO")   # cum_w
        a.movz(23, 0)
        a.label(lbl_f)
        a.lsl_imm(2, 23, 4); a.add_reg(3, 22, 2)
        a.ldr_d(0, 3, 0)            # L
        a.ldr_d(1, 3, 8)            # W
        a.fadd_d(14, 14, 1)
        a.fcmp_d(14, 12); a.b_cond("ge", lbl_fd)
        a.cmp_reg(23, 24); a.b_cond("eq", lbl_fd)
        a.add_imm(23, 23, 1)
        a.b(lbl_f)

        a.label(lbl_fd)
        # d0 = var_val
        a.str_d(0, 29, var_slot)

        # Pass 2: sum w_gt, wl_gt over L > var_val and w_eq over L == var_val (descending!)
        a.ldr_const_d(13, "ZERO")   # w_gt
        a.ldr_const_d(14, "ZERO")   # wl_gt
        a.ldr_const_d(15, "ZERO")   # w_eq
        a.movz(23, 0)
        a.label(lbl_s)
        a.cmp_reg(23, 19); a.b_cond("hs", lbl_sd)
        a.lsl_imm(2, 23, 4); a.add_reg(3, 22, 2)
        a.ldr_d(1, 3, 0)            # L_j
        a.ldr_d(2, 3, 8)            # W_j
        a.fcmp_d(1, 0)
        a.b_cond("lt", lbl_sd)
        a.b_cond("eq", lbl_eq)
        a.fadd_d(13, 13, 2)
        a.fmul_d(3, 2, 1); a.fadd_d(14, 14, 3)
        a.add_imm(23, 23, 1); a.b(lbl_s)
        a.label(lbl_eq)
        a.fadd_d(15, 15, 2)
        a.add_imm(23, 23, 1); a.b(lbl_s)

        a.label(lbl_sd)
        # rem_w = clamp(target_w - w_gt, 0.0, w_eq); eff_w = w_gt + rem_w
        a.ldr_const_d(4, "ZERO")
        a.fsub_d(5, 12, 13); a.fmax_d(5, 5, 4); a.fmin_d(5, 5, 15)  # d5 = rem_w
        a.fadd_d(6, 13, 5)          # d6 = eff_w
        a.fcmp_d_zero(6); a.b_cond("le", lbl_fb)
        a.fmul_d(7, 0, 5); a.fadd_d(7, 7, 14); a.fdiv_d(7, 7, 6)
        a.str_d(7, 29, es_slot); a.b(lbl_ok)
        a.label(lbl_fb)
        a.str_d(0, 29, es_slot)
        a.label(lbl_ok)

    a.ldp_x_post(29, 30, SP, 16)
    a.ret()


# ============================================================================
# Main Entrypoint & Hardened Validation / Lifecycle
# ============================================================================

def emit_main(a: AArch64Asm) -> None:
    a.label("_main")
    a.sub_imm(SP, SP, FRAME_SIZE, allow_sp=True)
    a.mov_sp(29, SP)            # x29 = main frame base (4096 B)
    a.adr(28, "CONST_POOL")     # x28 = const pool base

    # Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond("ne", "exit_1")
    a.ldr_x(2, 1, 8)            # argv[1]
    a.ldr_x(3, 1, 16)           # argv[2]
    a.str_x(2, 29, F_IN_PATH)
    a.str_x(3, 29, F_OUT_PATH)

    a.mrs_cntfrq(4)
    a.str_x(4, 29, F_FREQ)

    # Open input read-only
    a.mov_reg(0, 2)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond("cs", "exit_2")
    a.str_x(0, 29, F_IN_FD)

    # fstat64(in_fd, &st_in)
    a.add_imm(1, 29, F_ST_IN)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond("cs", "exit_2")

    a.ldr_x(19, 29, F_ST_IN + STAT_ST_SIZE_OFF)
    a.mov_imm64(1, 256 * 1024 * 1024)
    a.cmp_reg(19, 1)
    a.b_cond("hi", "exit_2")    # unsigned > 256 MB (catches negative too!)
    a.cmp_imm(19, 32)
    a.b_cond("lo", "exit_4")    # truncated/empty file -> exit 4
    a.str_x(19, 29, F_IN_SIZE)

    # Rule #2: Private input copy via anonymous MAP_PRIVATE|MAP_ANON + SYS_READ loop!
    a.movz(0, 0)
    a.mov_reg(1, 19)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, 0xFFFFFFFFFFFFFFFF)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "exit_2")
    a.str_x(0, 29, F_IN_BUF)
    a.mov_reg(20, 0)            # in_buf

    a.movz(21, 0)               # bytes_read = 0
    a.label("main_read_loop")
    a.cmp_reg(21, 19)
    a.b_cond("hs", "main_read_done")
    a.ldr_x(0, 29, F_IN_FD)
    a.add_reg(1, 20, 21)
    a.sub_reg(2, 19, 21)
    a.movz(16, SYS_READ)
    a.svc()
    a.b_cond("cc", "main_read_ok")
    a.cmp_imm(0, 4)             # EINTR
    a.b_cond("eq", "main_read_loop")
    a.b("exit_2")
    a.label("main_read_ok")
    a.cbz(0, "exit_2")
    a.add_reg(21, 21, 0)
    a.b("main_read_loop")

    a.label("main_read_done")
    # Dispatch on magic
    a.ldr_w(1, 20, 0)
    a.mov_imm64(2, MAGIC_PROBE)
    a.cmp_w_reg(1, 2)
    a.b_cond("eq", "run_probe_mode")
    a.mov_imm64(2, MAGIC_IN)
    a.cmp_w_reg(1, 2)
    a.b_cond("ne", "exit_4")
    a.cmp_imm(19, 128)
    a.b_cond("lo", "exit_4")

    # Validate CLM1 header fields
    a.ldr_w(1, 20, 4); a.cmp_imm(1, VERSION); a.b_cond("ne", "exit_4")
    a.ldr_w(21, 20, 8)          # flags
    a.cbz(21, "exit_4")
    a.cmp_imm(21, 7); a.b_cond("hi", "exit_4")
    a.str_x(21, 29, F_FLAGS)

    a.ldr_w(22, 20, 12)         # N
    a.cbz(22, "exit_4")
    a.mov_imm64(1, MAX_OBLIGORS); a.cmp_reg(22, 1); a.b_cond("hi", "exit_4")
    a.str_x(22, 29, F_N)

    a.ldr_w(23, 20, 16)         # K
    a.cbz(23, "exit_4")
    a.cmp_imm(23, MAX_FACTORS); a.b_cond("hi", "exit_4")
    a.str_x(23, 29, F_K)

    a.ldr_w(24, 20, 20)         # n_mc
    a.mov_imm64(1, MAX_MC); a.cmp_reg(24, 1); a.b_cond("hi", "exit_4")
    a.str_x(24, 29, F_N_MC)
    a.tbz(21, 1, "hdr_chk_is")
    a.cmp_imm(24, 16); a.b_cond("lo", "exit_4")
    a.movz(1, 7); a.and_reg(2, 24, 1); a.cbnz(2, "exit_4")

    a.label("hdr_chk_is")
    a.ldr_w(25, 20, 24)         # n_is
    a.mov_imm64(1, MAX_IS); a.cmp_reg(25, 1); a.b_cond("hi", "exit_4")
    a.str_x(25, 29, F_N_IS)
    a.tbz(21, 2, "hdr_chk_pad")
    a.cmp_imm(25, 16); a.b_cond("lo", "exit_4")
    a.movz(1, 7); a.and_reg(2, 25, 1); a.cbnz(2, "exit_4")

    a.label("hdr_chk_pad")
    a.ldr_w(1, 20, 28); a.cbnz(1, "exit_4")
    a.ldr_x(1, 20, 32); a.str_x(1, 29, F_SEED)

    # Exact input file byte size check: 128 + (3 + K) * N * 8
    a.add_imm(1, 23, 3)
    a.mul(1, 1, 22)
    a.lsl_imm(2, 1, 3)
    a.add_imm(2, 2, 128)
    a.cmp_reg(19, 2)
    a.b_cond("ne", "exit_4")

    # Check header floats (11 doubles at offset 40..127) for finiteness (exit 5)
    a.add_imm(0, 20, 40)
    a.movz(1, 11)
    a.bl("check_finite_array")
    a.cbnz(0, "exit_5")

    # Copy header floats & check domains
    a.ldr_d(0, 20, 40); a.str_d(0, 29, F_A99)
    a.ldr_d(1, 20, 48); a.str_d(1, 29, F_A999)
    a.ldr_d(2, 20, 56); a.str_d(2, 29, F_XTHRESH)
    a.ldr_const_d(3, "HALF"); a.fcmp_d(0, 3); a.b_cond("le", "exit_6")
    a.ldr_const_d(3, "A99_MAX"); a.fcmp_d(0, 3); a.b_cond("ge", "exit_6")
    a.fcmp_d(1, 0); a.b_cond("le", "exit_6")
    a.ldr_const_d(3, "A999_MAX"); a.fcmp_d(1, 3); a.b_cond("ge", "exit_6")

    # Copy & validate is_mu[0..7]
    a.movz(4, 0)
    a.ldr_const_d(5, "TWELVE")
    a.label("hdr_mu_loop")
    a.cmp_imm(4, 8)
    a.b_cond("hs", "hdr_mu_done")
    a.lsl_imm(5, 4, 3)
    a.add_imm(6, 20, 64); a.ldr_d_reg(0, 6, 5)
    a.add_imm(7, 29, F_IS_MU); a.str_d_reg(0, 7, 5)
    a.cmp_reg(4, 23)
    a.b_cond("hs", "hdr_mu_pad")
    a.fabs_d(1, 0); a.fcmp_d(1, 5); a.b_cond("gt", "exit_6")
    a.b("hdr_mu_next")
    a.label("hdr_mu_pad")
    a.fmov_x_d(8, 0)
    a.cbnz(8, "exit_4")         # non-zero unused mu entry -> exit 4
    a.label("hdr_mu_next")
    a.add_imm(4, 4, 1)
    a.b("hdr_mu_loop")

    a.label("hdr_mu_done")
    # Check ALL (3+K)*N payload doubles for finiteness (exit 5)
    a.add_imm(0, 20, 128)
    a.add_imm(1, 23, 3); a.mul(1, 1, 22)
    a.bl("check_finite_array")
    a.cbnz(0, "exit_5")

    # Allocate single zeroed anonymous scratch buffer for all derived/MC/IS buffers!
    # N_pad = (N + 3) & ~3 (4-obligor aligned for 4-wide Stage 3 Newton!)
    a.add_imm(1, 22, 3)
    a.lsr_imm(1, 1, 2); a.lsl_imm(1, 1, 2)
    a.str_x(1, 29, F_NPAD)      # x1 = N_pad

    # Layout of scratch buffer (all 16B aligned because N_pad is multiple of 4!):
    #   c[N_pad], sr[N_pad], b[N_pad], d_over_b[N_pad], sr_over_b[N_pad],
    #   p_cond[N_pad], q_cond0[N_pad], q_cond1[N_pad]  -> 8 * N_pad * 8
    #   a_tilde[N_pad * K]                             -> K * N_pad * 8
    #   def0[N_pad], def1[N_pad] (aligned up to 16B)   -> 2 * N_pad * 1 -> round up to N_pad * 8
    #   L_raw[n_mc], L_work[n_mc]                      -> 2 * n_mc * 8
    #   pairs[n_is] (16 B each)                        -> n_is * 16
    a.add_imm(2, 23, 9)         # 9 + K arrays of N_pad doubles
    a.mul(2, 2, 1)
    a.lsl_imm(2, 2, 3)          # bytes for obligor buffers
    a.lsl_imm(3, 24, 4)         # 2 * n_mc * 8
    a.add_reg(2, 2, 3)
    a.lsl_imm(3, 25, 4)         # n_is * 16
    a.add_reg(2, 2, 3)
    a.add_imm(2, 2, 4096)       # headroom
    a.str_x(2, 29, F_SCR_SIZE)

    a.movz(0, 0)
    a.mov_reg(1, 2)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, 0xFFFFFFFFFFFFFFFF)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.str_x(0, 29, F_SCR_BUF)

    # Carve scratch pointers
    a.ldr_x(1, 29, F_NPAD)
    a.lsl_imm(2, 1, 3)          # stride = N_pad * 8
    for slot in (F_C_PTR, F_SR_PTR, F_B_PTR, F_DB_PTR, F_SRB_PTR, F_PC0_PTR, F_QC0_PTR, F_QC1_PTR):
        a.str_x(0, 29, slot)
        a.add_reg(0, 0, 2)
    a.str_x(0, 29, F_AT_PTR)
    a.mul(3, 2, 23); a.add_reg(0, 0, 3)
    a.str_x(0, 29, F_DEF0_PTR); a.add_reg(0, 0, 1)
    a.str_x(0, 29, F_DEF1_PTR); a.add_reg(0, 0, 1)
    # Align x0 up to 16 bytes
    a.add_imm(0, 0, 15); a.lsr_imm(0, 0, 4); a.lsl_imm(0, 0, 4)
    a.str_x(0, 29, F_LRAW_PTR); a.add_reg(0, 0, 24, lsl=3)
    a.str_x(0, 29, F_LWRK_PTR); a.add_reg(0, 0, 24, lsl=3)
    a.str_x(0, 29, F_PAIRS_PTR)

    # Validate payload domains & compute c, sqrt_rho, b, total_ead, total_el_cap, c_max
    a.add_imm(19, 20, 128)      # ead
    a.add_reg(24, 19, 22, lsl=3) # lgd
    a.add_reg(25, 24, 22, lsl=3) # pd
    a.add_reg(26, 25, 22, lsl=3) # loadings[K * N]

    a.ldr_const_d(10, "ZERO")   # total_ead
    a.ldr_const_d(11, "ZERO")   # total_el_cap
    a.ldr_const_d(12, "ZERO")   # c_max
    a.ldr_const_d(13, "ONE")
    a.ldr_const_d(14, "EPS_1E12")
    a.ldr_const_d(15, "ONE_M_1E12")

    a.movz(4, 0)                # i = 0..N-1
    a.label("val_ob_loop")
    a.cmp_reg(4, 22)
    a.b_cond("hs", "val_ob_done")
    a.lsl_imm(5, 4, 3)
    a.ldr_d_reg(0, 19, 5)       # ead[i]
    a.ldr_d_reg(1, 24, 5)       # lgd[i]
    a.ldr_d_reg(2, 25, 5)       # pd[i]
    a.fcmp_d_zero(0); a.b_cond("le", "exit_6")
    a.fcmp_d_zero(1); a.b_cond("le", "exit_6")
    a.fcmp_d(1, 13); a.b_cond("gt", "exit_6")
    a.fcmp_d(2, 14); a.b_cond("le", "exit_6")
    a.fcmp_d(2, 15); a.b_cond("ge", "exit_6")

    # rho_i = sum_k loadings[k*N + i]^2
    a.ldr_const_d(3, "ZERO")
    a.movz(6, 0)
    a.label("val_rho_k")
    a.cmp_reg(6, 23)
    a.b_cond("hs", "val_rho_done")
    a.mul(7, 6, 22); a.add_reg(7, 7, 4); a.lsl_imm(7, 7, 3)
    a.ldr_d_reg(4, 26, 7)
    a.fmul_d(4, 4, 4); a.fadd_d(3, 3, 4)
    a.add_imm(6, 6, 1)
    a.b("val_rho_k")

    a.label("val_rho_done")
    a.fcmp_d_zero(3); a.b_cond("le", "exit_6")
    a.fcmp_d(3, 13); a.b_cond("ge", "exit_6")

    a.fmul_d(4, 0, 1)           # c[i] = ead*lgd
    a.fadd_d(10, 10, 0)
    a.fadd_d(11, 11, 4)
    a.fmax_d(12, 12, 4)
    a.ldr_x(7, 29, F_C_PTR); a.str_d_reg(4, 7, 5)
    a.fsqrt_d(5, 3); a.ldr_x(7, 29, F_SR_PTR); a.str_d_reg(5, 7, 5)
    a.fsub_d(6, 13, 3); a.fsqrt_d(6, 6); a.ldr_x(7, 29, F_B_PTR); a.str_d_reg(6, 7, 5)

    a.add_imm(4, 4, 1)
    a.b("val_ob_loop")

    a.label("val_ob_done")
    a.str_d(10, 29, F_TOT_EAD)
    a.str_d(11, 29, F_TOT_CAP)
    a.str_d(12, 29, F_CMAX)

    # Check total_ead & total_el_cap finiteness (exit 6 on overflow from 1e308 inputs!)
    a.add_imm(0, 29, F_TOT_EAD); a.movz(1, 2); a.bl("check_finite_array")
    a.cbnz(0, "exit_6")

    # If MC or IS enabled: check 0 < is_threshold < total_el_cap
    a.ldr_x(21, 29, F_FLAGS)
    a.movz(1, 6); a.and_reg(1, 21, 1); a.cbz(1, "alloc_out_buf")
    a.ldr_d(0, 29, F_XTHRESH)
    a.fcmp_d_zero(0); a.b_cond("le", "exit_6")
    a.ldr_d(1, 29, F_TOT_CAP)
    a.fcmp_d(0, 1); a.b_cond("ge", "exit_6")

    # Allocate zeroed private output buffer (320 + 6*N*8 bytes)
    a.label("alloc_out_buf")
    a.ldr_x(22, 29, F_N)
    a.movz(1, 48); a.mul(1, 1, 22); a.add_imm(1, 1, 320)
    a.str_x(1, 29, F_OUT_SIZE)
    a.movz(0, 0)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, 0xFFFFFFFFFFFFFFFF)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond("cs", "exit_7")
    a.str_x(0, 29, F_OUT_BUF)

    # Carve per-obligor output array pointers
    a.add_imm(1, 0, 320)
    a.lsl_imm(2, 22, 3)         # N * 8
    for slot in (F_VASEL_I, F_VASV999_I, F_VASES999_I, F_MCRC99_I, F_MCRC999_I, F_ISRC_I):
        a.str_x(1, 29, slot)
        a.add_reg(1, 1, 2)

    # Zero stage summary slots
    for slot in range(F_VAS_EL, F_IS_RC_SUM + 8, 8):
        a.str_x(XZR, 29, slot)

    # Pre-touch scratch & output pages symmetrically before timing (matches C baselines!)
    a.ldr_x(1, 29, F_SCR_BUF); a.ldr_x(2, 29, F_SCR_SIZE); a.movz(3, 0)
    a.label("pretouch_scr")
    a.cmp_reg(3, 2); a.b_cond("hs", "pretouch_out_init")
    a.strb_reg(XZR, 1, 3)
    a.add_imm(3, 3, 4096)
    a.b("pretouch_scr")
    a.label("pretouch_out_init")
    a.ldr_x(1, 29, F_OUT_BUF); a.ldr_x(2, 29, F_OUT_SIZE); a.movz(3, 0)
    a.label("pretouch_out")
    a.cmp_reg(3, 2); a.b_cond("hs", "pretouch_done")
    a.strb_reg(XZR, 1, 3)
    a.add_imm(3, 3, 4096)
    a.b("pretouch_out")
    a.label("pretouch_done")

    # =================== START HARDWARE TIMER ===================
    a.isb()
    a.mrs_cntvct(0); a.str_x(0, 29, F_T_TOT0)

    # Precompute d_over_b, sr_over_b, and obligor-major a_tilde[i*K + k]
    a.ldr_x(20, 29, F_IN_BUF)
    a.ldr_x(22, 29, F_N)
    a.ldr_x(23, 29, F_K)
    a.add_imm(25, 20, 128); a.add_reg(25, 25, 22, lsl=4)  # pd
    a.add_reg(26, 25, 22, lsl=3)                          # loadings[K*N]

    a.movz(19, 0)               # i = 0; step 2
    a.label("prep_loop")
    a.cmp_reg(19, 22)
    a.b_cond("hs", "prep_done")
    a.lsl_imm(4, 19, 3)
    a.ldr_d_reg(0, 25, 4)
    a.add_imm(5, 19, 1); a.cmp_reg(5, 22); a.b_cond("hs", "prep_pd_dup")
    a.lsl_imm(6, 5, 3); a.ldr_x_reg(7, 25, 6); a.ins_d(0, 1, 7)
    a.b("prep_phi_inv")
    a.label("prep_pd_dup")
    a.dup_2d_elem0(0, 0)
    a.label("prep_phi_inv")
    a.bl("vec_phi_inv")         # v0 = {d_i, d_{i+1}} (preserves x19..x27!)
    a.mov_16b(22, 0)

    for sub in (0, 1):
        lbl_k = a.uid("prep_k")
        lbl_kd = a.uid("prep_kd")
        if sub == 1:
            a.add_imm(10, 19, 1)
            a.cmp_reg(10, 22)
            a.b_cond("hs", "prep_next")
        else:
            a.mov_reg(10, 19)
        a.lsl_imm(4, 10, 3)
        a.umov_x(5, 22, sub); a.fmov_d_x(0, 5)              # d_idx
        a.ldr_x(6, 29, F_B_PTR); a.ldr_d_reg(1, 6, 4)       # b_idx
        a.ldr_const_d(2, "ONE"); a.fdiv_d(1, 2, 1)          # inv_b
        a.fmul_d(0, 0, 1); a.ldr_x(6, 29, F_DB_PTR); a.str_d_reg(0, 6, 4)
        a.ldr_x(6, 29, F_SR_PTR); a.ldr_d_reg(2, 6, 4); a.fmul_d(2, 2, 1)
        a.ldr_x(6, 29, F_SRB_PTR); a.str_d_reg(2, 6, 4)

        a.ldr_x(7, 29, F_AT_PTR)
        a.mul(8, 10, 23); a.lsl_imm(8, 8, 3); a.add_reg(7, 7, 8)
        a.movz(9, 0)
        a.label(lbl_k)
        a.cmp_reg(9, 23); a.b_cond("hs", lbl_kd)
        a.mul(11, 9, 22); a.add_reg(11, 11, 10); a.lsl_imm(11, 11, 3)
        a.ldr_d_reg(3, 26, 11); a.fmul_d(3, 3, 1)
        a.lsl_imm(12, 9, 3); a.str_d_reg(3, 7, 12)
        a.add_imm(9, 9, 1)
        a.b(lbl_k)
        a.label(lbl_kd)

    a.label("prep_next")
    a.add_imm(19, 19, 2)
    a.b("prep_loop")

    # --- Dispatch Stages 1, 2, 3 ---
    a.label("prep_done")
    a.isb(); a.mrs_cntvct(0); a.str_x(0, 29, F_T_S1_0)
    a.ldr_x(1, 29, F_FLAGS); a.tbz(1, 0, "skip_s1")
    a.bl("stage1_vasicek")
    a.label("skip_s1")
    a.isb(); a.mrs_cntvct(0); a.str_x(0, 29, F_T_S1_1)

    a.isb(); a.mrs_cntvct(0); a.str_x(0, 29, F_T_S2_0)
    a.ldr_x(1, 29, F_FLAGS); a.tbz(1, 1, "skip_s2")
    a.bl("stage2_mc")
    a.label("skip_s2")
    a.isb(); a.mrs_cntvct(0); a.str_x(0, 29, F_T_S2_1)

    a.isb(); a.mrs_cntvct(0); a.str_x(0, 29, F_T_S3_0)
    a.ldr_x(1, 29, F_FLAGS); a.tbz(1, 2, "skip_s3")
    a.bl("stage3_is")
    a.label("skip_s3")
    a.isb(); a.mrs_cntvct(0); a.str_x(0, 29, F_T_S3_1)
    a.isb(); a.mrs_cntvct(0); a.str_x(0, 29, F_T_TOT1)

    # Pack 320-byte CLMO header into out_buf
    a.ldr_x(19, 29, F_OUT_BUF)
    a.mov_imm64(1, MAGIC_OUT); a.str_w(1, 19, 0)
    a.movz(1, VERSION); a.str_w(1, 19, 4)
    a.ldr_x(1, 29, F_FLAGS); a.str_w(1, 19, 8)
    a.ldr_x(1, 29, F_N); a.str_w(1, 19, 12)
    a.ldr_x(1, 29, F_K); a.str_w(1, 19, 16)
    a.ldr_x(1, 29, F_N_MC); a.str_w(1, 19, 20)
    a.ldr_x(1, 29, F_N_IS); a.str_w(1, 19, 24)
    a.str_w(XZR, 19, 28)

    # Convert hardware tick deltas to nanoseconds
    for t0_slot, t1_slot, dst_off in (
        (F_T_S1_0, F_T_S1_1, 32),
        (F_T_S2_0, F_T_S2_1, 40),
        (F_T_S3_0, F_T_S3_1, 48),
        (F_T_TOT0, F_T_TOT1, 56),
    ):
        a.ldr_x(0, 29, t1_slot); a.ldr_x(1, 29, t0_slot); a.sub_reg(0, 0, 1)
        a.bl("ticks_to_ns")
        a.str_x(0, 19, dst_off)

    # Pack 32 scalar f64 summary metrics at offset 64..319
    f_slots = [
        F_VAS_EL, F_VAS_UL, F_VAS_V99, F_VAS_V999, F_VAS_E99, F_VAS_E999,
        F_MC_EL, F_MC_UL, F_MC_V99, F_MC_V999, F_MC_E99, F_MC_E999,
        F_MC_PX, F_MC_SEX, F_MC_ESX,
        F_IS_PX, F_IS_SEX, F_IS_ESX, F_IS_VRF, F_IS_ESS,
        F_IS_MTH, F_IS_HIT, F_IS_V99, F_IS_V999, F_IS_E99, F_IS_E999,
        F_TOT_EAD, F_TOT_CAP,
    ]
    for idx, slot in enumerate(f_slots):
        a.ldr_x(1, 29, slot)
        a.str_x(1, 19, 64 + idx * 8)

    # f[28] = vas_granularity_addon_999 = (mc_var_999 - vas_var_999) if (flags & 3 == 3) else 0
    a.ldr_x(1, 29, F_FLAGS); a.movz(2, 3); a.and_reg(1, 1, 2); a.cmp_imm(1, 3)
    a.b_cond("ne", "pack_no_gran")
    a.ldr_d(0, 29, F_MC_V999); a.ldr_d(1, 29, F_VAS_V999); a.fsub_d(0, 0, 1)
    a.str_d(0, 19, 64 + 28 * 8)
    a.b("pack_rc_sums")
    a.label("pack_no_gran")
    a.str_x(XZR, 19, 64 + 28 * 8)
    a.label("pack_rc_sums")
    a.ldr_x(1, 29, F_MC_RC99_SUM); a.str_x(1, 19, 64 + 29 * 8)
    a.ldr_x(1, 29, F_MC_RC999_SUM); a.str_x(1, 19, 64 + 30 * 8)
    a.ldr_x(1, 29, F_IS_RC_SUM); a.str_x(1, 19, 64 + 31 * 8)

    # Rule #3: Post-Compute Output Finiteness Guard on ALL 32 scalars + 6*N array doubles!
    a.add_imm(0, 19, 64)
    a.ldr_x(1, 29, F_N); a.movz(2, 6); a.mul(1, 1, 2); a.add_imm(1, 1, 32)
    a.bl("check_finite_array")
    a.cbnz(0, "exit_6")

    # Rule #1: TOCTOU-free output open + aliasing check + ftruncate(0) + write + checked close!
    a.bl("write_checked_output")

    # Close input fd cleanly (checked!) & exit(0)
    a.ldr_x(0, 29, F_IN_FD)
    a.movz(16, SYS_CLOSE)
    a.svc()
    a.b_cond("cs", "exit_2")
    a.movz(0, 0)
    a.movz(16, SYS_EXIT)
    a.svc()

    # Deterministic exit stubs 1..7
    for code in range(1, 8):
        a.label(f"exit_{code}")
        a.movz(0, code)
        a.movz(16, SYS_EXIT)
        a.svc()


# ============================================================================
# Standalone Mach-O Wrapper + Deterministic Inline SHA-256 Ad-Hoc CodeSignature
# ============================================================================

def _build_inline_codesig(img_before_sig: bytes, text_seg_size: int, ident: bytes = b"creditloss_silicon\x00") -> bytes:
    """
    Emit a 100% deterministic Apple Silicon ad-hoc Mach-O SuperBlob +
    CodeDirectory (version 0x20400, SHA-256, 4 KB page slots) directly in
    Python so dist/creditloss_silicon is byte-identical across all macOS / M1-M5
    hosts without invoking external /usr/bin/codesign.
    """
    code_limit = len(img_before_sig)
    page_shift = 12  # 4096 B code-hash pages
    page_size = 1 << page_shift
    n_code_slots = (code_limit + page_size - 1) // page_size

    cd_hdr_size = 88  # CodeDirectory v0x20400 fixed header size
    ident_off = cd_hdr_size
    hash_off = ident_off + len(ident)
    hashes = bytearray()
    for p in range(n_code_slots):
        chunk = img_before_sig[p * page_size : min((p + 1) * page_size, code_limit)]
        hashes.extend(hashlib.sha256(chunk).digest())

    cd_len = hash_off + len(hashes)
    cd_hdr = struct.pack(
        ">IIIIIIIIIBBBBIIIIQQQQ",
        0xFADE0C02,     # CSMAGIC_CODEDIRECTORY
        cd_len,         # length
        0x00020400,     # version 2.4.0 (execSeg fields)
        0x00000002,     # flags = CS_ADHOC
        hash_off,       # hashOffset
        ident_off,      # identOffset
        0,              # nSpecialSlots
        n_code_slots,   # nCodeSlots
        code_limit,     # codeLimit
        32,             # hashSize (SHA-256)
        2,              # hashType (CS_HASHTYPE_SHA256)
        0,              # platform
        page_shift,     # pageSize (log2 = 12 -> 4096 B)
        0,              # spare2
        0,              # scatterOffset
        0,              # teamOffset
        0,              # spare3
        0,              # codeLimit64
        0,              # execSegBase (__TEXT fileoff)
        text_seg_size,  # execSegLimit (__TEXT filesize)
        1,              # execSegFlags (CS_EXECSEG_MAIN_BINARY)
    )
    assert len(cd_hdr) == cd_hdr_size
    cd_blob = cd_hdr + ident + bytes(hashes)

    # SuperBlob (12 B header + 8 B BlobIndex[0] + CodeDirectory) padded to 16 B
    sb_len = 20 + len(cd_blob)
    sb = struct.pack(">IIIII", 0xFADE0CC0, sb_len, 1, 0, 20) + cd_blob
    pad = (-len(sb)) & 15
    return sb + b"\x00" * pad


def build_macho(code_bytes: bytes, const_bytes: bytes, text_off: int, const_off: int) -> bytes:
    page = 0x4000
    text_seg_size = ((const_off + len(const_bytes) + page - 1) // page) * page
    assert text_seg_size <= 0xC000, f"__TEXT too large: {text_seg_size}"

    # Single defined symbol '_main' in __TEXT,__text -> nm -u returns rc=0 & empty!
    strtab = b"\x00_main\x00\x00\x00"
    symtab = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0x100000000 + text_off)
    symoff = text_seg_size
    stroff = symoff + len(symtab)
    sig_off = (stroff + len(strtab) + 15) & ~15

    # Pre-compute deterministic signature size (depends only on sig_off!)
    dummy_sig = _build_inline_codesig(bytes(sig_off), text_seg_size)
    sig_size = len(dummy_sig)
    le_filesize = (sig_off - text_seg_size) + sig_size
    le_vmsize = ((le_filesize + page - 1) // page) * page

    seg_pz = struct.pack("<II16sQQQQIIII", 0x19, 72, b"__PAGEZERO", 0, 0x100000000, 0, 0, 0, 0, 0, 0)
    sect_text = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text", b"__TEXT", 0x100000000 + text_off, len(code_bytes),
        text_off, 2, 0, 0, 0x80000400, 0, 0, 0,
    )
    sect_const = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__const", b"__TEXT", 0x100000000 + const_off, len(const_bytes),
        const_off, 4, 0, 0, 0, 0, 0, 0,
    )
    seg_text = (
        struct.pack(
            "<II16sQQQQIIII",
            0x19, 72 + 160, b"__TEXT", 0x100000000, text_seg_size, 0, text_seg_size, 5, 5, 2, 0,
        )
        + sect_text
        + sect_const
    )
    seg_le = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__LINKEDIT", 0x100000000 + text_seg_size, le_vmsize, text_seg_size, le_filesize, 1, 1, 0, 0,
    )

    def lc_pad8(raw: bytes) -> bytes:
        rem = len(raw) % 8
        return raw + (b"\x00" * (8 - rem) if rem else b"")

    dylinker = lc_pad8(struct.pack("<III", 0x0E, 0, 12) + b"/usr/lib/dyld\x00")
    dylinker = struct.pack("<III", 0x0E, len(dylinker), 12) + dylinker[12:]
    dylib = lc_pad8(
        struct.pack("<IIIIII", 0x0C, 0, 24, 2, 0x05280000, 0x00010000)
        + b"/usr/lib/libSystem.B.dylib\x00"
    )
    dylib = struct.pack("<IIIIII", 0x0C, len(dylib), 24, 2, 0x05280000, 0x00010000) + dylib[24:]
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, text_off, 0)
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lc_symtab = struct.pack("<IIIIII", 0x02, 24, symoff, 1, stroff, len(strtab))
    lc_dysymtab = struct.pack("<20I", 0x0B, 80, 0, 0, 0, 1, 1, 0, *([0] * 12))
    lc_codesig = struct.pack("<IIII", 0x1D, 16, sig_off, sig_size)

    cmds = (
        seg_pz + seg_text + seg_le + dylinker + dylib
        + lc_main + lc_build + lc_symtab + lc_dysymtab + lc_codesig
    )
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, 10, len(cmds), 0x00200085, 0)
    assert len(hdr) + len(cmds) <= text_off

    buf = bytearray(sig_off)
    buf[: len(hdr)] = hdr
    buf[len(hdr) : len(hdr) + len(cmds)] = cmds
    buf[text_off : text_off + len(code_bytes)] = code_bytes
    buf[const_off : const_off + len(const_bytes)] = const_bytes
    buf[symoff : symoff + len(symtab)] = symtab
    buf[stroff : stroff + len(strtab)] = strtab

    sig_blob = _build_inline_codesig(bytes(buf), text_seg_size)
    assert len(sig_blob) == sig_size
    return bytes(buf) + sig_blob


def compile_binary(out_path: Path = OUT_BIN) -> Path:
    asm = AArch64Asm()
    register_constants(asm)
    emit_main(asm)
    emit_probe_mode(asm)
    emit_stage1_vasicek(asm)
    emit_stage2_mc(asm)
    emit_stage3_is(asm)
    emit_helpers(asm)
    emit_seed_xoshiro2d(asm)
    emit_bm_pair_2x(asm)
    emit_bm_pair_1x(asm)
    emit_vec_phi_inv(asm)
    emit_vec_phi(asm)
    emit_vec_erfc_pos(asm)
    emit_vec_erf_small(asm)
    emit_vec_sincos(asm)
    emit_vec_exp_2x(asm)
    emit_vec_exp(asm)
    emit_vec_log(asm)

    text_off = 0x400
    raw_code_len = len(asm.insns) * 4
    const_rel = (raw_code_len + 15) & ~15
    code_bytes = asm.resolve(extra_labels={"CONST_POOL": const_rel})
    const_bytes = asm.const_bytes()

    macho = build_macho(code_bytes, const_bytes, text_off, text_off + const_rel)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(macho)
    os.chmod(out_path, 0o755)

    size = out_path.stat().st_size
    print(
        f"Compiled {out_path}: {size:,} bytes "
        f"(code={len(code_bytes):,} B, {len(asm.insns)} insns, const={len(const_bytes):,} B)"
    )
    if size > 65_536:
        raise RuntimeError(f"Binary size {size} exceeds 65,536 B limit!")
    return out_path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_BIN
    compile_binary(out)
