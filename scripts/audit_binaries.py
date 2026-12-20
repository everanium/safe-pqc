#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""
Zero-division, zero-FPU-div/sqrt, zero-soft-div-relocation, and zero-EVEX
disassembly auditor for all safe-pqc C99 translation units.

Invocation:
  python3 scripts/audit_binaries.py
  python3 scripts/audit_binaries.py --cross
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

SCHEMES: List[str] = [
    "falcon",
    "sqisign",
    "mayo",
    "uov",
    "qruov",
    "snova",
    "sdith",
    "mqom",
    "faest",
    "bike",
    "mceliece",
    "mldsa",
    "sntrup761",
]

AUDIT_SRCS: List[str] = [
    "common/safe_ctdiv.c",
    "common/safe_posit.c",
    "common/safe_zeroize.c",
] + [f"{s}/safe_{s}.c" for s in SCHEMES]

OPT_LEVELS: List[str] = ["-O0", "-Os", "-O2", "-O3"]

INSN_LINE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]+(?:\s+[0-9a-fA-F]+)*)\s*\t([a-zA-Z_.][a-zA-Z0-9_.]*)(?:\s+(.*))?$"
)
FUNC_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
RELOC_RE = re.compile(r"\bR_[A-Z0-9_]+\s+([^\s+]+)")

X86_PREFIX_MNEMONICS = {
    "rep", "repe", "repz", "repne", "repnz", "lock",
    "data16", "addr32", "rex", "rex.w", "rex.r", "rex.x", "rex.b",
    "cs", "ds", "es", "fs", "gs", "ss",
}

X86_LEGACY_PREFIX_BYTES = {
    "26", "2e", "36", "3e", "64", "65", "66", "67", "f0", "f2", "f3",
}

FORBIDDEN_DIV_PREFIXES = (
    "div",
    "idiv",
    "udiv",
    "sdiv",
    "rem",
    "ddiv",
    "fdiv",
    "fidiv",
    "fsqrt",
    "vdiv",
    "vsqrt",
)

FORBIDDEN_DIV_EXACT = {
    "dlgr", "dlg", "dsgr", "dsg", "dsgfr", "dsgf", "dlr", "dl", "dr",
    "ddbr", "ddb", "debr", "deb", "dxbr", "sqdbr", "sqebr",
    "mod", "modu", "dmod", "dmodu",
    "sqrtss", "sqrtsd", "sqrtps", "sqrtpd",
    "sqrt.s", "sqrt.d",
}

FORBIDDEN_RELOC_RE = re.compile(
    r"^_?(__udiv|__umod|__div|__mod|__aeabi_u?idiv|__aeabi_u?ldiv|__aeabi_ddiv|__aeabi_fdiv)",
    re.IGNORECASE,
)


def is_forbidden_mnemonic(mnem: str) -> bool:
    m = mnem.lower()
    if m in FORBIDDEN_DIV_EXACT:
        return True
    for pfx in FORBIDDEN_DIV_PREFIXES:
        if m.startswith(pfx):
            return True
    return False


def compiler_supports_flags(cc_cmd: List[str], flags: List[str]) -> bool:
    cmd = cc_cmd + ["-Werror"] + flags + ["-x", "c", "-c", "/dev/null", "-o", os.devnull]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc.returncode == 0


def find_disassembler(cross: bool) -> List[str]:
    llvm_objdump = shutil.which("llvm-objdump")
    if llvm_objdump:
        return [llvm_objdump, "-d", "-r"]
    if not cross:
        gnu_objdump = shutil.which("objdump")
        if gnu_objdump:
            return [gnu_objdump, "-d", "-r"]
    raise RuntimeError("Neither llvm-objdump nor objdump found in PATH")


def audit_disassembly(
    disasm_text: str,
    label: str,
    is_x86: bool,
    allow_evex: bool,
) -> List[str]:
    errors: List[str] = []
    cur_func = "<unknown>"

    for raw_line in disasm_text.splitlines():
        m_fn = FUNC_HEADER_RE.match(raw_line.strip())
        if m_fn:
            cur_func = m_fn.group(1)
            continue

        m_rel = RELOC_RE.search(raw_line)
        if m_rel:
            sym = m_rel.group(1).split("-")[0].split("@")[0]
            if FORBIDDEN_RELOC_RE.match(sym):
                errors.append(f"{label} [{cur_func}]: forbidden soft-div relocation '{sym}': {raw_line.strip()}")
            continue

        m_ins = INSN_LINE_RE.match(raw_line)
        if not m_ins:
            continue

        hex_part = m_ins.group(1)
        mnem = m_ins.group(2)
        rest = m_ins.group(3) or ""

        if mnem.lower() in X86_PREFIX_MNEMONICS and rest:
            parts = rest.strip().split(None, 1)
            if parts:
                mnem = parts[0]
                rest = parts[1] if len(parts) > 1 else ""

        if is_forbidden_mnemonic(mnem):
            errors.append(
                f"{label} [{cur_func}]: forbidden division/sqrt instruction '{mnem}': {raw_line.strip()}"
            )

        if is_x86 and not allow_evex:
            byte_tokens = [b.lower() for b in hex_part.split() if len(b) == 2]
            idx = 0
            while idx < len(byte_tokens) and byte_tokens[idx] in X86_LEGACY_PREFIX_BYTES:
                idx += 1
            first_op = byte_tokens[idx] if idx < len(byte_tokens) else ""
            lower_line = f"{mnem} {rest}".lower()
            if first_op == "62" or "%zmm" in lower_line or "{evex}" in lower_line:
                errors.append(
                    f"{label} [{cur_func}]: forbidden 0x62 EVEX instruction in non-AVX-512 build: {raw_line.strip()}"
                )

    return errors


def compile_and_audit_one(
    job: Tuple[str, List[str], List[str], str, Path, List[str], bool, bool]
) -> Tuple[str, List[str]]:
    target_name, cc_cmd, cflags, src_rel, out_obj, disasm_cmd, is_x86, allow_evex = job
    label = f"{target_name}:{src_rel}:{' '.join(cflags)}"
    src_path = REPO_ROOT / src_rel
    cmd = cc_cmd + ["-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-Iinclude"] + cflags + [
        "-c", str(src_path), "-o", str(out_obj)
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        return label, [f"{label}: compilation failed:\n{proc.stderr.strip()}"]

    dproc = subprocess.run(disasm_cmd + [str(out_obj)], capture_output=True, text=True)
    if dproc.returncode != 0:
        return label, [f"{label}: disassembly failed:\n{dproc.stderr.strip()}"]

    errs = audit_disassembly(dproc.stdout, label, is_x86=is_x86, allow_evex=allow_evex)

    nm_bin = shutil.which("llvm-nm") or (shutil.which("nm") if target_name.startswith("host") else None)
    if nm_bin:
        nproc = subprocess.run([nm_bin, "-u", str(out_obj)], capture_output=True, text=True)
        if nproc.returncode == 0:
            for line in nproc.stdout.splitlines():
                tokens = line.strip().split()
                if tokens:
                    sym = tokens[-1].split("@")[0]
                    if FORBIDDEN_RELOC_RE.match(sym):
                        errs.append(f"{label}: forbidden undefined soft-div symbol '{sym}'")

    return label, errs


def build_jobs(tmpdir: Path, cc_env: str, cross: bool) -> List[Tuple[str, List[str], List[str], str, Path, List[str], bool, bool]]:
    jobs: List[Tuple[str, List[str], List[str], str, Path, List[str], bool, bool]] = []
    machine = platform.machine().lower()
    host_is_x86 = machine in ("x86_64", "amd64", "i386", "i686")
    host_is_arm64 = machine in ("aarch64", "arm64")

    host_cc = cc_env.split()
    host_disasm = find_disassembler(cross=False)

    host_flag_sets: List[List[str]] = [[opt] for opt in OPT_LEVELS]
    host_flag_sets.append(["-O3", "-DSAFE_PQC_FORCE_PURE_C99"])
    if host_is_x86:
        if compiler_supports_flags(host_cc, ["-msse4.1", "-mno-avx512f", "-mpclmul", "-maes"]):
            host_flag_sets.append(["-O3", "-msse4.1", "-mno-avx512f", "-mpclmul", "-maes"])
        if compiler_supports_flags(host_cc, ["-mavx2", "-mno-avx512f", "-maes", "-mpclmul"]):
            host_flag_sets.append(["-O3", "-mavx2", "-mno-avx512f", "-maes", "-mpclmul"])
    elif host_is_arm64:
        if compiler_supports_flags(host_cc, ["-march=armv8-a+crypto"]):
            host_flag_sets.append(["-O3", "-march=armv8-a+crypto"])

    idx = 0
    for flags in host_flag_sets:
        for src in AUDIT_SRCS:
            idx += 1
            obj = tmpdir / f"obj_{idx}.o"
            jobs.append((f"host({cc_env})", host_cc, flags, src, obj, host_disasm, host_is_x86, False))

    if cross:
        cross_disasm = find_disassembler(cross=True)
        zig_bin = shutil.which("zig")
        aarch64_gcc = shutil.which("aarch64-linux-gnu-gcc")

        cross_targets: List[Tuple[str, Optional[List[str]], List[str], bool]] = []
        if aarch64_gcc:
            cross_targets.append(("aarch64-gcc", [aarch64_gcc], ["-march=armv8-a+crypto"], False))
        elif zig_bin:
            cross_targets.append(("aarch64-zig", [zig_bin, "cc", "-target", "aarch64-linux-musl", "-Wno-option-ignored"], [], False))

        if zig_bin:
            cross_targets.extend([
                ("i386-zig",    [zig_bin, "cc", "-target", "x86-linux-musl", "-Wno-option-ignored"], [], True),
                ("riscv64-zig", [zig_bin, "cc", "-target", "riscv64-linux-musl", "-Wno-option-ignored"], [], False),
                ("s390x-zig",   [zig_bin, "cc", "-target", "s390x-linux-musl", "-Wno-option-ignored"], [], False),
                ("mips32be-zig", [zig_bin, "cc", "-target", "mips-linux-musleabi", "-Wno-option-ignored"], [], False),
            ])
        else:
            raise RuntimeError("--cross requested, but 'zig' was not found in PATH")

        for tgt_name, tgt_cc, extra_isa, tgt_is_x86 in cross_targets:
            if tgt_cc is None:
                continue
            for opt in OPT_LEVELS:
                flags = [opt] + extra_isa
                for src in AUDIT_SRCS:
                    idx += 1
                    obj = tmpdir / f"obj_{idx}.o"
                    jobs.append((tgt_name, tgt_cc, flags, src, obj, cross_disasm, tgt_is_x86, False))

    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit compiled safe-pqc objects for zero DIV/FP-div/soft-div/EVEX instructions."
    )
    parser.add_argument(
        "--cross",
        action="store_true",
        help="Also cross-compile and audit aarch64, i386, riscv64, s390x (64b BE), and mips (32b BE).",
    )
    parser.add_argument(
        "--cc",
        default=os.environ.get("CC", "cc"),
        help="Host C compiler command (default: $CC or cc).",
    )
    args = parser.parse_args()

    all_errors: List[str] = []
    with tempfile.TemporaryDirectory(prefix="safe_pqc_audit_") as tmp:
        tmpdir = Path(tmp)
        jobs = build_jobs(tmpdir, args.cc, args.cross)
        workers = min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(compile_and_audit_one, j) for j in jobs]
            for fut in as_completed(futures):
                _, errs = fut.result()
                if errs:
                    all_errors.extend(errs)

    if all_errors:
        for e in sorted(all_errors):
            print(f"[AUDIT FAIL] {e}", file=sys.stderr)
        print(
            f"[audit_binaries] FAILED: {len(all_errors)} violation(s) across {len(jobs)} object build(s).",
            file=sys.stderr,
        )
        return 1

    mode_str = "host + 5 cross-architectures (aarch64, i386, riscv64, s390x, mips)" if args.cross else f"host ({args.cc})"
    print(
        f"[audit_binaries] PASS: {len(jobs)} object build(s) verified across {mode_str} "
        "(0 DIV/IDIV/UDIV/SDIV/REM/FDIV/FSQRT, 0 soft-div relocations, 0 EVEX bytes)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
