#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""
Builds and executes head-to-head microbenchmarks across bench_common and all
13 scheme modules at -O3 with native ISA acceleration flags, emitting structured
Markdown and JSON reports.

Invocation:
  python3 scripts/run_bench.py
  python3 scripts/run_bench.py --quick
  python3 scripts/run_bench.py --out build/bench_report.txt
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

COMMON_SRCS: List[str] = [
    "common/safe_ctdiv.c",
    "common/safe_posit.c",
    "common/safe_zeroize.c",
]

BENCH_TARGETS: List[Tuple[str, List[str]]] = [
    ("common", ["tests/bench_common.c"]),
    ("falcon", ["falcon/safe_falcon.c", "falcon/bench_falcon.c"]),
    ("sqisign", ["sqisign/safe_sqisign.c", "sqisign/bench_sqisign.c"]),
    ("mayo", ["mayo/safe_mayo.c", "mayo/bench_mayo.c"]),
    ("uov", ["uov/safe_uov.c", "uov/bench_uov.c"]),
    ("qruov", ["qruov/safe_qruov.c", "qruov/bench_qruov.c"]),
    ("snova", ["snova/safe_snova.c", "snova/bench_snova.c"]),
    ("sdith", ["sdith/safe_sdith.c", "sdith/bench_sdith.c"]),
    ("mqom", ["mqom/safe_mqom.c", "mqom/bench_mqom.c"]),
    ("faest", ["faest/safe_faest.c", "faest/bench_faest.c"]),
    ("bike", ["bike/safe_bike.c", "bike/bench_bike.c"]),
    ("mceliece", ["mceliece/safe_mceliece.c", "mceliece/bench_mceliece.c"]),
    ("mldsa", ["mldsa/safe_mldsa.c", "mldsa/bench_mldsa.c"]),
    ("sntrup761", ["sntrup761/safe_sntrup761.c", "sntrup761/bench_sntrup761.c"]),
]


def detect_cpu_model() -> str:
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith(("model name", "cpu model", "processor\t:")):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip() and not parts[1].strip().isdigit():
                        return parts[1].strip()
    except OSError:
        pass
    try:
        proc = subprocess.run(["lscpu"], capture_output=True, text=True)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if "model name:" in line.lower():
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def detect_compiler_version(cc_cmd: List[str]) -> str:
    try:
        proc = subprocess.run(cc_cmd + ["--version"], capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0]
    except OSError:
        pass
    return " ".join(cc_cmd)


def probe_isa_flags(cc_cmd: List[str], tmpdir: Path) -> List[str]:
    machine = platform.machine().lower()
    candidates: List[List[str]] = []
    if machine in ("x86_64", "amd64"):
        candidates = [
            ["-mavx2", "-mno-avx512f", "-maes", "-mpclmul"],
            ["-msse4.1", "-mno-avx512f", "-maes", "-mpclmul"],
        ]
    elif machine in ("aarch64", "arm64"):
        candidates = [
            ["-mcpu=native", "-march=armv8-a+crypto"],
            ["-mcpu=native"],
            ["-march=armv8-a+crypto"],
        ]

    probe_c = tmpdir / "isa_probe.c"
    probe_bin = tmpdir / "isa_probe"
    probe_c.write_text("int main(void) { return 0; }\n", encoding="utf-8")

    for flags in candidates:
        cproc = subprocess.run(
            cc_cmd + ["-std=c99", "-O3", "-Werror"] + flags + [str(probe_c), "-o", str(probe_bin)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if cproc.returncode == 0:
            rproc = subprocess.run([str(probe_bin)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if rproc.returncode == 0:
                return flags
    return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and run all 14 safe-pqc microbenchmark suites.")
    parser.add_argument("--quick", action="store_true", help="Pass --quick to benchmark binaries.")
    parser.add_argument("--cc", default=os.environ.get("CC", "gcc"), help="C compiler (default: $CC or gcc).")
    parser.add_argument("--out", default=os.environ.get("SAFE_PQC_BENCH_OUT", ""), help="Output report file path.")
    parser.add_argument("--only", default="", help="Comma-separated subset of benchmark names to run.")
    args = parser.parse_args()

    quick = args.quick or os.environ.get("QUICK", "") == "1"
    cc_cmd = args.cc.split()
    machine = platform.machine().lower()
    cpu_model = detect_cpu_model()
    cc_ver = detect_compiler_version(cc_cmd)

    selected = set(s.strip() for s in args.only.split(",") if s.strip()) if args.only else set()

    records: List[Dict[str, object]] = []
    md_sections: List[str] = []

    with tempfile.TemporaryDirectory(prefix="safe_pqc_bench_") as tmp:
        tmpdir = Path(tmp)
        isa_flags = probe_isa_flags(cc_cmd, tmpdir)
        base_cflags = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O3"] + isa_flags + ["-Iinclude"]

        common_objs: List[str] = []
        for idx, csrc in enumerate(COMMON_SRCS):
            obj = tmpdir / f"common_{idx}.o"
            subprocess.run(
                cc_cmd + base_cflags + ["-c", str(REPO_ROOT / csrc), "-o", str(obj)],
                cwd=str(REPO_ROOT),
                check=True,
            )
            common_objs.append(str(obj))

        header_lines = [
            f"# safe-pqc Microbenchmark Report ({machine})",
            "",
            f"- Timestamp (UTC): {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
            f"- Architecture: `{machine}`",
            f"- CPU: `{cpu_model}`",
            f"- Compiler: `{cc_ver}`",
            f"- Flags: `{' '.join(base_cflags)}`",
            f"- Mode: `{'quick' if quick else 'full'}`",
            "",
        ]

        for name, rel_srcs in BENCH_TARGETS:
            if selected and name not in selected:
                continue
            bin_path = tmpdir / f"bench_{name}"
            src_paths = [str(REPO_ROOT / s) for s in rel_srcs]
            compile_cmd = cc_cmd + base_cflags + src_paths + common_objs + ["-o", str(bin_path)]
            print(f"[bench] compiling bench_{name} ...", file=sys.stderr)
            subprocess.run(compile_cmd, cwd=str(REPO_ROOT), check=True)

            run_cmd = [str(bin_path)] + (["--quick"] if quick else [])
            print(f"[bench] running bench_{name} ...", file=sys.stderr)
            t0 = time.monotonic()
            proc = subprocess.run(run_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
            elapsed = time.monotonic() - t0
            out_text = proc.stdout.strip()

            records.append({
                "module": name,
                "elapsed_sec": round(elapsed, 3),
                "output": out_text,
            })
            md_sections.extend([
                f"## {name} (`{elapsed:.2f}s`)",
                "",
                "```text",
                out_text,
                "```",
                "",
            ])

        payload = {
            "architecture": machine,
            "cpu_model": cpu_model,
            "compiler": cc_ver,
            "cflags": base_cflags,
            "quick": quick,
            "benchmarks": records,
        }

        full_report = "\n".join(
            header_lines
            + md_sections
            + ["## Structured JSON", "", "```json", json.dumps(payload, indent=2), "```", ""]
        )

    out_path_str = args.out
    if not out_path_str:
        default_dir = REPO_ROOT / "build"
        default_dir.mkdir(parents=True, exist_ok=True)
        out_path = default_dir / f"bench_{machine}.txt"
    else:
        out_path = Path(out_path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    out_path.write_text(full_report, encoding="utf-8")
    print(full_report)
    print(f"[bench] saved report to {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
