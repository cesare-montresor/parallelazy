#!/usr/bin/env python3
"""Run a suite of Python profiling and analysis tools against a target script.

Tools supported:
  - cprofile      (stdlib)   cProfile + pstats summary (+ snakeviz hint)
  - tracemalloc   (stdlib)   Python memory allocation snapshot
  - timeit        (stdlib)   Repeated wall-clock micro-benchmark of a target expr
  - torch         (PyTorch)  torch.profiler CPU/CUDA summary + Perfetto/Chrome trace
  - py-spy        (optional) Sampling flamegraph across threads & subprocesses
  - pyinstrument  (optional) Wall-clock statistical call tree (HTML + text)
  - viztracer     (optional) Multi-process / multi-thread timeline trace (Perfetto)
  - scalene       (optional) CPU (Python vs native) + memory + GPU profiler
  - memray        (optional) Python + native memory allocation flamegraph
  - line_profiler (optional) Line-by-line timing via kernprof (needs @profile)

Examples:
  .venv/bin/python profile_suite.py profile_bottlenecks.py
  .venv/bin/python profile_suite.py profile_bottlenecks.py --tools cprofile,tracemalloc,py-spy
  .venv/bin/python profile_suite.py my_script.py -- --my-arg 123
  .venv/bin/python profile_suite.py --list
"""

from __future__ import annotations

import argparse
import cProfile
import datetime as dt
import importlib.util
import io
import os
import pstats
import runpy
import shutil
import subprocess
import sys
import time
import timeit
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


ALL_TOOLS = (
    "cprofile",
    "tracemalloc",
    "torch",
    "py-spy",
    "pyinstrument",
    "viztracer",
    "scalene",
    "memray",
    "line_profiler",
    "timeit",
)

INSTALL_HINTS = {
    "py-spy": "pip install py-spy",
    "pyinstrument": "pip install pyinstrument",
    "viztracer": "pip install viztracer",
    "scalene": "pip install scalene",
    "memray": "pip install memray",
    "line_profiler": "pip install line-profiler",
    "snakeviz": "pip install snakeviz",
    "torch": "pip install torch",
}


@dataclass
class ToolResult:
    name: str
    status: str  # OK | SKIPPED | FAILED
    duration_s: float
    outputs: list[Path]
    note: str = ""


def _find_bin(name: str) -> str | None:
    venv_bin = Path(sys.executable).resolve().parent
    candidate = venv_bin / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which(name)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _run_subprocess(cmd: list[str], log_path: Path, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    log_path.write_text(
        f"$ {' '.join(cmd)}\n\n{proc.stdout}",
        encoding="utf-8",
    )
    return proc


# ---------------------------------------------------------------------------
# Internal in-process entry points (invoked in a fresh child Python process so
# each profiler runs isolated and never interferes with another profiler).
# ---------------------------------------------------------------------------


def _exec_target(target: Path, target_args: list[str]) -> None:
    old_argv = sys.argv[:]
    target_dir = str(target.resolve().parent)
    added_path = False
    if target_dir not in sys.path:
        sys.path.insert(0, target_dir)
        added_path = True
    try:
        sys.argv = [str(target), *target_args]
        runpy.run_path(str(target), run_name="__main__")
    finally:
        sys.argv = old_argv
        if added_path and target_dir in sys.path:
            sys.path.remove(target_dir)


def _internal_cprofile(target: Path, target_args: list[str], out_dir: Path) -> None:
    prof_file = out_dir / "cprofile.prof"
    txt_file = out_dir / "cprofile_top.txt"
    pr = cProfile.Profile()
    pr.enable()
    try:
        _exec_target(target, target_args)
    finally:
        pr.disable()
        pr.dump_stats(str(prof_file))

    buf = io.StringIO()
    buf.write("=== Top 30 by cumulative time ===\n")
    pstats.Stats(pr, stream=buf).strip_dirs().sort_stats("cumulative").print_stats(30)
    buf.write("\n=== Top 30 by internal (self) time ===\n")
    pstats.Stats(pr, stream=buf).strip_dirs().sort_stats("tottime").print_stats(30)
    txt_file.write_text(buf.getvalue(), encoding="utf-8")


def _internal_tracemalloc(target: Path, target_args: list[str], out_dir: Path) -> None:
    txt_file = out_dir / "tracemalloc_top.txt"
    tracemalloc.start(1)
    try:
        _exec_target(target, target_args)
    finally:
        current, peak = tracemalloc.get_traced_memory()
        snapshot = tracemalloc.take_snapshot()
        tracemalloc.stop()

    lines = [
        f"Current traced memory: {current / (1024 * 1024):.2f} MiB",
        f"Peak traced memory:    {peak / (1024 * 1024):.2f} MiB",
        "",
        "=== Top 25 allocations by file:line ===",
    ]
    for idx, stat in enumerate(snapshot.statistics("lineno")[:25], start=1):
        lines.append(f"{idx:2d}. {stat}")
    txt_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _internal_torch(target: Path, target_args: list[str], out_dir: Path) -> None:
    import torch
    from torch.profiler import ProfilerActivity, profile

    trace_file = out_dir / "torch_trace.json"
    txt_file = out_dir / "torch_profiler_summary.txt"
    activities = [ProfilerActivity.CPU]
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        activities.append(ProfilerActivity.CUDA)

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        _exec_target(target, target_args)

    prof.export_chrome_trace(str(trace_file))
    sort_key = "cuda_time_total" if has_cuda else "cpu_time_total"
    summary = prof.key_averages().table(sort_by=sort_key, row_limit=40)
    txt_file.write_text(summary + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Tool runners
# ---------------------------------------------------------------------------


def run_cprofile(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    t0 = time.perf_counter()
    log = out_dir / "cprofile_run.log"
    cmd = [sys.executable, __file__, "--_internal", "cprofile", str(out_dir), str(target), "--", *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    outputs = [p for p in [out_dir / "cprofile_top.txt", out_dir / "cprofile.prof"] if p.exists()]
    if proc.returncode != 0:
        return ToolResult("cprofile", "FAILED", dt_s, [*outputs, log], f"exit {proc.returncode}; see {log.name}")
    hint = "view with: snakeviz " + str(out_dir / "cprofile.prof") if _find_bin("snakeviz") else "install snakeviz to browse .prof"
    return ToolResult("cprofile", "OK", dt_s, outputs, hint)


def run_tracemalloc(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    t0 = time.perf_counter()
    log = out_dir / "tracemalloc_run.log"
    cmd = [sys.executable, __file__, "--_internal", "tracemalloc", str(out_dir), str(target), "--", *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    out = out_dir / "tracemalloc_top.txt"
    if proc.returncode != 0:
        return ToolResult("tracemalloc", "FAILED", dt_s, [log], f"exit {proc.returncode}; see {log.name}")
    return ToolResult("tracemalloc", "OK", dt_s, [out] if out.exists() else [log], "main-process Python allocations")


def run_torch(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    if not _has_module("torch"):
        return ToolResult("torch", "SKIPPED", 0.0, [], f"not installed ({INSTALL_HINTS['torch']})")
    t0 = time.perf_counter()
    log = out_dir / "torch_run.log"
    cmd = [sys.executable, __file__, "--_internal", "torch", str(out_dir), str(target), "--", *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    outputs = [p for p in [out_dir / "torch_profiler_summary.txt", out_dir / "torch_trace.json"] if p.exists()]
    if proc.returncode != 0:
        return ToolResult("torch", "FAILED", dt_s, [*outputs, log], f"exit {proc.returncode}; see {log.name}")
    return ToolResult("torch", "OK", dt_s, outputs, "open torch_trace.json in ui.perfetto.dev")


def run_pyspy(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    exe = _find_bin("py-spy")
    if not exe:
        return ToolResult("py-spy", "SKIPPED", 0.0, [], f"not installed ({INSTALL_HINTS['py-spy']})")
    t0 = time.perf_counter()
    svg = out_dir / "pyspy_flamegraph.svg"
    log = out_dir / "pyspy_run.log"
    cmd = [exe, "record", "--subprocesses", "-o", str(svg), "--", sys.executable, str(target), *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    if proc.returncode != 0:
        note = f"exit {proc.returncode}; on Linux may need sudo or kernel.yama.ptrace_scope=0"
        return ToolResult("py-spy", "FAILED", dt_s, [log], note)
    return ToolResult("py-spy", "OK", dt_s, [svg], "open SVG in browser")


def run_pyinstrument(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    if not _has_module("pyinstrument"):
        return ToolResult("pyinstrument", "SKIPPED", 0.0, [], f"not installed ({INSTALL_HINTS['pyinstrument']})")
    t0 = time.perf_counter()
    html = out_dir / "pyinstrument.html"
    log = out_dir / "pyinstrument_run.log"
    cmd = [sys.executable, "-m", "pyinstrument", "-r", "html", "-o", str(html), str(target), *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return ToolResult("pyinstrument", "FAILED", dt_s, [log], f"exit {proc.returncode}; see {log.name}")
    return ToolResult("pyinstrument", "OK", dt_s, [html], "open HTML in browser")


def run_viztracer(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    exe = _find_bin("viztracer")
    if not exe:
        return ToolResult("viztracer", "SKIPPED", 0.0, [], f"not installed ({INSTALL_HINTS['viztracer']})")
    t0 = time.perf_counter()
    trace = out_dir / "viztracer.json"
    log = out_dir / "viztracer_run.log"
    cmd = [exe, "--log_multiprocess", "-o", str(trace), "--", str(target), *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return ToolResult("viztracer", "FAILED", dt_s, [log], f"exit {proc.returncode}; see {log.name}")
    return ToolResult("viztracer", "OK", dt_s, [trace], "open in ui.perfetto.dev or vizviewer")


def run_scalene(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    if not _has_module("scalene"):
        return ToolResult("scalene", "SKIPPED", 0.0, [], f"not installed ({INSTALL_HINTS['scalene']})")
    t0 = time.perf_counter()
    html = out_dir / "scalene.html"
    log = out_dir / "scalene_run.log"
    cmd = [sys.executable, "-m", "scalene", "run", "--html", "--outfile", str(html), str(target), *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return ToolResult("scalene", "FAILED", dt_s, [log], f"exit {proc.returncode}; see {log.name}")
    return ToolResult("scalene", "OK", dt_s, [html], "open HTML in browser")


def run_memray(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    if not _has_module("memray"):
        return ToolResult("memray", "SKIPPED", 0.0, [], f"not installed ({INSTALL_HINTS['memray']})")
    t0 = time.perf_counter()
    bin_file = out_dir / "memray.bin"
    html = out_dir / "memray_flamegraph.html"
    log = out_dir / "memray_run.log"
    cmd = [sys.executable, "-m", "memray", "run", "-f", "-o", str(bin_file), str(target), *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    if proc.returncode != 0:
        return ToolResult("memray", "FAILED", time.perf_counter() - t0, [log], f"exit {proc.returncode}; see {log.name}")
    fg_log = out_dir / "memray_flamegraph.log"
    fg_cmd = [sys.executable, "-m", "memray", "flamegraph", "-f", "-o", str(html), str(bin_file)]
    fg_proc = _run_subprocess(fg_cmd, fg_log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    if fg_proc.returncode != 0:
        return ToolResult("memray", "FAILED", dt_s, [bin_file, fg_log], f"flamegraph exit {fg_proc.returncode}")
    return ToolResult("memray", "OK", dt_s, [html, bin_file], "open HTML flamegraph in browser")


def run_line_profiler(target: Path, target_args: list[str], out_dir: Path, timeout: int | None) -> ToolResult:
    exe = _find_bin("kernprof")
    if not exe:
        return ToolResult("line_profiler", "SKIPPED", 0.0, [], f"not installed ({INSTALL_HINTS['line_profiler']})")
    t0 = time.perf_counter()
    lprof = out_dir / "line_profiler.lprof"
    log = out_dir / "line_profiler.txt"
    cmd = [exe, "-l", "-v", "-o", str(lprof), str(target), *target_args]
    proc = _run_subprocess(cmd, log, timeout=timeout)
    dt_s = time.perf_counter() - t0
    if proc.returncode != 0:
        return ToolResult("line_profiler", "FAILED", dt_s, [log], f"exit {proc.returncode}; see {log.name}")
    return ToolResult("line_profiler", "OK", dt_s, [log, lprof], "decorate hot functions with @profile for line stats")


def run_timeit_bench(
    stmt: str | None,
    setup: str,
    number: int,
    repeat: int,
    out_dir: Path,
) -> ToolResult:
    if not stmt:
        return ToolResult("timeit", "SKIPPED", 0.0, [], "pass --timeit-stmt '<expr>' to run a micro-benchmark")
    t0 = time.perf_counter()
    out = out_dir / "timeit.txt"
    try:
        samples = timeit.repeat(stmt=stmt, setup=setup, repeat=repeat, number=number)
        per_call_us = [s / number * 1e6 for s in samples]
        report = (
            f"stmt:   {stmt}\n"
            f"setup:  {setup}\n"
            f"repeat: {repeat}, number: {number}\n"
            f"min:    {min(per_call_us):.3f} us/call\n"
            f"max:    {max(per_call_us):.3f} us/call\n"
            f"runs:   {[round(x, 3) for x in per_call_us]} us/call\n"
        )
        out.write_text(report, encoding="utf-8")
        return ToolResult("timeit", "OK", time.perf_counter() - t0, [out], f"best {min(per_call_us):.3f} us/call")
    except Exception as exc:
        return ToolResult("timeit", "FAILED", time.perf_counter() - t0, [], str(exc))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_tool_inventory() -> None:
    print(f"Python: {sys.executable}\n")
    checks = {
        "cprofile": True,
        "tracemalloc": True,
        "timeit": True,
        "torch": _has_module("torch"),
        "py-spy": _find_bin("py-spy") is not None,
        "pyinstrument": _has_module("pyinstrument"),
        "viztracer": _find_bin("viztracer") is not None,
        "scalene": _has_module("scalene"),
        "memray": _has_module("memray"),
        "line_profiler": _find_bin("kernprof") is not None,
        "snakeviz": _find_bin("snakeviz") is not None,
    }
    missing_pkgs: list[str] = []
    for name, ok in checks.items():
        status = "installed" if ok else f"missing  -> {INSTALL_HINTS.get(name, '')}"
        print(f"  {name:<15} {status}")
        if not ok and name in INSTALL_HINTS:
            missing_pkgs.append(INSTALL_HINTS[name].removeprefix("pip install "))
    if missing_pkgs:
        print("\nInstall all optional tools:")
        print(f"  {sys.executable} -m pip install -e '.[profiling]'")
        print(f"  # or: {sys.executable} -m pip install {' '.join(missing_pkgs)}")


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)

    # Internal dispatch for in-process profilers run in isolated subprocesses.
    if len(raw) >= 4 and raw[0] == "--_internal":
        mode, out_dir_s, target_s = raw[1], raw[2], raw[3]
        rest = raw[4:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        internal_map: dict[str, Callable[[Path, list[str], Path], None]] = {
            "cprofile": _internal_cprofile,
            "tracemalloc": _internal_tracemalloc,
            "torch": _internal_torch,
        }
        internal_map[mode](Path(target_s), rest, Path(out_dir_s))
        return 0

    # Split optional `-- <target args>` before argparse.
    if "--" in raw:
        sep = raw.index("--")
        cli_args, target_args = raw[:sep], raw[sep + 1 :]
    else:
        cli_args, target_args = raw, []

    parser = argparse.ArgumentParser(
        description="Run Python profiling and analysis tools against a target script.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=str(Path(__file__).resolve().parent / "profile_bottlenecks.py"),
        help="Target Python script to profile (default: benchmarks/profile_bottlenecks.py).",
    )
    parser.add_argument(
        "--tools",
        default="all",
        help=f"Comma-separated tools to run or 'all'. Choices: {', '.join(ALL_TOOLS)}",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory (default: profile_reports/<timestamp>).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-tool timeout in seconds (default: 300).",
    )
    parser.add_argument(
        "--timeit-stmt",
        default=None,
        help="Python statement to micro-benchmark with timeit.",
    )
    parser.add_argument(
        "--timeit-setup",
        default="pass",
        help="Setup code for --timeit-stmt.",
    )
    parser.add_argument(
        "--timeit-number",
        type=int,
        default=1000,
        help="Executions per repeat for timeit (default: 1000).",
    )
    parser.add_argument(
        "--timeit-repeat",
        type=int,
        default=5,
        help="Number of timeit repeats (default: 5).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Show which profiling tools are installed and exit.",
    )
    args = parser.parse_args(cli_args)

    if args.list:
        _print_tool_inventory()
        return 0

    target = Path(args.target).resolve()
    if not target.is_file():
        print(f"Error: target script not found: {target}", file=sys.stderr)
        return 2

    if args.tools.strip().lower() == "all":
        selected = list(ALL_TOOLS)
    else:
        selected = [t.strip().lower() for t in args.tools.split(",") if t.strip()]
        unknown = [t for t in selected if t not in ALL_TOOLS]
        if unknown:
            print(f"Error: unknown tools: {', '.join(unknown)}. Valid: {', '.join(ALL_TOOLS)}", file=sys.stderr)
            return 2

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out).resolve() if args.out else (Path.cwd() / "profile_reports" / stamp)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Target:  {target}" + (f" {' '.join(target_args)}" if target_args else ""))
    print(f"Reports: {out_dir}\n")

    runners: dict[str, Callable[[], ToolResult]] = {
        "cprofile": lambda: run_cprofile(target, target_args, out_dir, args.timeout),
        "tracemalloc": lambda: run_tracemalloc(target, target_args, out_dir, args.timeout),
        "torch": lambda: run_torch(target, target_args, out_dir, args.timeout),
        "py-spy": lambda: run_pyspy(target, target_args, out_dir, args.timeout),
        "pyinstrument": lambda: run_pyinstrument(target, target_args, out_dir, args.timeout),
        "viztracer": lambda: run_viztracer(target, target_args, out_dir, args.timeout),
        "scalene": lambda: run_scalene(target, target_args, out_dir, args.timeout),
        "memray": lambda: run_memray(target, target_args, out_dir, args.timeout),
        "line_profiler": lambda: run_line_profiler(target, target_args, out_dir, args.timeout),
        "timeit": lambda: run_timeit_bench(
            args.timeit_stmt, args.timeit_setup, args.timeit_number, args.timeit_repeat, out_dir
        ),
    }

    results: list[ToolResult] = []
    for name in selected:
        print(f"[{name}] running...", flush=True)
        try:
            res = runners[name]()
        except subprocess.TimeoutExpired:
            res = ToolResult(name, "FAILED", float(args.timeout), [], f"timed out after {args.timeout}s")
        results.append(res)
        print(f"[{name}] {res.status} ({res.duration_s:.2f}s) {res.note}", flush=True)

    print("\n=== Summary ===")
    for res in results:
        out_str = ", ".join(p.name for p in res.outputs) if res.outputs else "-"
        print(f"  {res.name:<15} {res.status:<8} {res.duration_s:6.2f}s  {out_str}")
        if res.note:
            print(f"  {'':<15}          {res.note}")
    print(f"\nAll reports saved under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
