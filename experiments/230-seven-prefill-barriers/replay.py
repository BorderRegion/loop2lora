"""Reproduce the seven-client work certificates and the two full-arrival ordinary controls."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time


def main(output, timings):
    root = Path(__file__).resolve().parents[2]
    stored = root / "evidence/230"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected an empty directory: {output}")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    env = os.environ | dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                            PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", MUSA_VISIBLE_DEVICES="")
    measurements = {}

    def run(label, *args):
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.monotonic()
        subprocess.run(["prlimit", "--cpu=39", "--as=3221225472", "--", *args],
                       cwd=root, env=env, timeout=40, check=True)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        measurements[label] = dict(wall_s=round(time.monotonic()-start, 4),
                                   cpu_s=round(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime, 4))

    def script(label, name, *args):
        run(label, sys.executable, root/"scripts"/f"elastic_{name}.py", *args)

    def bound(label, mode, limits=None, extra_cut=False):
        flags = ["--guest-upper", *map(str, limits)] if limits is not None else []
        if extra_cut:
            flags.extend(["--checkpoints", "first_conflict", "--method", "highs-ipm"])
        script(label, "barrier_work", mode, output/f"bound-{label}.json", *flags)

    for label, mode in (("free", "all_free"), ("unknown-free", "unknown_free"),
                        ("paid", "paid_perfect"), ("copy", "copy_only")):
        bound(label, mode)
    late = [0]*4 + [12]*10
    for label, limits in (("one", [1]*14), ("two", [2]*14), ("early", [12]*4+[0]*10), ("late", late)):
        bound(label, "paid_perfect", limits)
    bound("conflict-paid", "paid_perfect", extra_cut=True)
    bound("conflict-late", "paid_perfect", late, extra_cut=True)

    with tempfile.TemporaryDirectory(prefix="elastic-barriers-") as temp:
        def compile_library(name):
            lib = Path(temp)/(name+".so")
            run("compile-"+name, "g++", "-O2", "-Wall", "-Wextra", "-Werror", "-std=c++17",
                "-shared", "-fPIC", root/"scripts"/f"elastic_{name}.cpp", "-o", lib)
            return lib

        calendar = compile_library("seven_calendar")
        legacy = Path(temp)/"detached-101.json"
        script("previous-calendar", "seven_case", calendar, root/"evidence/227/accounts.json", "detached",
               "gift", "ignore", "gift", legacy, "--witness")
        if not filecmp.cmp(legacy, root/"evidence/227"/legacy.name, shallow=False):
            raise ValueError("E227 calendar changed")
        for label, mode in (("given", "all_free"), ("paid", "paid_perfect")):
            script("paths-"+label, "barrier_paths", calendar, mode, output/f"paths-{label}.json")
        screen = compile_library("native_cohort_screen")
        script("ordinary", "barrier_cohorts", screen, output/"ordinary.json")
        join = compile_library("insertion_align")
        for quarter in (2, 3):
            script(f"add{quarter}", "barrier_additions", join, output/"ordinary.json", str(quarter),
                   output/f"add{quarter}.json")
    script("audit", "barrier_audit", output)
    if output != stored:
        for p in output.iterdir():
            if not filecmp.cmp(p, stored/p.name, shallow=False):
                raise ValueError(f"Reproduction differs at {p.name}")
    if timings:
        with timings.open("x") as f:
            json.dump(measurements, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--timings", type=Path, help="Optional separate file for local time measurements")
    args = cli.parse_args()
    main(args.output, args.timings)
