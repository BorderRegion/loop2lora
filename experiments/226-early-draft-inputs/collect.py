"""Bound the one CPU-only acquisition and record its wall, CPU and resident memory bill."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic_ns, sleep


def main(collector, output, clock):
    if output.exists() or clock.exists():
        raise FileExistsError("Expected fresh output and clock paths")
    cpu_limit = 360
    wall_limit = 120
    memory_limit_kib = 12 * 1024**2
    cores = sorted(os.sched_getaffinity(0))[:4]
    os.sched_setaffinity(0, cores)
    env = os.environ | dict(CUDA_VISIBLE_DEVICES="", MUSA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4",
                            OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-u", str(collector), "assets/ouro", "scratch/219-floodgates", str(output)]
    start = monotonic_ns()
    with subprocess.Popen(command, env=env, preexec_fn=lambda: resource.setrlimit(
            resource.RLIMIT_CPU, (cpu_limit, cpu_limit))) as proc:
        reason = None
        while proc.poll() is None:
            try:
                status = Path(f"/proc/{proc.pid}/status").read_text()
                peak = next((int(s.split()[1]) for s in status.splitlines() if s.startswith("VmHWM:")), 0)
            except FileNotFoundError:
                continue
            if peak > memory_limit_kib or monotonic_ns() - start >= wall_limit * 10**9:
                reason = "peak_rss" if peak > memory_limit_kib else "wall_time"
                proc.kill()
                break
            sleep(0.05)
        rc = proc.wait()
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    with clock.open("x") as f:
        json.dump(dict(command=command, exit=rc, stopped_by=reason, elapsed_ns=monotonic_ns()-start,
                       user_s=ru.ru_utime, system_s=ru.ru_stime, max_rss_kib=ru.ru_maxrss,
                       cores=cores, cpu_limit_s=cpu_limit, wall_limit_s=wall_limit,
                       rss_limit_kib=memory_limit_kib, cuda_visible="", musa_visible=""), f, indent=2)
        f.write("\n")
    if rc != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("collector", "output", "clock"):
        parser.add_argument(item, type=Path)
    args = parser.parse_args()
    main(args.collector, args.output, args.clock)
