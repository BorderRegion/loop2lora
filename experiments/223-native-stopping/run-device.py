"""Run the registered native prefix query once on the S4000 and record its complete wall clock."""

import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    folder = Path("evidence/223")
    source = Path("scratch/223-code")
    plan_path = source / "evidence/223/plan.json"
    plan = json.loads(plan_path.read_bytes())
    command = ["/usr/bin/python", "-u", str(source / "scripts/elastic_stopping_collect.py"),
               "assets/ouro", "evidence/207/trace-prompts.json", "scratch/207-inputs/request-token-ids.json",
               str(plan_path), str(folder / "native.jsonl")]
    env = {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "scratch/223-code/scripts:scripts:scratch/ouro-hf:../looped-rope-quant/hf4"}
    with Path("scratch/207-device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (folder / "process.txt").open("x") as log, (folder / "clock.json").open("x") as clock:
            start = time.monotonic_ns()
            child = subprocess.Popen(command, env=os.environ | env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            timeout = False
            try:
                # Leave a second for SIGKILL and process teardown inside the registered 70 s.
                child.wait(timeout=plan["hard_process_seconds"] - 1 - (time.monotonic_ns() - start) / 1e9)
            except subprocess.TimeoutExpired:
                timeout = True
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            elapsed = time.monotonic_ns() - start
            json.dump(dict(job="native", charge="semantics", command=command, environment=env,
                           elapsed_ns=elapsed, hard_limit_s=plan["hard_process_seconds"],
                           returncode=child.returncode, timeout=timeout), clock, indent=2)
            clock.write("\n")
            return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
