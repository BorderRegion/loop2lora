"""Reproduce the closed-decode clock and optional-row certificates from the archived device trace."""
import argparse
import filecmp
import os
from pathlib import Path
import subprocess
import sys


def main(output):
    root = Path(__file__).resolve().parents[2]
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected an empty output directory: {output}")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    env = os.environ | dict(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", MUSA_VISIBLE_DEVICES="")
    for name in ("elastic_live_decisions", "elastic_live_decisions_audit"):
        subprocess.run([sys.executable, root/"scripts"/(name+".py"), output], cwd=root, env=env, timeout=15, check=True)
    for name in ("panels.json", "first-divergence.json", "audit.json"):
        if not filecmp.cmp(output/name, root/"evidence/229"/name, shallow=False):
            raise ValueError(f"Archived output differs at {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
