"""Rebuild the seven-client scheduling results from the archived prices and token IDs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(output, token_cache):
    root = Path(__file__).resolve().parents[2]
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected an empty output directory: {output}")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    env = os.environ | {
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "MUSA_VISIBLE_DEVICES": "",
    }

    def invoke(*command):
        subprocess.run(command, cwd=root, env=env, check=True, timeout=40)

    def produce(step, *inputs, name=None):
        path = output / ((name or step) + ".json")
        invoke(sys.executable, f"scripts/elastic_matched_{step}.py", *inputs, path)
        return path

    with tempfile.TemporaryDirectory(prefix="elastic-matched-build-") as temporary:
        libraries = {}
        for script in ("insertion_align", "insertion_reverse", "matched_prefix"):
            library = Path(temporary) / (script + ".so")
            invoke("g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2", "-fPIC", "-shared",
                   f"scripts/elastic_{script}.cpp", "-o", library)
            libraries[script] = library
        prices = produce("prices")
        produce("service", prices, libraries["insertion_align"], libraries["insertion_reverse"])
        critical = produce("evidence", prices, token_cache.resolve(), name="critical")
        prefix = produce("prefix", critical, libraries["matched_prefix"])
        cutoff = produce("cutoff", critical, prefix, libraries["matched_prefix"])
        produce("window", critical, cutoff)
        produce("rescue", critical, cutoff, libraries["matched_prefix"])
        produce("audit", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--token-cache", type=Path, default=Path(__file__).resolve().parents[2] /
                     "scratch/207-inputs/request-token-ids.json", help="Frozen E207 tokenizer output")
    args = cli.parse_args()
    main(args.output, args.token_cache)
