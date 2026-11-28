"""Rebuild every scheduling result from the archived proposals and prior evidence."""
import argparse
import filecmp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main(output):
    root = Path(__file__).resolve().parents[2]
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected an empty directory: {output}")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    env = os.environ | dict(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                            OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                            CUDA_VISIBLE_DEVICES="", MUSA_VISIBLE_DEVICES="")
    archived = root / "evidence/226"
    for name in ("clock.json", "drafts.jsonl"):
        shutil.copyfile(archived / name, output / name)
    sources = root / "scripts"
    with tempfile.TemporaryDirectory(prefix="elastic-deadline-replay-") as path:
        sandbox = Path(path)
        inputs = sandbox / "evidence"
        inputs.mkdir()
        for folder in (root / "evidence").iterdir():
            if folder.is_dir() and folder.name.isdigit() and int(folder.name) < 226:
                (inputs / folder.name).symlink_to(folder, target_is_directory=True)
        (inputs / "226").symlink_to(output, target_is_directory=True)

        def run(*args):
            subprocess.run(args, cwd=sandbox, env=env, check=True, timeout=40)

        def build(name):
            lib = sandbox / (name + ".so")
            run("g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2", "-shared", "-fPIC",
                sources / f"elastic_deadline_{name}.cpp", "-o", lib)
            return lib

        calendar, choices, reverse = (build(name) for name in ("calendar", "choices", "reverse"))
        for name, args in (("measure", (calendar,)), ("frontier", (choices, calendar)),
                           ("physics", (choices, calendar)), ("readouts", (choices, calendar)),
                           ("extra", ()), ("sensitivity", (choices, calendar, reverse)), ("audit", (reverse,))):
            result = output / (name + ".json")
            run(sys.executable, sources / f"elastic_deadline_{name}.py", *args, result)
            if not filecmp.cmp(archived / result.name, result, shallow=False):
                raise ValueError(f"Clean calculation differs from {archived / result.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
