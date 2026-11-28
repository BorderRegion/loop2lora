"""Regenerate the E224 CPU evidence from the archived native words and service prices."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(out):
    root = Path(__file__).resolve().parents[2]
    out = out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Expected an empty output directory: {out}")
    env = os.environ | dict(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                            PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",MUSA_VISIBLE_DEVICES="")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})

    def run(*cmd):
        subprocess.run(cmd,cwd=root,env=env,check=True,timeout=60)

    def produce(script,*args):
        run(sys.executable,"scripts/elastic_insertion_"+script+".py",*args)

    def record(name):
        return out/(name+".json")

    with tempfile.TemporaryDirectory(prefix="elastic-insertion-build-") as tmp:
        forward, reverse = (Path(tmp)/(n+".so") for n in ("align","reverse"))
        for n,lib in (("align",forward),("reverse",reverse)):
            run("g++","-std=c++17","-Wall","-Wextra","-Werror","-O2","-fPIC","-shared",
                f"scripts/elastic_insertion_{n}.cpp","-o",lib)
        produce("clock",record("clock"))
        produce("relax",record("clock"),record("relax"))
        produce("prefix",record("relax"),record("prefix"))
        produce("reorder",record("clock"),record("reorder"))
        produce("programs",forward,record("relax"),record("programs"))
        produce("cohorts",forward,record("reorder"),record("cohorts"))
        produce("order_bounds",record("clock"),record("orders"))
        produce("admit",forward,record("orders"),record("admit"))
        produce("alternatives",forward,record("admit"),record("alternatives"))
        produce("discount",forward,record("prefix"),record("discount"))
        produce("donor",forward,record("discount"),record("donor"))
        produce("clock_audit",out,record("clock-audit"))
        produce("audit",out,reverse,record("audit"))
        produce("notice",out,forward,reverse,record("notice"))
        produce("seventh",out,forward,record("seventh"))
        produce("boundary_audit",out,record("boundary-audit"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
