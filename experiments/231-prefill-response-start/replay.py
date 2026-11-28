"""Reproduce the prompt/readout, suffix-reset and two native deadline panels on one CPU."""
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


def main(output,cache,timings):
    root=Path(__file__).resolve().parents[2]
    output=output.resolve()
    stored=root/"evidence/231"
    if cache:
        cache=cache.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected an empty output directory: {output}")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    env=os.environ|dict(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",
                        PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",MUSA_VISIBLE_DEVICES="")
    charges={}
    def run(name,*args):
        start=time.monotonic()
        before=resource.getrusage(resource.RUSAGE_CHILDREN)
        subprocess.run(["prlimit","--as=3221225472","--cpu=29","--",*args],env=env,cwd=root,timeout=30,check=True)
        after=resource.getrusage(resource.RUSAGE_CHILDREN)
        charges[name]=dict(wall_s=round(time.monotonic()-start,4),
                           cpu_s=round(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,4))
    def script(name,program,*args):
        run(name,sys.executable,root/"scripts"/f"elastic_{program}.py",*args)
    def same(p,other):
        if not filecmp.cmp(p,other,shallow=False):
            raise ValueError(f"Different output {p.name}")
    flags=["--token-cache",cache] if cache else []
    sources=output/"sources.json"
    script("sources","prefill_sources",sources,*flags)
    script("restart","prefill_restart",output/"restart.json")
    with tempfile.TemporaryDirectory(prefix="elastic-response-start-") as scratch:
        tmp=Path(scratch)
        lib=tmp/"native.so"
        run("compile","g++","-O2","-std=c++17","-Wall","-Wextra","-Werror","-shared","-fPIC",
            root/"scripts/elastic_native_cohort_screen.cpp","-o",lib)
        script("E230-regression","barrier_cohorts",lib,tmp/"ordinary.json")
        for f in ("ordinary.json","ordinary-actions.jsonl.gz"):
            same(tmp/f,root/"evidence/230"/f)
        for q in (2,3):
            full=output/f"q{q}.json"
            script(f"q{q}","prefill_service",lib,sources,str(q),full)
            for mode in ("prompt","shallow","after","head_joint","head_after"):
                key=f"v{q}-{mode}"
                script(key,"prefill_seven",lib,sources,full,mode,output/(key+".json"))
            script(f"tariff{q}","prefill_tariff",output,str(q),output/f"tariff{q}.json")
    script("audit","prefill_audit",output,*flags)
    if output!=stored:
        for p in output.iterdir():
            same(p,stored/p.name)
    if timings:
        with timings.open("x") as f:
            json.dump(charges,f,indent=2)
            f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--token-cache",type=Path,help="Re-extract proposals from the original hashed prompts")
    cli.add_argument("--timings",type=Path,help="Optional file outside the generated evidence directory")
    a=cli.parse_args()
    main(a.output,a.token_cache,a.timings)
