"""Replay the active-history capacity and work panels with a single CPU and no device."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time


def main(args):
    root=Path(__file__).resolve().parents[2]
    archive=root/"evidence/232"
    output=args.output.resolve()
    output.mkdir(exist_ok=True,parents=True)
    if any(output.iterdir()):
        raise ValueError("An empty output directory is required")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    env=os.environ|dict(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                        PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",MUSA_VISIBLE_DEVICES="")
    charges={}
    def run(label,program,*options):
        start=time.monotonic()
        before=resource.getrusage(resource.RUSAGE_CHILDREN)
        subprocess.run(["prlimit","--as=1073741824","--cpu=29","--",sys.executable,
                        root/"scripts"/f"elastic_history_{program}.py",*options],cwd=root,env=env,check=True,timeout=30)
        after=resource.getrusage(resource.RUSAGE_CHILDREN)
        charges[label]=dict(wall_s=round(time.monotonic()-start,4),
            cpu_s=round(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,4))
    shutil.copyfile(args.releases or archive/"releases.json",output/"releases.json")
    if args.token_cache:
        run("topology","service","topology",args.token_cache.resolve(),output/"topology.json")
    else:
        shutil.copyfile(archive/"topology.json",output/"topology.json")
    run("pressure","pressure",output/"pressure.json")
    run("calendars","service","calendars",output/"topology.json",output/"calendars.json","--releases",output/"releases.json")
    run("deadlines","deadlines",output/"deadlines.json")
    run("debt","debt",output)
    run("audit","audit",output)
    if output!=archive:
        for p in output.iterdir():
            if not filecmp.cmp(p,archive/p.name,shallow=False):
                raise ValueError(f"Different replay for {p.name}")
    if args.timings:
        with args.timings.open("x") as f:
            json.dump(charges,f,indent=2)
            f.write("\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--token-cache",type=Path)
    cli.add_argument("--releases",type=Path)
    cli.add_argument("--timings",type=Path)
    main(cli.parse_args())
