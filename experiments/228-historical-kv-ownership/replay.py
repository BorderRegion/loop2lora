"""Reproduce the fixed-depth ownership audit and its known positive control on a CPU."""
import argparse
import filecmp
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main(output, peer):
    root = Path(__file__).resolve().parents[2]
    output = output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected an empty output directory: {output}")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    env = os.environ | dict(PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",MUSA_VISIBLE_DEVICES="")
    archive = root/"evidence/228"
    args = []
    if peer:
        args = ["--peer",str(peer.resolve())]
    else:
        shutil.copyfile(archive/"peer-exits.json",output/"peer-exits.json")
    for script,params in (("elastic_kv_ownership",[output,*args]),
                          ("elastic_kv_ownership_audit",[output,output/"audit.json"])):
        subprocess.run([sys.executable,root/"scripts"/(script+".py"),*params],
                       cwd=root,env=env,timeout=15,check=True)
    for p in output.iterdir():
        if not filecmp.cmp(p,archive/p.name,shallow=False):
            raise ValueError(f"Clean result differs at {p.name}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--peer",type=Path,help="Optionally re-import the pinned external positive control")
    args=parser.parse_args()
    main(args.output,args.peer)
