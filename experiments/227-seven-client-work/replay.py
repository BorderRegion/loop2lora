"""Rebuild the seven-client feasibility, deleted-client controls and interval relaxation."""
import argparse
import filecmp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main(output, cache):
    root = Path(__file__).resolve().parents[2]
    output = output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Expected an empty output directory: {output}")
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    env = os.environ | dict(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                            OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", MUSA_VISIBLE_DEVICES="")
    stored = root / "evidence/227"
    accounts = output / "accounts.json"

    def run(*args):
        subprocess.run(args,cwd=root,env=env,check=True,timeout=40)

    def script(name,*args):
        run(sys.executable,root/"scripts"/f"elastic_seven_{name}.py",*args)

    if cache:
        script("inputs",cache.resolve(),accounts)
    else:
        shutil.copyfile(stored/"accounts.json",accounts)
    with tempfile.TemporaryDirectory(prefix="elastic-seven-") as tmp:
        def build(name):
            lib = Path(tmp) / (name+".so")
            run("g++","-std=c++17","-Wall","-Wextra","-Werror","-O2","-shared","-fPIC",
                root/"scripts"/f"elastic_seven_{name}.cpp","-o",lib)
            return lib

        engine,reverse = build("calendar"),build("reverse")
        for layout in ("terminal","detached"):
            controls = {"controls":["ignore"]*3,"native":["native"]*3,"gift":["gift"]*3}
            for key in ("010","100","001","110","101","011"):
                controls[key] = ["gift" if bit=="1" else "ignore" for bit in key]
            for key,modes in controls.items():
                flags = ["--witness"] if key.isdigit() else []
                script("case",engine,accounts,layout,*modes,output/f"{layout}-{key}.json",*flags)
        script("windows",accounts,output/"windows.json")
        script("audit",reverse,output,output/"audit.json")
    for file in output.iterdir():
        if not filecmp.cmp(stored/file.name,file,shallow=False):
            raise ValueError(f"Reproduction differs at {file.name}")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--token-cache",type=Path,help="Optionally rebuild the archived context-copy candidates")
    args=cli.parse_args()
    main(args.output,args.token_cache)
