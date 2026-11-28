"""Run one declared seven-client feasibility case."""
import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import digest
from elastic_deadline_programs import evidence, read
from elastic_seven_interleave import Interleave


MASTERS = {"terminal": ("frontier.json", ("arms", "mix", "full")),
           "detached": ("readouts.json", ("ideal",))}


def main(library, accounts, layout, modes, keep, output):
    panel, _, _, _ = evidence()
    data = read(accounts)
    name, keys = MASTERS[layout]
    source = Path("evidence/226") / name
    master = read(source)
    for key in keys:
        master = master[key]
    solver = Interleave(library, panel, data["guests"], data["deadline_ns"])
    result = solver.solve(master, modes, keep)
    if list(modes) == ["ignore"] * 3:
        assert result["finish_ns"] == master["finish_ns"]
    with output.open("x") as stream:
        json.dump(dict(layout=layout, sources={source.name:digest(source), accounts.name:digest(accounts)},
                       result=result),stream,separators=(",",":"))
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library",type=Path)
    cli.add_argument("accounts",type=Path)
    cli.add_argument("layout",choices=MASTERS)
    cli.add_argument("modes",nargs=3,choices=("ignore","native","sources","gift"))
    cli.add_argument("output",type=Path)
    cli.add_argument("--witness",action="store_true")
    args = cli.parse_args()
    main(args.library,args.accounts,args.layout,args.modes,args.witness,args.output)
