"""Identify each remaining client, its deadline, and its archived proposal sources."""
import argparse
import json
from pathlib import Path

from elastic_arrival_envelope import MANIFEST, digest
from elastic_deadline_programs import DRIVERS, evidence, read
from elastic_flood_service import matched
from elastic_matched_evidence import copy_menu, identifiers
from elastic_whole_inputs import outcome


GUESTS = (16110, 16114, 16145)


def main(cache, output):
    panel, order, _, _ = evidence()
    physics = Path("evidence/226/physics.json")
    end = read(physics)["deadline_ns"]
    tokens = identifiers(cache, GUESTS, read(MANIFEST))
    cohort = {}
    for r in set(order) - set(DRIVERS):
        client = panel.by[r]
        horizon = max(0, min(outcome(client, panel.refs, "earliest") - 1,
                             (end - client.first_due) // client.gap))
        if horizon == 0:
            assert r == 16153
            continue
        words = panel.refs[r]["words"]
        assert len(words) >= horizon + 1
        copies = copy_menu(tokens[r], words, client, horizon, 13)
        mask = None
        if r in panel.tapes:
            mask = [matched(panel.tapes[r][i][0], words[i+1:]) for i in range(horizon)]
        cohort[r] = dict(depth=client.depth, horizon=horizon, words=words[:horizon+1],
                         copy=[row["matched"] for row in copies], copy_records=copies, mask=mask)
    assert [cohort[r]["horizon"] for r in GUESTS] == [17, 14, 1]
    provenance = {str(p): digest(p) for p in (MANIFEST, physics, Path("evidence/223/native.jsonl"),
                  Path("evidence/220/native-index.json"), Path("evidence/220/merged.jsonl"))}
    with output.open("x") as stream:
        json.dump(dict(deadline_ns=end, guests=cohort, sources=provenance,
                       token_cache_sha256=digest(cache)), stream, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    main(args.cache, args.output)
