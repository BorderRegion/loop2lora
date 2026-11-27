"""Compare the four-loop readout with controls granted the same teacher information."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest
from source_additivity import min_cost


def compare(quant_path, readout_path, scaling_path, positions_path):
    quant = json.loads(quant_path.read_text())
    readout = json.loads(readout_path.read_text())
    scaling = json.loads(scaling_path.read_text())
    for path in (quant_path, readout_path, positions_path):
        if scaling["hashes"][str(path)] != digest(path):
            raise ValueError(f"Source has changed: {path}")

    result = {}
    with np.load(positions_path, allow_pickle=False) as rows:
        for domain, report in scaling["domains"].items():
            mask = rows["domain"] == domain
            docs = rows["document"][mask]
            ordinary = [
                (quant["prices"][name], metric["kl"])
                for name, metric in quant["domains"][domain]["metrics"].items()
                if "oracle" not in name and not name.startswith("ideal")
            ]
            price = readout["active_price"]
            comparisons = {}
            for mode in ("global_hidden", "oracle", "binary"):
                temporal = rows[f"temporal_{mode}__kl"][mask]
                controls = sorted(ordinary + [
                    (price[control], report["metrics"][f"{control}_{mode}"]["kl"])
                    for control in ("lens", "last")
                ])
                matched = min_cost(float(temporal.mean()), controls)
                wins = {}
                for control in ("lens", "last", "shifted"):
                    difference = temporal - rows[f"{control}_{mode}__kl"][mask]
                    wins[control] = {
                        "mean_temporal_minus_control_kl": float(difference.mean()),
                        "documents_favoring_temporal": int(sum(
                            difference[docs == doc].mean() < 0 for doc in np.unique(docs)
                        )),
                    }
                comparisons[mode] = {
                    "same_information_control_bytes": matched,
                    "equivalent_price_ratio": matched / price["temporal"],
                    "comparisons": wins,
                }
            result[domain] = {"documents": len(np.unique(docs)), "modes": comparisons}

    paths = (quant_path, readout_path, scaling_path, positions_path, Path(__file__))
    return {"domains": result, "hashes": {str(p): digest(p) for p in paths}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quant", "readout", "scaling", "positions"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.quant, args.readout, args.scaling, args.positions),
                     indent=2, allow_nan=False))
