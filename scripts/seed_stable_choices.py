"""Count shallow errors that persist when the eight-loop teacher uses an independent seed."""

import argparse
import json
from pathlib import Path

import numpy as np

from logit_direction import digest


def main(args):
    report = json.loads(args.report.read_text())
    if report["hashes"][str(args.rows)]!=digest(args.rows):
        raise ValueError("Changed seed observations")
    rows = np.load(args.rows,allow_pickle=False)
    result = {}
    for d in ("wiki_test","pg19"):
        held = rows["domain"]==d
        base,t,other = (rows[k][held] for k in ("original_shallow","teacher","ind_teacher"))
        stable = t==other
        error = base!=t
        docs = rows["document"][held]
        rng = np.random.default_rng(190011)
        groups = np.unique(docs)
        tally = np.array([[int(stable[docs==i].sum()),int((docs==i).sum())] for i in groups])
        draws = tally[rng.integers(len(groups),size=(4096,len(groups)))].sum(axis=1)
        agrees = float(stable.mean())
        result[d] = dict(positions=len(t),independent_teachers_agree=int(stable.sum()),
            wrong_with_original=int(error.sum()),wrong_on_both_with_same_teacher_choice=int((error&stable).sum()),
            original_wrong_independent_agrees_with_shallow=int((error&(base==other)).sum()),
            original_wrong_both_teachers_and_shallow_all_distinct=int((error&~stable&(base!=other)).sum()),
            empirical_pair_oracle_mean_agreement=(1+agrees)/2,
            agreement=agrees,agreement_document_bootstrap_95=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),
            plug_in_seed_blind_interval=[agrees,float(np.sqrt(agrees))])
    print(json.dumps(dict(domains=result,hashes={str(p):digest(p) for p in (args.rows,args.report,Path(__file__))}),
                     indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("rows","report"):
        p.add_argument(x,type=Path)
    main(p.parse_args())
