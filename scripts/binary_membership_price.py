"""Attribute binary-tilt headroom to vocabulary membership versus its scalar amplitude."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from logit_direction import digest, read
from source_additivity import min_cost


def array(rows,key):
    return np.array([r["values"]["likelihood"][key] for r in rows])


def common_tilt(rows):
    p,q = array(rows,"p_in"),array(rows,"q_in")
    odds = np.log(p)-np.log1p(-p)
    limits = array(rows,"delta")
    return float(brentq(lambda a: np.mean(expit(odds+a)-q),limits.min()-.01,limits.max()+.01))


def main(args):
    original = json.loads(args.summary.read_text())
    geometry = json.loads(args.prices.read_text())
    if original["hashes"].get(str(args.rows))!=digest(args.rows):
        raise ValueError("group evidence changed")
    rows = read(args.rows)
    by_domain = {d:[r for r in rows if r["domain"]==d] for d in ("wiki_test","pg19")}
    domains = {}
    for domain,other in (("wiki_test","pg19"),("pg19","wiki_test")):
        subset = by_domain[domain]
        p,q = array(subset,"p_in"),array(subset,"q_in")
        ref = original["domains"][domain]
        geometry_by_name = geometry["prices"]
        strong = sorted((geometry_by_name[a],y) for a,y in ref["controls"].items())
        price4 = geometry_by_name["native4"]
        native = np.array([r["base"]["kl"] for r in subset])
        optimum = array(subset,"delta")
        def loss(a):
            z = np.logaddexp(np.log(p)+a,np.log1p(-p))
            return native+z-q*a
        err = np.max(np.abs(loss(optimum)-array(subset,"kl")))
        if err>2e-9:
            raise ValueError("group masses failed to reproduce the observed oracle")
        a = common_tilt(by_domain[other])
        actual = loss(a).mean()
        ideal = loss(optimum).mean()
        ideal_cost = min_cost(ideal,strong)
        equivalent_cost = min_cost(actual,strong)
        needed = (actual-ref["controls"]["native6"])
        domains[domain] = dict(common_delta_from_other=a,kl_at_common_delta=float(actual),
            mean_native_kl=float(native.mean()),mean_oracle_kl=float(ideal),
            fraction_of_oracle_gain=float((native.mean()-actual)/(native.mean()-ideal)),
            common_delta_same_kl_ratio=equivalent_cost/price4,
            extra_bytes_at_1_15_with_common_delta=equivalent_cost/1.15-price4,
            extra_bytes_at_1_15_with_oracle_delta=ideal_cost/1.15-price4,kl_minus_native6=float(needed),
            boosted_group_word_count_quantiles=np.quantile(65536-array(subset,"count"),[.1,.5,.9]).tolist(),
            boosted_shallow_mass_quantiles=np.quantile(1-p,[.1,.5,.9]).tolist(),
            boosted_teacher_mass_quantiles=np.quantile(1-q,[.1,.5,.9]).tolist(),
            maximum_reconstruction_error=float(err))
    print(json.dumps(dict(domains=domains,hashes={str(p):digest(p) for p in
        (args.rows,args.summary,args.prices,Path(__file__))}),indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("rows","summary","prices"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
