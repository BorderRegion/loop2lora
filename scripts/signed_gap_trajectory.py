"""Test signed motion of the same pair within the observed fourth-round gap."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(panel, capture, envelope, observed):
    docs = {(r["corpus"], r["i"]): r for r in panel if r["kind"] == "document"}
    winners = {(r["corpus"], r["i"], r["arm"]): r["chosen"] for r in panel if r["kind"] == "arm"}
    margins = {(r["corpus"], r["i"]): r["margin"] for r in panel if r["kind"] == "geometry" and r["source"] == "bf4"}
    result = []
    offset = 0
    for r in (v for v in capture if v["kind"] == "document"):
        key = r["corpus"], r["i"]
        if docs[key]["token_sha256"] != r["token_sha256"]:
            raise ValueError("document changed")
        for j in range(r["positions"]):
            idx = offset + j
            start, stop = envelope["offsets"][idx:idx+2]
            if stop - start < 32:
                raise ValueError("incomplete shortlist")
            ids = envelope["words"][start:start+32]
            old = envelope["old"][start:start+32]
            now = envelope["now"][start:start+32]
            if not np.array_equal(ids, observed["ids"][idx]):
                raise ValueError("directed scores refer to different candidates")
            a, b = np.lexsort((ids, -now))[:2]
            gap = float(now[a] - now[b])
            if gap != margins[key][j] or ids[a] != winners[key+("bf4",)][j]:
                raise ValueError("native margin or tie rule changed")
            final = winners[key+("bf8",)][j]
            directed = observed["scores"][idx, :, a] - observed["scores"][idx, :, b]
            result.append((key[0], key[1], j, int(ids[a]), int(ids[b]), final, gap,
                           float(gap - (old[a]-old[b])), *directed.tolist()))
        offset += r["positions"]
    if offset != 3584:
        raise ValueError("position panel changed")
    names = ["domain","doc","position","first","second","final","gap","motion","new_query","past_query","reversed"]
    return {name:np.asarray(column) for name,column in zip(names,zip(*result),strict=True)}


def price(fraction, rates, observation):
    shallow, full, coda = rates
    route = fraction*shallow + (1-fraction)*full
    return dict(free=full/route, paid=full/(route+(1-fraction)*coda+observation))


def group_keys(values):
    _, group = np.unique(values, axis=0, return_inverse=True)
    return group


def hindsight(group, stable):
    impure = np.bincount(group, weights=~stable, minlength=int(group.max())+1) > 0
    return int((~impure[group]).sum())


def within_gap_auc(score, stable, group, documents, rng):
    _, local = np.unique(documents, return_inverse=True)
    n = int(local.max())+1
    wins = np.zeros(n*n)
    pairs = np.zeros(n*n)
    for g in np.unique(group):
        pos = np.flatnonzero(stable & (group == g))
        neg = np.flatnonzero(~stable & (group == g))
        if len(pos) == 0 or len(neg) == 0:
            continue
        delta = score[pos, None] - score[neg]
        keys = (local[pos, None]*n + local[neg]).ravel()
        wins += np.bincount(keys, weights=((delta > 0) + .5*(delta == 0)).ravel(), minlength=n*n)
        pairs += np.bincount(keys, minlength=n*n)
    weights = rng.multinomial(n, np.full(n,1/n), size=1500)
    def totals(matrix):
        return np.einsum("ij,jk,ik->i",weights,matrix.reshape(n,n),weights)
    draw_pairs = totals(pairs)
    valid = draw_pairs > 0
    draws = totals(wins)[valid] / draw_pairs[valid]
    return dict(auc=float(wins.sum()/pairs.sum()), pairs=int(pairs.sum()),
                document_ci=np.quantile(draws,[.025,.975]).tolist())


def cutoff(score, stable, risk):
    order = np.argsort(-score, kind="stable")
    ends = np.flatnonzero(np.r_[score[order][1:] != score[order][:-1], True])
    errors = np.cumsum(~stable[order])
    valid = ends[errors[ends] <= (ends+1)*risk + 1e-12]
    if len(valid) == 0:
        return 0, None
    last = valid[-1]
    return int(last+1), float(score[order[last]])


def main(args):
    start = perf_counter()
    panel, capture = read(args.panel), read(args.capture)
    packing = json.loads(args.packing.read_text())
    if (capture[0]["reference_sha256"] != digest(args.panel) or packing["envelopes_sha256"] != digest(args.envelope)
            or packing["capture_sha256"] != digest(args.capture) or packing["observations_sha256"] != digest(args.observed)
            or capture[-1]["kind"] != "complete" or panel[-1]["kind"] != "complete"
            or capture[-1]["observations_sha256"] != digest(args.observed)):
        raise ValueError("upstream evidence identity or completeness mismatch")
    def unpack(path):
        with np.load(path) as f:
            return {k:f[k] for k in f.files}
    data = records(panel, capture, unpack(args.envelope), unpack(args.observed))
    stable = data["first"] == data["final"]
    second = data["second"] == data["final"]
    prices = json.loads(args.prices.read_text())["prices"]
    coda = json.loads(args.boundary.read_text())["matrix_budget"]["coda_and_head_bytes"]
    rates = (prices["bf16_4"],prices["bf16_8"],coda)
    old_pair_cost = coda - (65536-2)*5280*2
    out = {}
    for domain in ("wiki_test","pg19"):
        test = data["domain"] == domain
        train = ~test
        g,d,y = data["gap"][test],data["motion"][test],stable[test]
        doc = data["doc"][test]
        group = group_keys(g)
        rng = np.random.default_rng(17807)
        fixed = g == .125
        directions = {}
        for signal in ("motion","new_query","past_query","reversed"):
            score = data[signal][test]
            by_sign = []
            for sign in (-1,0,1):
                at = fixed & (np.sign(score)==sign)
                by_sign.append(dict(sign=sign,n=int(at.sum()),first=int(y[at].sum()),second=int(second[test][at].sum())))
            directions[signal] = dict(all=within_gap_auc(score,y,group,doc,rng),
                fixed=within_gap_auc(score[fixed],y[fixed],group[fixed],doc[fixed],rng), fixed_signs=by_sign)
        bounds = {}
        cells = [np.where(group==k)[0] for k in np.unique(group)]
        for name, signal in (("sign",np.sign(d)),("exact",d)):
            def solve(s):
                return hindsight(group_keys(np.column_stack((g,s))),y)
            real = solve(signal)
            null = []
            for _ in range(128):
                shuffled = signal.copy()
                for ix in cells:
                    shuffled[ix] = rng.permutation(signal[ix])
                null.append(solve(shuffled))
            bounds[name] = dict(real=real, same_gap_shuffled_mean=float(np.mean(null)),
                shuffled_interval=np.quantile(null,[.025,.975]).tolist(), price=price(real/len(y),rates,old_pair_cost))
        routes = {}
        for risk in (0,.01,.05):
            for label, alphas in (("ordinary",(0,)),("motion",(0,.5,-.5,1,-1))):
                best = None
                for alpha in alphas:
                    score = data["gap"] + alpha*data["motion"]
                    count, threshold = cutoff(score[train],stable[train],risk)
                    if best is None or count > best[0]:
                        best = count, alpha, threshold
                count,alpha,threshold = best
                yes = (g+alpha*d>=threshold) if threshold is not None else np.zeros(len(g),dtype=bool)
                n = int(yes.sum())
                errors = int((yes&~y).sum())
                routes[f"{label}_{risk:g}"] = dict(alpha=alpha, threshold=threshold, train_accepted=count,
                    accepted=n,errors=errors,conditional_error=errors/n if n else None,
                    price=price(n/len(y),rates,old_pair_cost if alpha else 0))
        out[domain] = dict(n=len(g), fixed=int(fixed.sum()), directions=directions, bounds=bounds, cross_domain=routes)
    with args.rows.open("xb") as file:
        np.savez_compressed(file, **data)
    hashes = {k:digest(getattr(args,k)) for k in ("panel","capture","observed","envelope","packing","prices","boundary","protocol","rows")}
    print(json.dumps(dict(revision=capture[0]["model"],wiki_revision=capture[0]["wiki_revision"],
        pg19_panel_sha256=capture[0]["pg19_panel_sha256"],hashes=hashes, script_sha256=digest(Path(__file__)),
        prices=rates, extra_old_pair=old_pair_cost, domains=out, seconds=perf_counter()-start),indent=2,allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel","capture","observed","envelope","packing","prices","boundary","protocol","rows"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
