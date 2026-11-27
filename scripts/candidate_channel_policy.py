"""Fit and price shortlist policies against deep greedy choices at matched causal prefixes."""

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
import torch

from logit_direction import digest
from source_additivity import affordable_kl, min_cost


AMPLITUDE = 1.7
EXTRA = 128*1024


def base_features(scores):
    margin = scores - scores[:, :1]
    shortlist_mass = np.log(np.exp(margin).sum(axis=1, keepdims=True))
    rank = np.broadcast_to(np.eye(scores.shape[1]), (*scores.shape, scores.shape[1]))
    features = np.stack((margin, margin**2, margin*margin[:, 1:2],
                         margin*shortlist_mass), axis=-1)
    return np.concatenate((features, rank), axis=-1)


def normalized(features, fit):
    scale = np.maximum(np.sqrt(np.square(features[fit]).mean(axis=(0, 1))), 1e-4)
    return torch.as_tensor(features / scale, dtype=torch.float64), scale


def train_scorer(base, x, gaps, possible, label, train, quadratic):
    observations = base[train], x[train], gaps[train], possible[train]
    truth = label[train]
    bdim, channels = base.shape[-1], x.shape[-1]
    dim = bdim + channels + (channels**2 if quadratic else 0)

    def scores(theta, features, signal, original, allowed):
        y = original + features @ theta[:bdim]
        if channels:
            y = y + signal @ theta[bdim:bdim+channels]
        if quadratic:
            coef = theta[bdim+channels:].reshape(channels, channels)
            y = y + ((signal @ coef) * signal).sum(dim=-1)/np.sqrt(channels)
        return y.masked_fill(~allowed, -1e20)

    def objective(theta):
        value = torch.tensor(theta, requires_grad=True)
        logits = scores(value, *observations)
        loss = torch.nn.functional.cross_entropy(logits, truth) + .005*value.square().sum()
        loss.backward()
        return float(loss.detach()), value.grad.numpy()

    solved = minimize(objective, np.zeros(dim), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=45, ftol=1e-11, gtol=2e-5))
    if not np.isfinite(solved.fun) or np.abs(solved.jac).max() > .025:
        raise ValueError(f"Unresolved score fit: {solved.message}, {np.abs(solved.jac).max()}")
    with torch.no_grad():
        y = scores(torch.from_numpy(solved.x), base, x, gaps, possible).numpy()
    stats = dict(loss=float(solved.fun), iterations=int(solved.nit), status=str(solved.message),
                 max_abs_gradient=float(np.abs(solved.jac).max()), parameters=dim)
    return y, solved.x, stats


def best_challenger(scores, possible):
    index = 1+scores[:, 1:].argmax(axis=1)
    row = np.arange(len(index))
    index[~possible[row, index]] = 0
    return index, scores[row, index] - scores[:, 0]


def validated_threshold(challenger, difference, ids, teacher):
    rows = np.arange(len(ids))
    initial = ids[:, 0] == teacher
    changes = (ids[rows, challenger] == teacher).astype(int) - initial
    relevant = np.flatnonzero(challenger != 0)
    rank = relevant[np.argsort(-difference[relevant], kind="stable")]
    if not len(rank):
        return None
    ordered = difference[rank]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered)-1]
    net = np.cumsum(changes[rank])[ends]
    if net.max() <= 0:
        return None
    end = ends[net.argmax()]
    threshold = float(ordered[end])
    direct = (challenger != 0) & (difference >= threshold)
    if changes[direct].sum() != net.max() or direct.sum() != end+1:
        raise ValueError("Ordered threshold failed independent selection check")
    return threshold


def policy_rows(fields, action, challenger, diff):
    ids, teacher, label = (fields[k] for k in ("ids","teacher","target"))
    row = np.arange(len(ids))
    word = ids[row, action]
    logits_change = np.where(action != 0, AMPLITUDE, 0.)
    z = np.log1p(np.expm1(logits_change)*fields["p"][row, action])
    in_group = np.where(action == ids.shape[1]-1,
                        ~(ids[:, :-1] == label[:, None]).any(axis=1), word == label)
    kl = fields["base_kl"] + z - logits_change*fields["q"][row, action]
    nll = fields["base_nll"] + z - logits_change*in_group
    return dict(action=action.astype(np.int8), best_challenger=challenger.astype(np.int8),
                advantage=diff, top=word, kl=kl, nll=nll)


def evaluate(rows, mask):
    ids, teacher, label = (rows[k][mask] for k in ("ids","teacher","target"))
    base = ids[:, 0] == teacher
    reach = ((ids == teacher[:, None]) & rows["possible"][mask]).any(axis=1)
    stats = {}
    for key in rows:
        if not key.endswith("__action"):
            continue
        name = key.split("__")[0]
        chosen = rows[name+"__top"][mask]
        alternative = rows[name+"__best_challenger"][mask]
        chosen_hit = chosen == teacher
        proposed_hit = ids[np.arange(len(ids)), alternative] == teacher
        stats[name] = dict(matches=int(chosen_hit.sum()), text_matches=int((chosen == label).sum()),
            corrected=int((chosen_hit & ~base).sum()), regressed=int((~chosen_hit & base).sum()),
            changed=int((chosen != ids[:,0]).sum()), oracle_veto_matches=int((base | proposed_hit).sum()),
            kl=float(rows[name+"__kl"][mask].mean()), nll=float(rows[name+"__nll"][mask].mean()))
    return dict(positions=len(ids), base_matches=int(base.sum()), max_matches=int(reach.sum()),
                base_text_matches=int((ids[:,0] == label).sum()), policies=stats)


def price_report(panel, domain, quant, scaling, dense, fits):
    n = panel["positions"]
    base = quant["prices"]["merged_q4_phase"]
    fixed = []
    for name, spec in quant["domains"][domain]["metrics"].items():
        if name in quant["prices"] and "oracle" not in name and not name.startswith("ideal"):
            fixed.append((quant["prices"][name], 1-spec["matches"]/n))
    for arm in ("lens","last","temporal"):
        spec = scaling["domains"][domain]["metrics"][arm+"_global_hidden"]
        fixed.append((dense["active_price"][arm], 1-spec["matches"]/n))
    prices = {a:base+(EXTRA if a in ("quadratic","shuffled") and f["threshold"] is not None else 0)
              for a,f in fits.items()}
    policies = panel["policies"]
    controls = sorted(fixed + [(prices[a], 1-policies[a]["matches"]/n)
                               for a in ("score","linear","shuffled")])
    ordinary = sorted(fixed)
    target = (1-affordable_kl(1.15*(base+EXTRA), controls))*n
    for a, s in policies.items():
        eq = min_cost(1-s["matches"]/n, controls)
        s.update(price=int(prices[a]), actual_ratio=eq/prices[a],
                 veto_ratio_vs_fixed=min_cost(1-s["oracle_veto_matches"]/n, ordinary)/(base+EXTRA))
    best = min_cost(1-panel["max_matches"]/n, controls)
    panel.update(required_integer_matches=int(np.ceil(target-1e-10)), required_fractional_matches=target,
                 paid_reach_ratio=best/(base+EXTRA))


def main(args):
    started = perf_counter()
    torch.set_num_threads(8)
    cap = json.loads(args.capture.read_text())
    quant, dense, scaling = (json.loads(p.read_text()) for p in (args.quant,args.dense,args.scaling))
    if any(cap["hashes"][str(p)] != digest(p) for p in (args.fields,args.protocol)):
        raise ValueError("Candidate features or registered protocol changed")
    if quant["hashes"][str(args.reference)] != digest(args.reference):
        raise ValueError("Changed ordinary comparator")
    with np.load(args.fields, allow_pickle=False) as f:
        fields = dict(f)
    fit, valid = fields["domain"] == "fit", fields["domain"] == "validation"
    test = ~(fit | valid)
    scores, ids = fields["scores"].astype(np.float64), fields["ids"]
    teacher = fields["teacher"]
    allowed = ((scores+AMPLITUDE > scores[:, :1])
               | ((scores+AMPLITUDE == scores[:, :1]) & (ids <= ids[:, :1])))
    hit = (ids == teacher[:, None]) & allowed
    training = torch.from_numpy(fit & hit.any(axis=1))
    label = torch.from_numpy(hit.argmax(axis=1))
    gaps = torch.from_numpy(scores-scores[:, :1])
    base, scale = normalized(base_features(scores), fit)
    blocks, block_scale = normalized(fields["blocks"], fit)
    possible = torch.from_numpy(allowed)
    shuffle = np.random.default_rng(188101).integers(1, ids.shape[1], len(ids))
    perm = (np.arange(ids.shape[1])[None, :] + shuffle[:, None]) % ids.shape[1]
    shuffled = blocks[np.arange(len(ids))[:, None], perm]
    rows = {k:v[test] for k,v in fields.items() if k not in ("blocks","p","q")}
    rows["possible"] = allowed[test]
    fitted = {}
    weights = dict(base_scale=scale, block_scale=block_scale)
    for arm, x in (("score",blocks[:,:,:0]),("linear",blocks),("quadratic",blocks),("shuffled",shuffled)):
        y, theta, record = train_scorer(base,x,gaps,possible,label,training,arm in ("quadratic","shuffled"))
        alt, diff = best_challenger(y, allowed)
        threshold = validated_threshold(alt[valid],diff[valid],ids[valid],teacher[valid])
        action = np.where(diff >= threshold,alt,0) if threshold is not None else np.zeros(len(ids),dtype=int)
        result = policy_rows(fields,action,alt,diff)
        for k,v in result.items():
            rows[arm+"__"+k] = v[test]
        record.update(threshold=threshold,validation_matches=int((result["top"][valid]==teacher[valid]).sum()),
                      fit_matches=int((result["top"][fit]==teacher[fit]).sum()))
        fitted[arm] = record
        weights[arm] = theta
        print("fitted",arm,record["iterations"],round(perf_counter()-started,1),file=sys.stderr,flush=True)
    ref = np.load(args.reference,allow_pickle=False)
    lookup = {(d,int(i),int(t)):j for j,(d,i,t) in
              enumerate(zip(rows["domain"],rows["document"],rows["position"],strict=True))}
    idx = [lookup[d,int(i),int(t)] for d,i,t in zip(ref["domain"],ref["document"],ref["position"],strict=True)]
    matched = {k:v[idx] for k,v in rows.items()}
    if not np.array_equal(matched["teacher"],ref["teacher_top"]):
        raise ValueError("Held eight-loop choices changed")
    domains = {}
    for d in ("wiki_test","pg19"):
        full = evaluate(rows, rows["domain"]==d)
        panel = evaluate(matched, matched["domain"]==d)
        price_report(panel,d,quant,scaling,dense,fitted)
        docs = {int(i):evaluate(rows,(rows["domain"]==d) & (rows["document"]==i))
                for i in np.unique(rows["document"][rows["domain"]==d])}
        domains[d] = dict(all_held=full,matched=panel,documents=docs)
    for file, data in ((args.rows,rows),(args.weights,weights)):
        with file.open("xb") as f:
            np.savez_compressed(f,**data)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if peak>4*2**30 or args.rows.stat().st_size+args.weights.stat().st_size>4*2**20:
        raise MemoryError("Registered fit limits exceeded")
    paths = (args.fields,args.capture,args.reference,args.quant,args.dense,args.scaling,args.protocol,
             args.rows,args.weights,Path(__file__))
    print(json.dumps(dict(revision=cap["revision"],wiki_revision=cap["wiki_revision"],domains=domains,
        trained_on_reachable=int(training.sum()),train_positions=int(fit.sum()),validation_positions=int(valid.sum()),
        validation_base=int((ids[valid,0]==teacher[valid]).sum()),fits=fitted,seconds=perf_counter()-started,
        peak_bytes=peak,hashes={str(p):digest(p) for p in paths}),indent=2,allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture","fields","quant","reference","dense","scaling","protocol","rows","weights"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
