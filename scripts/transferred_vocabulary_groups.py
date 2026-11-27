"""Test whether the binary deep-to-shallow likelihood partitions transfer between contexts."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from binary_vocabulary_fold import group_stats, output
from logit_direction import digest, read
from source_additivity import min_cost
from sparse_score_bound import from_bits, largest, logprob


VOCAB = 65536
SHORT = 32


def blocks(capture, scratch, domain=None):
    for rec in capture[1:-1]:
        if domain is not None and rec["corpus"]!=domain:
            continue
        path = scratch/rec["file"]
        if digest(path)!=rec["file_sha256"]:
            raise ValueError("score fingerprint changed")
        with np.load(path,allow_pickle=False) as source:
            bits = source["bits"]
        for start in range(0,len(bits),8):
            keys=[(rec["corpus"],rec["i"],t) for t in rec["positions"][start:start+8]]
            yield keys,bits[start:start+8]


def build_dictionary(capture, scratch, old):
    packed = np.empty((len(old),VOCAB//8),dtype=np.uint8)
    indices = np.empty((len(old),SHORT),dtype=np.int32)
    weights = np.empty((len(old),SHORT))
    row_by_key = {}
    n=0
    for keys,bits in blocks(capture,scratch):
        for key,row in zip(keys,bits,strict=True):
            record=old[n]
            if key!=(record["domain"],record["document"],record["position"]):
                raise ValueError("changed source order")
            r4,r8=from_bits(row[1:])
            ref=record["values"]["likelihood"]
            up=(r8-r4)>ref["cut"]
            lp,lq=logprob(r4),logprob(r8)
            if (int(up.sum())!=VOCAB-ref["count"] or abs(np.exp(lp[~up]).sum()-ref["p_in"])>1e-10
                    or abs(np.exp(lq[~up]).sum()-ref["q_in"])>1e-10):
                raise ValueError("teacher partition differs")
            packed[n]=np.packbits(up)
            shortlist=largest(r4,SHORT)
            indices[n]=shortlist
            weights[n]=np.exp(.5*logprob(r4[shortlist]))
            row_by_key[key]=n
            n+=1
    if n!=len(old):
        raise ValueError("incomplete source dictionary")
    pointers=np.arange(n+1,dtype=np.int32)*SHORT
    hints=csr_matrix((weights.ravel(),indices.ravel(),pointers),shape=(n,VOCAB))
    return packed,hints,row_by_key


def choose_actions(p,q,gain,nearest):
    # The row probabilities are positive. Very small tails are checked for the
    # actual winners by an independent masked summation over vocabulary.
    if min(p.min(),q.min(),1-p.max(),1-q.max())<=0:
        raise ValueError("insufficient floating-point precision for a group")
    delta=np.log(q)-np.log1p(-q)-np.log(p)+np.log1p(-p)
    best_gain=q*np.log(q/p)+(1-q)*(np.log1p(-q)-np.log1p(-p))
    fixed_gain=q*gain-np.log1p(p*np.expm1(gain))
    k=int(best_gain.argmax())
    j=int(fixed_gain.argmax())
    chosen={"best":(k,delta[k],best_gain[k]),
            "best_fixed":(j,gain,fixed_gain[j]) if fixed_gain[j]>0 else (-1,0.,0.)}
    chosen["near"]=(nearest,gain,fixed_gain[nearest]) if nearest>=0 else (-1,0.,0.)
    chosen["near_oracle"]=(nearest,delta[nearest],best_gain[nearest]) if nearest>=0 else (-1,0.,0.)
    return chosen


def score_rows(args,capture,old,packed,hints,lookup,amplitudes):
    domains=np.array([r["domain"] for r in old])
    rows=[]
    worst=0.
    for domain in ("wiki_test","pg19"):
        donors=np.flatnonzero(domains!=domain)
        members=np.unpackbits(packed[donors],axis=1).astype(np.float64)
        donor_hints=hints[donors]
        permutation=np.random.default_rng(182001).permutation(VOCAB)
        inverse=np.argsort(permutation)
        gain=-amplitudes[domain]["common_delta_from_other"]
        for keys,bits in blocks(capture,args.scratch,domain):
            ids=np.array([lookup[k] for k in keys])
            similarities=(hints[ids]@donor_hints.T).toarray()
            logs=[tuple(logprob(z) for z in from_bits(v[1:])) for v in bits]
            p=np.array([np.exp(l4) for l4,_ in logs])
            q=np.array([np.exp(l8) for _,l8 in logs])
            block=np.concatenate((p,q,p[:,inverse],q[:,inverse]),axis=0)
            masses=np.split(block @ members.T,4,axis=0)
            for local,j in enumerate(ids):
                r=old[j]
                nearest=int(similarities[local].argmax()) if similarities[local].max()>0 else -1
                saved={}
                for group,mi in (("real",0),("permuted",2)):
                    actions=choose_actions(masses[mi][local],masses[mi+1][local],gain,nearest)
                    for name,(idx,delta,gain_pred) in actions.items():
                        actual=r["base"].copy()
                        if idx>=0:
                            mask=members[idx].astype(bool)
                            if group=="permuted":
                                mask=mask[permutation]
                            stats=group_stats(mask,logs[local][0],p[local],q[local],r["target"])
                            actual=output(r["base"],stats,float(delta))
                        err=abs(r["base"]["kl"]-actual["kl"]-gain_pred)
                        worst=max(worst,err)
                        saved[f"{group}_{name}"]=dict(**actual,donor=int(donors[idx]) if idx>=0 else -1,
                                                      delta=float(delta))
                rows.append(dict(domain=domain,document=r["document"],position=r["position"],
                                 source_row=int(j),nearest_similarity=float(similarities[local].max()),values=saved))
        del members
    if worst>1e-8:
        raise ValueError("dictionary mass prediction differs from exact masked sums")
    return rows,worst


def main(args):
    start=perf_counter()
    capture,old=read(args.capture),read(args.source_rows)
    source=json.loads(args.source_summary.read_text())
    amplitude=json.loads(args.amplitudes.read_text())
    costs=json.loads(args.prices.read_text())["prices"]
    if (len(old)!=896 or source["hashes"].get(str(args.source_rows))!=digest(args.source_rows)
            or source["hashes"].get(str(args.capture))!=digest(args.capture)
            or source["hashes"].get(str(args.prices))!=digest(args.prices)
            or amplitude["hashes"].get(str(args.source_summary))!=digest(args.source_summary)):
        raise ValueError("registered sources differ")
    packed,hints,lookup=build_dictionary(capture,args.scratch,old)
    rows,worst=score_rows(args,capture,old,packed,hints,lookup,amplitude["domains"])
    controls=np.load(args.controls,allow_pickle=False)
    if source["hashes"].get(str(args.controls))!=digest(args.controls):
        raise ValueError("control matrix changed")
    result={}
    for domain in ("wiki_test","pg19"):
        local=[r for r in rows if r["domain"]==domain]
        indices=np.array([old[r["source_row"]]["control_row"] for r in local])
        donor_count=len(rows)-len(local)
        cost4=costs["native4"]
        access=donor_count*SHORT*8+VOCAB//8+VOCAB*4*2
        fixed=sorted((costs[a],v) for a,v in source["domains"][domain]["controls"].items())
        target=controls["native8__top"][indices]
        scores={}
        for arm in local[0]["values"]:
            vals=[r["values"][arm] for r in local]
            kl=float(np.mean([v["kl"] for v in vals]))
            price=cost4+access if arm.endswith("_near") else cost4
            scores[arm]=dict(kl=kl,nll=float(np.mean([v["nll"] for v in vals])),
                             matches=int((np.array([v["top"] for v in vals])==target).sum()),
                             same_kl_ratio=min_cost(kl,fixed)/price,
                             extra_bytes_at_1_15=min_cost(kl,fixed)/1.15-cost4)
        fair=sorted(fixed+[(cost4,scores["permuted_best"]["kl"])])
        result[domain]=dict(rows=len(local),donors=donor_count,dictionary_bytes=donor_count*VOCAB//8,
                            paid_reader_bytes=access,scores=scores,
                            real_vs_permuted_oracle_ratio=min_cost(scores["real_best"]["kl"],fair)/cost4,
                            zero_overlap=sum(r["nearest_similarity"]==0 for r in local))
    with args.rows.open("x") as f:
        for r in rows:
            f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if len(rows)!=896 or peak>1.25*2**30 or args.rows.stat().st_size>3*2**20:
        raise ValueError("registered cap exceeded")
    print(json.dumps(dict(revision=capture[0]["revision"],domains=result,seconds=perf_counter()-start,
                          peak_bytes=peak,max_independent_gain_error=worst,
                          hashes={str(p):digest(p) for p in (args.capture,args.source_rows,args.source_summary,
                              args.amplitudes,args.prices,args.controls,args.protocol,Path(__file__),args.rows)}),
                     allow_nan=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("capture","scratch","source_rows","source_summary","amplitudes","prices","controls","protocol","rows"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
