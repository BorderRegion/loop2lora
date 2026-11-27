"""Replay trained coarse states, their own causal futures, and matched reference paths."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from antithetic_loop_capture import head_input
from candidate_margins import FourBit
from causal_control import REV
from future_step_fit import INPUTS, applied, token_kl
from future_step_model import CoarseStep, OBJECTIVES, document, features, grouped
from huginn_runtime import load_model, step, sync
from logit_direction import digest, read


def measure(scores, original, target, labels):
    pred = scores.log_softmax(-1)
    nll = -pred.gather(-1, labels[:, None])[:, 0]
    return dict(top=scores.argmax(-1).cpu().numpy().astype(np.int32), nll=nll.cpu().numpy(),
                kl=token_kl(original, pred).cpu().numpy(), future_kl=token_kl(target, pred).cpu().numpy())


@torch.inference_mode()
def main(args):
    start = perf_counter()
    cap, fit = read(args.capture), read(args.fit)
    selected = {r["arm"]: r for r in fit if r["kind"] == "selected"}
    if (cap[0]["revision"] != REV or fit[-1]["kind"] != "complete" or set(selected) != set(OBJECTIVES)
            or fit[0]["hashes"][str(args.capture)] != digest(args.capture)
            or fit[0]["hashes"][str(args.protocol)] != digest(args.protocol)):
        raise ValueError("Incomplete training registration")
    ref = np.load(args.reference, allow_pickle=False)
    model, _ = load_model(args.assets/"huginn", "musa")
    model.requires_grad_(False)
    stock = FourBit(model)
    nets = {}
    for name, sha in [("ridge", fit[0]["ridge_sha"])] + [(k, r["sha"]) for k, r in selected.items()]:
        path = args.weights / (name + ".pt")
        if digest(path) != sha:
            raise ValueError("Selected checkpoint changed")
        net = CoarseStep().to(device="musa", dtype=torch.bfloat16)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[name] = net
    rows = []
    with (args.out/"eval.jsonl").open("x", buffering=1) as log, stock.apply():
        def emit(**r):
            log.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
        emit(kind="setup", revision=REV, wiki_revision=cap[0]["wiki_revision"], cost_bytes=fit[0]["cost_bytes"],
             hashes={str(p): digest(p) for p in (args.capture, args.fit, args.reference, args.protocol, Path(__file__))})
        for rec in cap[1:-1]:
            domain, i = rec["domain"], rec["i"]
            if domain == "fit":
                continue
            d = document(args.scratch, rec, INPUTS+("bf8", "h6", "y6", "y7", "y8", "label"))
            d = {k: v.unsqueeze(0).to("musa") for k, v in d.items()}
            n = rec["positions"]
            freq = model.freqs_cis[:, :n]
            label = d["label"][0]
            original = model.lm_head(d["bf8"][0]).float().log_softmax(-1)
            wanted = [model.lm_head(d[f"y{6+j}"][0]).float().log_softmax(-1) for j in range(3)]
            row = dict(domain=np.full(n, domain), document=np.full(n, i, dtype=np.int16),
                       position=np.arange(n, dtype=np.int16), target=label.cpu().numpy().astype(np.int32),
                       teacher=original.argmax(-1).cpu().numpy().astype(np.int32))
            for j, y in enumerate(wanted):
                row[f"teacher{j}"] = y.argmax(-1).cpu().numpy().astype(np.int32)
            def score(arm, j, logits):
                for key, vals in measure(logits, original, wanted[j], label).items():
                    row[f"{arm}_{j}__{key}"] = vals
            for j, y in enumerate(wanted):
                # Use pre-softmax source logits for the identical reference endpoint.
                score("deep", j, model.lm_head(d[f"y{6+j}"][0]).float())
            states = {"shallow": d["h4"]}
            for arm, net in nets.items():
                source = "past" if arm == "ridge" else arm.split("_")[0]
                states[arm] = applied(net, d, source)
                if arm.startswith("past_"):
                    states[arm+"_shift"] = applied(net, d, "shift")
            base_net = nets["ridge"]
            group_inputs, _ = features(d["e"], d["h3"], d["h4"])
            direct = (grouped(group_inputs, base_net.current) + base_net.bias).flatten(-2)
            direct = (d["h4"].float() + base_net.scale.float()*direct.float()).to(d["h4"].dtype)
            if not torch.equal(direct, states["ridge"]):
                raise ValueError("Removing zero-initialized branches changes the grouped reference")
            audit = None
            if i == 0:
                t = n//2
                short = {k: d[k][:, :t+1] for k in ("e", "h3", "h4")}
                short["prob"] = d["prob"][:, :, :t+1, :t+1].contiguous()
                test = applied(nets["past_future"], short, "past")
                actual = states["past_future"][:, :t+1]
                audit = float((test.float()-actual.float()).norm() / actual.float().norm().clamp_min(1e-9))
                if audit > .002:
                    raise ValueError(f"Truncating future tokens changed the causal prediction by {audit}")
            for name, h in states.items():
                if name not in ("shallow", "ridge") and torch.equal(h, states["ridge"]):
                    for k in [k for k in row if k.startswith("ridge_")]:
                        row[name+k[len("ridge"):]] = row[k]
                    continue
                row[name+"__state_mse"] = (h.float()-d["h6"].float()).square().mean(-1)[0].cpu().numpy()
                for j in range(3):
                    if j:
                        h = step(model, h, d["e"], freq, 6+j)
                    score(name, j, model.lm_head(head_input(model, h, freq)[0]).float())
            ix = (ref["domain"] == domain) & (ref["document"] == i)
            at = ref["position"][ix]
            error = 0.
            for arm, old in (("shallow_0", "M_phase_4"), ("deep_0", "M4U_6")):
                np.testing.assert_array_equal(row[arm+"__top"][at], ref[old+"__top"][ix])
                for met in ("__kl", "__nll"):
                    error = max(error, float(np.abs(row[arm+met][at] - ref[old+met][ix]).max()))
            if error > 2e-5:
                raise ValueError("Held-out anchors changed")
            rows.append(row)
            peak = torch.musa.max_memory_allocated()
            if peak > 24*2**30:
                raise MemoryError("Registered evaluation memory exceeded")
            emit(kind="document", domain=domain, i=i, token_sha=rec["token_sha"], positions=n,
                 prefix_relative=audit, reference_error=error)
        dest = args.out/"positions.npz"
        total = sum(len(r["target"]) for r in rows)
        if total != 4352:
            raise ValueError("Incomplete held and validation coverage")
        with dest.open("xb") as f:
            np.savez_compressed(f, **{key: np.concatenate([r[key] for r in rows]) for key in rows[0]})
        sync("musa")
        emit(kind="complete", positions=total, seconds=perf_counter()-start, peak_bytes=peak, rows_sha=digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("assets", "capture", "fit", "reference", "protocol", "scratch", "weights", "out"):
        p.add_argument(key, type=Path)
    main(p.parse_args())
