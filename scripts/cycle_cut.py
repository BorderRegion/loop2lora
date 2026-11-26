"""Test whether an interior one-cycle cut has smaller paired prefix KV drift."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from prefix_transport import rotate_half, rows


def sample_positions(book):
    generator = torch.Generator().manual_seed(6052 + book)
    early = 128 + torch.randperm(24576 - 128, generator=generator)[:512]
    late = 28608 + torch.randperm(32704 - 28608, generator=generator)[:256]
    return {"early": early.sort().values, "late": late.sort().values}


def rotary_inverse(positions, frequency):
    angle = torch.outer(positions.float(), frequency)
    angle = torch.cat((angle, angle), -1)[:, None, :]
    cosine = angle.cos().bfloat16().float()
    sine = angle.sin().bfloat16().float()
    denominator = cosine.square() + sine.square()
    return cosine / denominator, sine / denominator


def distances(tensor_a, tensor_b, positions, angles):
    pair = []
    for tensor in (tensor_a, tensor_b):
        data = rows(tensor, positions).float()
        if angles is not None:
            c, s = angles
            data = data * c - rotate_half(data) * s
        pair.append(F.normalize(data, dim=-1))
    early, late = pair
    matched = 1 - (early * late).sum(-1)
    shuffled = 1 - (early * late.roll(len(late) // 2, dims=0)).sum(-1)
    return torch.stack((matched, shuffled), dim=-1)


def score(pairs, positions, angles):
    keys_a, values_a = pairs[0]
    keys_b, values_b = pairs[1]
    k = distances(keys_a, keys_b, positions, angles)
    v = distances(values_a, values_b, positions, None)
    data = torch.cat((k, v), dim=-1).double()
    by_group = data.reshape(16, -1, *data.shape[1:]).mean(dim=(1, 2))
    return {"position_groups": by_group.tolist(), "heads": data.mean(0).tolist()}


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(8)
    config = json.loads((args.ouro / "config.json").read_text())
    manifest = json.loads(args.manifest.read_text())
    if manifest["prefix"] != 32704 or len(manifest["books"]) != 2 or config["num_hidden_layers"] != 24:
        raise ValueError("unexpected panel or cycle length")
    width = config["head_dim"]
    frequency = config["rope_theta"] ** (-torch.arange(0, width, 2).float() / width)
    with args.output.open("x", buffering=1) as out:
        def write(**row):
            out.write(json.dumps(row, allow_nan=False) + "\n")
        write(kind="setup", revision=manifest["revision"], torch=str(torch.__version__),
              prefix=manifest["prefix"], seed=6052, layers=24,
              columns=["K matched", "K shuffled", "V matched", "V shuffled"])
        for i, book in enumerate(manifest["books"]):
            key = f"{manifest['revision']}-{book['prefix_sha256']}-{book['capacity']}-4-bf16"
            cache = torch.load(args.snapshots / (key + ".pt"), map_location="cpu", weights_only=True, mmap=True)
            buffers = cache["buffers"]
            if key != cache["key"] or len(buffers) != 96:
                raise ValueError("different prefix or missing loop")
            splits = sample_positions(i)
            write(kind="document", i=i, name=book["name"], key=key,
                  positions={split: pos.tolist() for split, pos in splits.items()})
            angles = {split: rotary_inverse(pos, frequency) for split, pos in splits.items()}
            for p in range(25):
                pair = buffers[24 + p], buffers[48 + p]
                for split, positions in splits.items():
                    measurement = score(pair, positions, angles[split])
                    write(kind="phase", i=i, p=p, split=split, **measurement)
            del pair, buffers, cache
        write(kind="complete", seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ouro", "snapshots", "manifest", "output"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
