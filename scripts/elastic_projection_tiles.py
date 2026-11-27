"""Check whether output-axis tiles of the native singleton GEMV can share L2."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter

import torch

from elastic_native_probe import attention_probe, huginn_rows, ouro_rows, timed


class Dim3(ct.Structure):
    _fields_ = [(key, ct.c_uint) for key in ("x", "y", "z")]

    def sizes(self):
        return [self.x, self.y, self.z]


class NodeParams(ct.Structure):
    _fields_ = [("func", ct.c_void_p), ("grid", Dim3), ("block", Dim3),
                ("shared", ct.c_uint), ("params", ct.c_void_p), ("extra", ct.c_void_p)]


class GraphKernels:
    def __init__(self):
        lib = ct.CDLL("libmusart.so")
        signatures = {
            "musaDeviceGetAttribute": [ct.POINTER(ct.c_int), ct.c_int, ct.c_int],
            "musaGraphGetNodes": [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t)],
            "musaGraphNodeGetType": [ct.c_void_p, ct.POINTER(ct.c_int)],
            "musaGraphKernelNodeGetParams": [ct.c_void_p, ct.POINTER(NodeParams)],
            "musaFuncGetName": [ct.POINTER(ct.c_char_p), ct.c_void_p],
        }
        for name, types in signatures.items():
            getattr(lib, name).argtypes = types
        self.lib = lib
        self.labels = {}
        l2 = ct.c_int()
        self.check(lib.musaDeviceGetAttribute(ct.byref(l2), 38, 0))
        self.l2 = l2.value
        if self.l2 <= 0:
            raise ValueError("device did not report its L2 capacity")

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"MUSA runtime status {code}")

    def inspect(self, operation):
        operation()
        graph = torch.musa.MUSAGraph(keep_graph=True)
        with torch.musa.graph(graph):
            output = operation()
        raw = graph.raw_musa_graph()
        count = ct.c_size_t()
        self.check(self.lib.musaGraphGetNodes(raw, None, ct.byref(count)))
        nodes = (ct.c_void_p * count.value)()
        self.check(self.lib.musaGraphGetNodes(raw, nodes, ct.byref(count)))
        result = []
        for node in nodes:
            kind = ct.c_int()
            self.check(self.lib.musaGraphNodeGetType(node, ct.byref(kind)))
            if kind.value != 0:
                result.append(dict(node_type=kind.value))
                continue
            params = NodeParams()
            self.check(self.lib.musaGraphKernelNodeGetParams(node, ct.byref(params)))
            label = self.labels.setdefault(params.func, len(self.labels))
            name = ct.c_char_p()
            status = self.lib.musaFuncGetName(ct.byref(name), params.func)
            result.append(dict(function_id=label, name=name.value.decode(errors="replace") if
                               status == 0 and name.value else None,
                               grid=params.grid.sizes(), block=params.block.sizes(), shared=params.shared))
        del output
        return result


def measure(cap, kernels, emit):
    for name, mod in cap.modules.items():
        if mod.bias is not None:
            raise ValueError("probe assumes bias-free native projections")
        pairs = cap.projections[name]
        inputs = [x.reshape(1, -1) for x, _ in pairs]
        expected = [y for _, y in pairs]
        batch = torch.cat(inputs, dim=0)
        width = batch.size(0)
        n, k = mod.weight.shape
        per_row = k * mod.weight.element_size()
        tile = min(n, max(256, kernels.l2 // (2 * per_row * 256) * 256))
        dest = [batch.new_empty((1, n)) for _ in inputs]
        slices = [(j, min(tile, n-j)) for j in range(0, n, tile)]
        columns = [mod.weight.narrow(0, j, size).T for j, size in slices]
        parts = [[out.narrow(1, j, size) for j,size in slices] for out in dest]
        outputs = [out.unsqueeze(0) for out in dest]

        def full():
            for x, out in zip(inputs, dest):
                torch.mm(x, mod.weight.T, out=out)
            return outputs

        def wide():
            return mod(batch[:, None]).split(1)

        def row_first():
            for i, x in enumerate(inputs):
                for j, weight in enumerate(columns):
                    torch.mm(x, weight, out=parts[i][j])
            return outputs

        def tile_first():
            for j, weight in enumerate(columns):
                for i, x in enumerate(inputs):
                    torch.mm(x, weight, out=parts[i][j])
            return outputs

        signatures = {}
        for key, op in (
            ("native", lambda: mod(pairs[0][0])),
            ("out_single", lambda: torch.mm(inputs[0], mod.weight.T, out=dest[0])),
            ("tile", lambda: torch.mm(inputs[0], columns[0], out=parts[0][0])),
            ("tail", lambda: torch.mm(inputs[0], columns[-1], out=parts[0][-1])),
            ("wide", wide),
        ):
            try:
                signatures[key] = kernels.inspect(op)
            except (RuntimeError, AttributeError) as error:
                signatures[key] = dict(error=str(error)[:400])
        def clear():
            for out in dest:
                out.fill_(float("nan"))
        result = timed(dict(full=full, wide=wide, row_first=row_first, tile_first=tile_first), expected, 7, clear)
        emit(kind="tile", name=name, width=width, output_rows=n, input_cols=k, tile=tile,
             tail=slices[-1][1], tile_bytes=tile*per_row, signatures=signatures,
             elements_per_row=expected[0].numel(), **result)


@torch.inference_mode()
def main(args):
    import torch_musa
    with args.output.open("x", buffering=1) as out:
        def emit(**row):
            out.write(json.dumps(row, allow_nan=False)+"\n")
        start = perf_counter()
        kernels = GraphKernels()
        emit(kind="setup", model=args.model, l2_bytes=kernels.l2, torch=str(torch.__version__),
             torch_musa=str(torch_musa.__version__), device=torch.musa.get_device_name(0),
             tile_rule="half device L2, full reduction dimension, 256-output alignment")
        model, cap, ouro = huginn_rows(args,emit) if args.model == "huginn" else ouro_rows(args,emit)
        if ouro:
            assert len({k.size(2) for _, k, _, _ in cap.attentions}) == 2
            attention_probe(cap, ouro, emit)
        measure(cap, kernels, emit)
        emit(kind="complete", elapsed_s=perf_counter()-start, peak_reserved_bytes=torch.musa.max_memory_reserved())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("huginn", "ouro"))
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel", type=Path, default=Path("evidence/146/panel.jsonl"))
    parser.add_argument("--witnesses", type=Path, default=Path("evidence/147/witnesses.jsonl"))
    parser.set_defaults(extend_ouro_prompt=True)
    main(parser.parse_args())
