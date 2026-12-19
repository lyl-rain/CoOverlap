#!/usr/bin/env python3
"""Task book §1.1, the two roofs: what this GPU really delivers, and where the fixed workload's matrix products
sit between them.

EagleVLA §4.2 (its Table 2) labels both the VLM and the Action Expert of π0.5 "bandwidth bound" on an Orin
64GB, from the data sheet: 275 TOPS against 204.8 GB/s, so in its model a matrix product with token length M
and width N is compute-bound only beyond M = 2 x 275 / 204.8 x 1000 = 2685 tokens. That compute figure is the
whole module's, not what a BF16 product of the GPU reaches, and the label was not measured. This runner
measures, on the board, with the clocks locked by tools/run_locked.sh:

  peaks     the dense products cuBLAS reaches from torch on large shapes (BF16, FP16, FP32, INT8 where torch
            offers it), and what a streaming kernel moves per second
  products  every projection shape the fixed workload asks for — the K and N of SigLIP's, PaliGemma's and the
            Expert's matrix products, taken from tokens_run.py's census of the model — each over a ladder of
            token lengths M that holds the workload's own: 50 (the Expert's queries), 256 (one view in SigLIP),
            561 (the contract), about 800 (EagleVLA's three cameras) and 968 (the openpi layout)
            -> per call, replayed from a CUDA graph (how the block graphs run their kernels: back to back, no
               host in between) with the weight rotating through enough copies to be cold every call, TFLOP/s,
               GB/s, the share of each measured roof, and EagleVLA's label for the same product; and the time
               per eager call beside it, which is the host's pace and not the GPU's

Usage (tools/pi05_bounds.sh fills in the paths): bounds_run.py --shapes SUMMARY_TOKENS_JSON --out DIR [--iters N]
No model is loaded: only the shapes. What the numbers say about which stage is bound by what is the student's
reading; this gives the two roofs and the products' places between them.
"""
import argparse
import csv
import json
import os
import pathlib
import platform
import socket
import statistics
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent

EAGLEVLA_ORIN64 = {"TOPS": 275e12, "GB/s": 204.8e9, "balanced_M": 2685}  # its Table 2
LADDER = (1, 8, 16, 32, 50, 64, 128, 256, 512, 561, 768, 800, 968, 1024, 1536, 2048, 2685, 4096, 8192)
WORKLOAD_M = {50: "the Expert's queries", 256: "one view in SigLIP", 561: "the contract layout",
              800: "about EagleVLA's three cameras", 968: "the openpi layout"}
COLD_WEIGHTS = 256 << 20  # bytes the weight copies add up to, more than any cache on the board holds


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shapes", required=True, type=pathlib.Path, help="summary_tokens.json of tokens_run.py")
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--iters", type=int, default=20, help="timed rounds per cell")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--smctrl", type=pathlib.Path, help="libsmctrl.so: also time the main products under TPC masks")
    p.add_argument("--witness", type=pathlib.Path, help="libsmid_witness.so, with --smctrl")
    return p.parse_args()


def stats(values):
    v = [float(x) for x in values]
    return {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v)}


def events(fn, iters, warmup):
    """CUDA-event ms of `iters` calls of `fn` after `warmup` -> stats."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return stats(times)


def eager_ms(fn, args):
    return events(fn, 5, args.warmup)["median"]


def graph_ms(body, args, stream=None, witness=None):
    """CUDA-event ms per replay of a CUDA graph that holds `body` once. The graph is captured on `stream` (None: a
    fresh one), so under that stream's SM mask if it has one; with `witness`, its probe is the graph's first node
    and `seen` tells which SMs the replays ran on."""
    stream = torch.cuda.Stream() if stream is None else stream
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            body()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            if witness is not None:
                seen = witness.buffer()
                witness.record(seen)
            body()
    torch.cuda.current_stream().wait_stream(stream)
    median = events(graph.replay, args.iters, args.warmup)["median"]
    if witness is not None:
        return median, witness.seen_sms(seen)
    return median


def peaks(args):
    """The dense products and the streaming bandwidth this GPU reaches."""
    out, per_n = {}, {}
    for dtype, name in ((torch.bfloat16, "bf16"), (torch.float16, "fp16"), (torch.float32, "fp32")):
        per_n[name] = {}
        for n in (2048, 4096, 8192):
            a = torch.randn(n, n, device="cuda").to(dtype)
            b = torch.randn(n, n, device="cuda").to(dtype)
            c = torch.empty(n, n, device="cuda", dtype=dtype)
            ms = events(lambda: torch.mm(a, b, out=c), args.iters, args.warmup)
            per_n[name][str(n)] = round(2.0 * n**3 / (ms["median"] * 1e-3) / 1e12, 3)
            del a, b, c
        best_n = max(per_n[name], key=per_n[name].get)
        out[f"matmul_{name}_dense"] = {"TFLOP_per_s": per_n[name][best_n], "n": int(best_n), "by_n": per_n[name]}
    try:
        n = 4096
        a = torch.randint(-128, 127, (n, n), dtype=torch.int8, device="cuda")
        b = torch.randint(-128, 127, (n, n), dtype=torch.int8, device="cuda")
        ms = events(lambda: torch._int_mm(a, b), args.iters, args.warmup)
        out["int8_mm_int32_out"] = {"TOPS": 2.0 * n**3 / (ms["median"] * 1e-3) / 1e12, "n": n,
                                    "note": "torch._int_mm as this build runs it; not a data-sheet figure"}
        del a, b
    except (RuntimeError, AttributeError) as error:  # not every torch build has it for this architecture
        out["int8_mm_int32_out"] = {"error": str(error).splitlines()[0][:200]}

    size = 1 << 30  # one GiB
    x = torch.empty(size, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    ms = events(lambda: y.copy_(x), args.iters, 1)
    out["stream_copy_read_and_write"] = {"GB_per_s": 2.0 * size / (ms["median"] * 1e-3) / 1e9, "ms": ms,
                                         "bytes_moved_per_call": 2 * size}
    ms = events(lambda: y.fill_(1), args.iters, 1)
    out["stream_fill_write_only"] = {"GB_per_s": size / (ms["median"] * 1e-3) / 1e9, "ms": ms,
                                     "bytes_moved_per_call": size}
    del x, y
    torch.cuda.empty_cache()
    return out


def kernel_floor(args):
    """What one kernel of a chain costs at least: a CUDA graph of back-to-back element-wise kernels on a small
    tensor, which is the launch and completion cost of a kernel inside a graph without work; the same chain
    launched eagerly is the host's pace. Two chains: every kernel writing the same buffer (independent of the
    one before), and every kernel updating one buffer in place (each waits for the one before)."""
    out = {"kernels": 2000, "elements": 1024, "dtype": "float32"}
    x, y = torch.ones(1024, device="cuda"), torch.zeros(1024, device="cuda")
    z = torch.ones(1024, device="cuda")

    def independent():
        for _ in range(out["kernels"]):
            torch.add(x, 1.0, out=y)

    def chained():
        for _ in range(out["kernels"]):
            z.mul_(1.0000001)

    out["independent"] = {"us_per_kernel_in_a_graph": graph_ms(independent, args) / out["kernels"] * 1e3,
                          "kernel": "torch.add(x, 1.0, out=y)"}
    out["chained"] = {"us_per_kernel_in_a_graph": graph_ms(chained, args) / out["kernels"] * 1e3,
                      "kernel": "z.mul_(1.0000001)"}
    eager = torch.ones(200, device="cuda")

    def eager_chain():
        for _ in range(200):
            eager.mul_(1.0000001)

    out["eager"] = {"us_per_kernel": events(eager_chain, 5, args.warmup)["median"] / 200 * 1e3, "kernel": "z.mul_(1.0000001)"}
    out["note"] = "the independent chain's figure is the per-kernel floor; the eager figure is the host's pace"
    out["us_per_kernel"] = out["independent"]["us_per_kernel_in_a_graph"]
    return out


def shapes_from(path):
    """-> {"KxN": {"K", "N", "blocks": [...]}}, the projections with a weight operand in the census of the model."""
    summary = json.loads(path.read_text())
    shapes = {}
    for blocks in summary["blocks"].values():
        for name, census in blocks.items():
            if name.startswith("_"):
                continue
            for product in census["products"]:
                if product.get("weight_bytes", 0) > 0:
                    shapes.setdefault((product["K"], product["N"]), set()).add(name)
    return {f"{k}x{n}": {"K": k, "N": n, "blocks": sorted(names)} for (k, n), names in sorted(shapes.items())}


def weight_copies(n, k):
    """Transposed views of enough [n, k] BF16 weights that cycling through them reads from memory every call."""
    one = n * k * 2
    count = int(max(4, min(256, -(-COLD_WEIGHTS // one))))
    generator = torch.Generator(device="cuda").manual_seed(0)
    return [(torch.randn(n, k, device="cuda", generator=generator) * 0.02).to(torch.bfloat16).t() for _ in range(count)]


def sweep(args, shapes, peak_flops, peak_bytes):
    """Every projection shape over the ladder of token lengths."""
    rows = []
    for key, shape in shapes.items():
        k, n = shape["K"], shape["N"]
        weights = weight_copies(n, k)
        weight_bytes = n * k * 2
        for m in LADDER:
            x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
            outs = [torch.empty(m, n, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
            estimate = eager_ms(lambda: torch.mm(x, weights[0], out=outs[0]), args)

            def call(i):
                torch.mm(x, weights[i % len(weights)], out=outs[i % 2])

            calls = int(min(150, max(1, round(4.0 / max(estimate, 0.02)))))  # a replay of about 4 ms

            def body():
                for i in range(calls):
                    call(i)

            ms = graph_ms(body, args) / calls
            flops, bytes_ = 2.0 * m * k * n, 2.0 * (m * k + k * n + m * n)
            eaglevla_bytes = 2.0 * (m * k + k * n)  # its formula: the activation and the weight, not the output
            rows.append({
                "shape": key, "K": k, "N": n, "M": m, "workload": WORKLOAD_M.get(m, ""),
                "ms": ms, "eager_ms": estimate, "calls_per_graph": calls, "weight_copies": len(weights),
                "weight_MiB": weight_bytes / 2**20,
                "TFLOP_per_s": flops / (ms * 1e-3) / 1e12, "GB_per_s": bytes_ / (ms * 1e-3) / 1e9,
                "weight_GB_per_s": weight_bytes / (ms * 1e-3) / 1e9,
                "compute_roof_ms": flops / peak_flops * 1e3, "memory_roof_ms": bytes_ / peak_bytes * 1e3,
                "of_measured_compute_roof": flops / peak_flops / (ms * 1e-3),
                "of_measured_memory_roof": bytes_ / peak_bytes / (ms * 1e-3),
                "eaglevla_compute_ms": m * k * n / EAGLEVLA_ORIN64["TOPS"] * 1e3,
                "eaglevla_memory_ms": eaglevla_bytes / EAGLEVLA_ORIN64["GB/s"] * 1e3,
                "eaglevla_label": ("compute" if m * k * n / EAGLEVLA_ORIN64["TOPS"] > eaglevla_bytes / EAGLEVLA_ORIN64["GB/s"]
                                   else "bandwidth") + " bound",
            })
            del x, outs
        del weights
        torch.cuda.empty_cache()
    return rows


# The products to time under TPC masks as well: the block graphs' main shapes at the workload's own token lengths.
MASKED_CELLS = (("2048x16384", 561), ("16384x2048", 561), ("2048x2048", 561), ("1152x4304", 256), ("1152x1152", 256),
                ("1024x4096", 50), ("4096x1024", 50), ("1024x2048", 50), ("1024x3072", 1))
MASKED_TPCS = (8, 4, 2, 1)


def masked(args, shapes, peak_flops, peak_bytes):
    """The same product captured under a stream's TPC mask (as the block graphs are) and replayed: its time per
    TPC quota, with the SMs the replays ran on."""
    sys.path.insert(0, str(HERE))
    from partition import SmidWitness, StreamMasks

    masks, witness = StreamMasks(args.smctrl), SmidWitness(args.witness)
    rows = []
    for key, m in MASKED_CELLS:
        if key not in shapes:
            continue
        k, n = shapes[key]["K"], shapes[key]["N"]
        weights = weight_copies(n, k)
        x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
        outs = [torch.empty(m, n, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        calls = 2

        def body():
            for i in range(calls):
                torch.mm(x, weights[i % len(weights)], out=outs[i % 2])

        for tpcs in MASKED_TPCS:
            stream = torch.cuda.Stream() if tpcs == masks.tpcs else masks.masked_stream(masks.lowest(tpcs))
            ms, sms = graph_ms(body, args, stream, witness)
            masks.clear(stream)
            flops, bytes_ = 2.0 * m * k * n, 2.0 * (m * k + k * n + m * n)
            rows.append({"shape": key, "K": k, "N": n, "M": m, "tpcs": tpcs, "ms": ms / calls, "sms": sms,
                         "TFLOP_per_s": flops / (ms / calls * 1e-3) / 1e12,
                         "per_sm_TFLOP_per_s": flops / (ms / calls * 1e-3) / 1e12 / (2 * tpcs),
                         "weight_GB_per_s": n * k * 2 / (ms / calls * 1e-3) / 1e9,
                         "of_measured_compute_roof": flops / peak_flops / (ms / calls * 1e-3),
                         "of_measured_memory_roof": bytes_ / peak_bytes / (ms / calls * 1e-3)})
        del x, outs, weights
    return rows


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.init()
    properties = torch.cuda.get_device_properties(0)
    found = peaks(args)
    found["kernel_floor"] = kernel_floor(args)
    peak_flops = found["matmul_bf16_dense"]["TFLOP_per_s"] * 1e12
    peak_bytes = found["stream_copy_read_and_write"]["GB_per_s"] * 1e9
    shapes = shapes_from(args.shapes)
    rows = sweep(args, shapes, peak_flops, peak_bytes)
    under_masks = masked(args, shapes, peak_flops, peak_bytes) if args.smctrl else []
    with open(args.out / "bounds.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "environment": {"host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
                        "torch_cuda": torch.version.cuda, "device": properties.name, "sms": properties.multi_processor_count,
                        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG")},
        "iters": args.iters, "ladder_M": list(LADDER), "shapes": shapes,
        "peaks": found,
        "measured_balance_M": {
            "eaglevla_counting": 2.0 * peak_flops / peak_bytes,
            "flop_counting": peak_flops / peak_bytes,
            "note": "the token length M at which the two roofs of a K = N product meet, with the measured peaks: "
                    "EagleVLA's formula counts M*K*N products against its 'TOPS' (its 2685 for the Orin 64GB), "
                    "which is twice the FLOP/s count"},
        "eaglevla_orin64": {**EAGLEVLA_ORIN64, "source": "EagleVLA arXiv:2607.12659 Table 2"},
        "rows": rows, "under_tpc_masks": under_masks,
    }
    (args.out / "summary_bounds.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("peaks:", flush=True)
    for name, entry in found.items():
        if name == "kernel_floor":
            continue
        unit = "TFLOP/s" if "TFLOP_per_s" in entry else "TOPS" if "TOPS" in entry else "GB/s"
        value = entry.get("TFLOP_per_s", entry.get("TOPS", entry.get("GB_per_s")))
        print(f"  {name:30s} {value:8.2f} {unit}" + (f"  by n: {entry['by_n']}" if "by_n" in entry else "")
              + (f"  [{entry['error']}]" if "error" in entry else ""), flush=True)
    floor = found["kernel_floor"]
    print(f"  {'one kernel of a chain in a CUDA graph:':30s} {floor['independent']['us_per_kernel_in_a_graph']:8.2f} µs "
          f"(independent), {floor['chained']['us_per_kernel_in_a_graph']:.2f} µs (each waits for the one before); "
          f"eager {floor['eager']['us_per_kernel']:.1f} µs per kernel", flush=True)
    print(f"  measured balance: M = {summary['measured_balance_M']['eaglevla_counting']:.0f} in EagleVLA's counting, "
          f"{summary['measured_balance_M']['flop_counting']:.0f} counting FLOPs   (EagleVLA's for the Orin 64GB: "
          f"{EAGLEVLA_ORIN64['balanced_M']})", flush=True)
    print("products: dense BF16, one call replayed from a CUDA graph — µs | TFLOP/s | GB/s | weight GB/s | the larger "
          "measured roof as a share of the time | µs per eager call (the host's pace)", flush=True)
    for key, shape in shapes.items():
        print(f"  {key} ({', '.join(shape['blocks'])})", flush=True)
        for row in (r for r in rows if r["shape"] == key):
            roof = max(row["of_measured_compute_roof"], row["of_measured_memory_roof"])
            which = "compute" if row["of_measured_compute_roof"] >= row["of_measured_memory_roof"] else "bandwidth"
            print(f"    M {row['M']:5d} {row['workload']:34s} {row['ms'] * 1e3:9.1f} µs {row['TFLOP_per_s']:7.3f} "
                  f"{row['GB_per_s']:8.1f} {row['weight_GB_per_s']:8.1f}   {which} roof {roof:6.1%}   "
                  f"{row['eager_ms'] * 1e3:8.1f} µs eager   EagleVLA: {row['eaglevla_label']}", flush=True)
    if under_masks:
        print("the same products captured under TPC masks: µs per call | TFLOP/s | per SM | the time against 8 TPCs (SM-bound would be 8/n)",
              flush=True)
        full = {}
        for r in under_masks:
            full.setdefault((r["shape"], r["M"]), r["ms"])
            if r["tpcs"] != MASKED_TPCS[0]:
                continue
        for (key, m) in MASKED_CELLS:
            cells = [r for r in under_masks if r["shape"] == key and r["M"] == m]
            if not cells:
                continue
            base = cells[0]["ms"]
            print(f"  {key} at M {m}: " + "   ".join(
                f"{r['tpcs']} TPC {r['ms'] * 1e3:8.1f} µs {r['TFLOP_per_s']:6.2f} {r['per_sm_TFLOP_per_s']:5.3f} x{r['ms'] / base:5.2f}"
                f"{'' if r['sms'] == list(range(2 * r['tpcs'])) else ' SMs ' + str(r['sms'])}" for r in cells), flush=True)
    print(f"wrote {args.out / 'bounds.csv'} and summary_bounds.json", flush=True)


if __name__ == "__main__":
    main()
