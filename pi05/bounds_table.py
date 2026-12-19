#!/usr/bin/env python3
"""Task book §1.1: the two roofs and the places of the fixed workload between them, as tables (plain python3, no
third-party module).

    bounds_table.py --tokens DIR/summary_tokens.json --bounds DIR/summary_bounds.json \
                     --quota openpi=DIR/summary_quota.json [--quota contract=DIR/summary_quota.json] [--out FILE]

  1  the two roofs as measured on the board (bounds_run.py), beside the data-sheet figures EagleVLA's Table 2
     takes for an Orin 64GB, and the token length at which a product's two roofs meet
  2  every block alone on the full GPU (the quota runs) against both roofs: what it achieves over all its
     operators, and which roof's time is the larger share of its measured time
  3  where a block's time goes: the matrix products of its census, each timed at the block's own token length
     (bounds_run.py, replayed from a CUDA graph), split by the roof that is the larger one at that length;
     what is left is everything else the block runs
  4  every block's time under TPC masks against the two references: a block that is bound by the SMs takes
     8/n times as long on n of 8 TPCs, one that is not takes the same time
  5  the workload's projection shapes at the workload's own token lengths: in a CUDA graph and per eager call

The tables are the tools' numbers. What they say about which stage is bound by what is left to the reader.
"""
import argparse
import json
import pathlib

WORKLOAD_M = (50, 256, 561, 800, 968)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", required=True, type=pathlib.Path)
    p.add_argument("--bounds", required=True, type=pathlib.Path)
    p.add_argument("--quota", action="append", default=[], help="LABEL=summary_quota.json of one token layout")
    p.add_argument("--out", type=pathlib.Path)
    return p.parse_args()


def load(path):
    return json.loads(pathlib.Path(path).read_text())


def table(lines, header, rows):
    """A left-aligned first column, right-aligned figures; `header` and every row are lists of cells."""
    cells = [header, *rows]
    widths = [max(len(str(r[i])) for r in cells) if i else max(len(str(r[i])) for r in cells) for i in range(len(header))]
    lines.append("  ".join(str(c)[:w].rjust(w) if i else str(c)[:w].ljust(w) for i, (c, w) in enumerate(zip(header, widths))))
    for r in rows:
        lines.append("  ".join(str(c)[:w].rjust(w) if i else str(c)[:w].ljust(w) for i, (c, w) in enumerate(zip(r, widths))))


def roofs(bounds):
    peaks, eagle = bounds["peaks"], bounds["eaglevla_orin64"]
    compute = peaks["matmul_bf16_dense"]
    bandwidth = peaks["stream_copy_read_and_write"]["GB_per_s"]
    lines = ["1  the two roofs on this board, clocks locked (bounds_run.py) — and the figures EagleVLA's Table 2 takes for an Orin 64GB", ""]
    table(lines, ["", "measured", "EagleVLA's data sheet"], [
        ["dense BF16 product (cuBLAS from torch)", f"{compute['TFLOP_per_s']:.2f} TFLOP/s  (n = {compute['n']}; "
         + ", ".join(f"n {k}: {v:.1f}" for k, v in compute["by_n"].items()) + ")", f"{eagle['TOPS'] / 1e12:.0f} TOPS"],
        ["streaming copy (read + write)", f"{bandwidth:.1f} GB/s", f"{eagle['GB/s'] / 1e9:.1f} GB/s"],
        ["balance of the two, in M", f"{bounds['measured_balance_M']['eaglevla_counting']:.0f} with EagleVLA's counting, "
         f"{bounds['measured_balance_M']['flop_counting']:.0f} counting FLOPs", f"{eagle['balanced_M']}"],
    ])
    for name, label in (("matmul_fp16_dense", "dense FP16 product"), ("matmul_fp32_dense", "dense FP32 product"),
                        ("stream_fill_write_only", "streaming fill (write only)"), ("int8_mm_int32_out", "torch._int_mm (INT8 in, INT32 out)")):
        if name in peaks:
            unit, key = (("TFLOP/s", "TFLOP_per_s") if "TFLOP_per_s" in peaks[name]
                         else ("TOPS", "TOPS") if "TOPS" in peaks[name] else ("GB/s", "GB_per_s"))
            lines.append(f"  {label + ':':34s} {peaks[name][key]:.2f} {unit}")
    if "kernel_floor" in peaks:
        k = peaks["kernel_floor"]
        lines.append(f"  {'one kernel of a chain in a CUDA graph:':34s} {k['us_per_kernel']:.2f} µs per kernel "
                     f"({k['independent']['kernel']} on {k['elements']} {k['dtype']} elements; each waiting for the one "
                     f"before: {k['chained']['us_per_kernel_in_a_graph']:.2f} µs; launched eagerly: "
                     f"{k['eager']['us_per_kernel']:.1f} µs)")
    lines.append("")
    return lines, compute["TFLOP_per_s"] * 1e12, bandwidth * 1e9


def blocks(tokens, quotas, peak_flops, peak_bytes):
    lines = ["2  every block alone on the full GPU (median of the quota run), over all its operators: FLOPs and bytes from the",
             "   census of the operators that ran (tokens_run.py), each roof's time against the measured time", ""]
    rows = []
    for label, quota in quotas.items():
        layout = quota.get("environment", {}).get("token_layout", "openpi")
        for block, times in quota["quota_median_ms"].items():
            census = tokens["blocks"].get(layout, {}).get(block)
            full = times.get("8", times.get(8))
            if census is None or full is None:
                continue
            compute, memory = census["flops"] / peak_flops * 1e3, census["tensor_bytes"] / peak_bytes * 1e3
            rows.append([f"{label} {block}", f"{full:.2f}", f"{census['GFLOP']:.1f}", f"{census['weight_MiB']:.0f}",
                         f"{census['tensor_MiB']:.0f}", f"{census['GFLOP'] / full:.2f}",
                         f"{census['tensor_MiB'] * 2**20 / (full * 1e-3) / 1e9:.1f}",
                         f"{compute:.2f} ({compute / full:.0%})", f"{memory:.2f} ({memory / full:.0%})",
                         "compute" if compute >= memory else "memory"])
    table(lines, ["layout block", "ms", "GFLOP", "weights MiB", "tensors MiB", "TFLOP/s", "GB/s",
                  "compute roof ms (of the time)", "memory roof ms (of the time)", "the larger"], rows)
    lines.append("")
    return lines


def product_cells(bounds):
    """-> {"KxN": {M: row}} of the sweep."""
    cells = {}
    for r in bounds["rows"]:
        cells.setdefault(r["shape"], {})[r["M"]] = r
    return cells


def where(tokens, quotas, bounds):
    cells = product_cells(bounds)
    lines = ["3  where a block's time goes: its matrix products (weight operand, census) each at the block's token length,",
             "   replayed from a CUDA graph (bounds_run.py); the larger of the two roofs names the side; the rest is every other",
             "   operator the block runs (attention's two products, norms, softmax, element-wise work, and each kernel's own cost)", ""]
    rows, detail = [], []
    for label, quota in quotas.items():
        layout = quota.get("environment", {}).get("token_layout", "openpi")
        for block, times in quota["quota_median_ms"].items():
            census = tokens["blocks"].get(layout, {}).get(block)
            full = times.get("8", times.get(8))
            if census is None or full is None:
                continue
            total = {"compute": 0.0, "bandwidth": 0.0, "neither": 0.0}
            missing = []
            for product in census["products"]:
                if not product.get("weight_bytes", 0) > 0:
                    continue
                row = cells.get(f"{product['K']}x{product['N']}", {}).get(product["M"])
                if row is None:
                    missing.append(f"{product['M']}x{product['K']}x{product['N']}")
                    continue
                ms = row["ms"] * product["calls"]
                share = max(row["of_measured_compute_roof"], row["of_measured_memory_roof"])
                side = ("compute" if row["of_measured_compute_roof"] >= row["of_measured_memory_roof"] else "bandwidth") if share >= 0.5 else "neither"
                total[side] += ms
                detail.append([f"{label} {block}", f"{product['M']}x{product['K']}x{product['N']} x{product['calls']}",
                               f"{row['ms'] * 1e3:.1f}", f"{ms:.2f}", f"{row['TFLOP_per_s']:.2f}", f"{row['weight_GB_per_s']:.0f}",
                               f"{row['of_measured_compute_roof']:.0%}", f"{row['of_measured_memory_roof']:.0%}", side])
            products = sum(total.values())
            rows.append([f"{label} {block}", f"{full:.2f}", f"{products:.2f} ({products / full:.0%})",
                         f"{total['compute']:.2f}", f"{total['bandwidth']:.2f}", f"{total['neither']:.2f}",
                         f"{full - products:.2f} ({(full - products) / full:.0%})"] + (["not in the sweep: " + " ".join(missing)] if missing else []))
    table(lines, ["layout block", "measured ms", "matrix products", "compute side", "bandwidth side", "neither roof ≥ 50%",
                  "everything else"], rows)
    lines.append("")
    lines.append("   the products behind table 3 — one call: µs in a CUDA graph | ms in the block | TFLOP/s | weight GB/s | compute roof | memory roof | side")
    table(lines, ["layout block", "MxKxN, calls in the block", "µs", "ms", "TFLOP/s", "w GB/s", "compute", "memory", "side"], detail)
    lines.append("")
    return lines


def scaling(quotas):
    lines = ["4  under TPC masks: a block's time on n of the 8 TPCs ÷ its time on all eight (medians of the quota run)", "",
             "   the reference of a block bound by the SMs is 8 ÷ n:  8.00  4.00  2.67  2.00  1.60  1.33  1.14;  of one not bound by them: 1.00", ""]
    rows = []
    for label, quota in quotas.items():
        for block, times in quota["quota_median_ms"].items():
            full = times.get("8", times.get(8))
            if full is None:
                continue
            rows.append([f"{label} {block}", f"{full:.2f}"] + [
                f"{times[str(n)] / full:.2f}" if times.get(str(n)) is not None else "-" for n in range(1, 8)])
    table(lines, ["layout block", "ms at 8 TPCs", "1 TPC", "2", "3", "4", "5", "6", "7"], rows)
    lines.append("")
    return lines


def products(bounds):
    cells = product_cells(bounds)
    lines = ["5  the workload's projection shapes at the workload's own token lengths M (bounds_run.py): one call in a CUDA graph,",
             "   and per eager call — the host's pace, which is what the model pays without a graph", "",
             "   M = 50 the Expert's queries | 256 one view in SigLIP | 561 the contract layout | about 800 EagleVLA's three cameras | 968 the openpi layout", ""]
    rows = []
    for shape in cells:
        for m in WORKLOAD_M:
            r = cells[shape].get(m)
            if r is None:
                continue
            share = max(r["of_measured_compute_roof"], r["of_measured_memory_roof"])
            side = ("compute" if r["of_measured_compute_roof"] >= r["of_measured_memory_roof"] else "bandwidth") if share >= 0.5 else "neither"
            rows.append([shape, m, f"{r['ms'] * 1e3:.1f}", f"{r['eager_ms'] * 1e3:.0f}", f"{r['TFLOP_per_s']:.2f}",
                         f"{r['weight_GB_per_s']:.0f}", f"{share:.0%} {side}", r["eaglevla_label"]])
    table(lines, ["shape KxN", "M", "µs in a graph", "µs eager", "TFLOP/s", "weight GB/s", "larger roof (of the time)",
                  "EagleVLA's label"], rows)
    lines.append("")
    return lines


def masks(bounds):
    rows = bounds.get("under_tpc_masks") or []
    if not rows:
        return []
    lines = ["6  the main products captured under a stream's TPC mask, as the block graphs are (bounds_run.py; every replay",
             "   on exactly the SMs of its quota): the time against 8 TPCs — a product bound by the SMs takes 8 ÷ n — and what",
             "   one SM delivers", ""]
    out = []
    for shape, m in dict.fromkeys((r["shape"], r["M"]) for r in rows):
        cells = [r for r in rows if r["shape"] == shape and r["M"] == m]
        base = cells[0]["ms"]
        out.append([f"{shape} at M {m}"] + [f"{r['ms'] * 1e3:.0f} µs, x{r['ms'] / base:.2f}, {r['per_sm_TFLOP_per_s']:.2f} per SM"
                                           for r in cells])
    table(lines, ["product", "8 TPCs (16 SMs)", "4 TPCs", "2 TPCs", "1 TPC (2 SMs)"], out)
    lines.append("")
    lines.append("   the reference 8 ÷ n:  x1.00   x2.00   x4.00   x8.00;  a product not bound by the SMs: x1.00 at every quota")
    lines.append("")
    return lines


def main():
    args = parse_args()
    tokens, bounds = load(args.tokens), load(args.bounds)
    quotas = {}
    for item in args.quota:
        label, path = item.split("=", 1)
        quotas[label] = load(path)
    lines, peak_flops, peak_bytes = roofs(bounds)
    if quotas:
        lines += blocks(tokens, quotas, peak_flops, peak_bytes)
        lines += where(tokens, quotas, bounds)
        lines += scaling(quotas)
    lines += products(bounds)
    lines += masks(bounds)
    text = "\n".join(line if line.strip() else "" for line in lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
