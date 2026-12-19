#!/usr/bin/env python3
"""The tables of the §5.3 batch (results/20261211-s53-compat), from what its windows wrote, beside the TPC-mask
batches the green-context windows are to be compared with. Numbers only; what they mean is the experiment's to say.
Plain python3, no torch.

Usage: python3 tables.py [<batch folder>]      (default: this folder)      -> prints, and writes tables.txt
  1  the witness node's cost: every block and quota, the whole inference — single replays pair by pair, and trains
  2  the real sub-block graphs under CUDA Green Contexts: what the acceptance check read (SMs, bitwise)
  3  the quota response of every block alone, green contexts beside the TPC-mask run of the same split
     (results/20261210-pair-k8-locked/a-quota-blocks)
  4  task book §1.2's executions with the partition made by green contexts, beside the TPC-mask batches
     (results/20261210-pair-k8-contract and -35): makespan, Expert done, VLM done, per quota
  5  the same graphs outside and inside torch.profiler; the witness kernel's own GPU time; the kernels of one inference
  6  Nsight Compute's counters: the tables of ncu-gemm-mask.txt and ncu-gemm-green.txt
A window that is missing leaves its table out with a line saying so.
"""
import contextlib
import csv
import io
import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "pi05" / "pi05_ref.py").exists())
MASK_QUOTA = ROOT / "results/20261210-pair-k8-locked/a-quota-blocks"
MASK_PAIRS = [ROOT / "results/20261210-pair-k8-contract/a-quota-2-4-6", ROOT / "results/20261210-pair-k8-contract/b-quota-1-7",
              ROOT / "results/20261210-pair-k8-contract-35/a-quota-3-5"]
BLOCKS = ("siglip", "pg0", "pg1", "pg2", "pg3", "pg4", "pg5", "pg6", "expert")
GREEN_PAIRS = ("w-green-pair-1-4", "w-green-pair-5-7")


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def section(title):
    print("\n" + title + "\n" + "=" * max(4, len(title)))


def table_witness(batch):
    summary = load_json(batch / "w-witness/summary_witness.json")
    if not summary:
        raise FileNotFoundError("w-witness")
    section("1  The SM witness node inside a timed graph — with minus without, µs (CUDA events, no profiler)")
    rows = summary["blocks"]
    quotas = sorted({int(label.rsplit("@ ", 1)[1].split()[0]) for label in rows}, reverse=True)
    print("  single replays, pair by pair: median (standard error) µs, n pairs; in brackets the share of the block's time")
    print(f"  {'block':8s}" + "".join(f"| {('@' + str(q) + ' TPC' + (' (no mask)' if q == 8 else 's')):>30s}" for q in quotas))
    for name in BLOCKS:
        cells = []
        for q in quotas:
            r = rows.get(f"{name} @ {q} TPC")
            cells.append(f"| {r['median_us']:+8.1f} (se {r['se_us']:5.1f}, n {r['n']:2d}) {r['percent_of_block']:+6.3f} %" if r
                         else f"| {'—':>30s}")
        print(f"  {name:8s}" + "".join(cells))
    print("  trains (N back-to-back replays between two events; the two trains' difference per replay), µs a replay")
    for name in BLOCKS:
        print(f"  {name:8s}" + "".join(
            f"| {rows[f'{name} @ {q} TPC']['train_us']['median']:+8.1f} [{rows[f'{name} @ {q} TPC']['train_us']['min']:+7.1f}, "
            f"{rows[f'{name} @ {q} TPC']['train_us']['max']:+7.1f}] ({rows[f'{name} @ {q} TPC']['train_us']['n']})"
            if rows.get(f"{name} @ {q} TPC", {}).get("train_us") else f"| {'—':>30s}" for q in quotas))
    whole = summary["whole_inference"]
    label, r = next(iter(whole.items()))
    print(f"  {label}: single {r['median_us']:+.1f} µs (se {r['se_us']:.1f}, n {r['n']}), {r['percent_of_block']:+.4f} % of "
          f"{r['without_median_ms']:.2f} ms without the node" + (f"; trains {r['train_us']['median']:+.1f} µs a replay "
          f"[{r['train_us']['min']:+.1f}, {r['train_us']['max']:+.1f}] ({r['train_us']['n']})" if r["train_us"] else ""))
    print(f"  without the node, median ms: " + "; ".join(f"{name} {rows[f'{name} @ 8 TPC']['without_median_ms']:.3f}" for name in BLOCKS))
    print(f"  method: {summary['method']['single']}; {summary['method']['train']}. Quotas {summary['method']['quotas']}, "
          f"pairs {summary['method']['pairs']}, train replays {summary['method']['train_reps']}, {summary['method']['trains']} trains")


def sms_text(sms):
    return f"{sms[0]}..{sms[-1]} ({len(sms)})" if sms else "none"


def table_check(batch):
    summary = load_json(batch / "w-green-check/summary_check.json")
    if not summary:
        raise FileNotFoundError("w-green-check")
    section("2  The real sub-block graphs under CUDA Green Contexts — the acceptance check (nothing in it is a time)")
    repeat = summary["graph_repeat"]
    print(f"  the graph set against the eager-free replay: bitwise {repeat['bitwise_equal']}, max |diff| {repeat['max_abs_diff']:.3g}")
    plain = summary["primary_graphs_sms"]
    print("  graphs of the primary context, launched on an ordinary stream: " + "; ".join(f"{n} {len(s)} SMs" for n, s in plain.items()))
    records = summary["green_blocks"]
    print(f"  {'TPCs':>4s} {'contexts (SMs granted)':>26s} {'low: on SMs':>14s} {'on its stream':>14s} {'bitwise':>8s} "
          f"{'high: on SMs':>15s} {'on its stream':>14s} {'bitwise':>8s}  primary graph on a green stream")
    for tpcs, share in sorted(summary["shares"].items(), key=lambda kv: int(kv[0])):
        cells = []
        for tag in ("low", "high"):
            group = [r for r in records if r["tpcs"] == int(tpcs) and r["share"] == tag]
            expected = [share[f"{tag}_sms"]] * len(group)
            ok_sms = sum(r["seen_sms"] == e for r, e in zip(group, expected))
            ok_stream = sum(r["seen_sms_on_its_stream"] == e for r, e in zip(group, expected))
            ok_bit = sum(bool(r["bitwise_equal"]) for r in group)
            cells.append(f"{ok_sms}/{len(group)}{'':>5s} {ok_stream}/{len(group)}{'':>5s} {ok_bit}/{len(group)}")
        primary = [r for r in summary["primary_graph_on_green_stream"] if r["tpcs"] == int(tpcs)]
        ok_primary = sum(len(r["seen_sms"]) == len(expected) and r["seen_sms"] == r["expected_sms"] for r in primary)
        print(f"  {tpcs:>4s} {share['granted']['low']:>12d} + {share['granted']['high']:<13d} {cells[0]:>14s} {cells[1]}   "
              f"{ok_primary}/{len(primary)} on all {len(primary[0]['expected_sms']) if primary else 0} SMs")
    for chain in summary["chains"]:
        print(f"  {chain['tpcs']} TPC(s), {chain['chain']}: bitwise {chain['bitwise_equal']}, max |diff| {chain['max_abs_diff']:.3g}")
    bad = [r for r in records if not r["bitwise_equal"]]
    print(f"  every record: " + (f"{len(records)} of {len(records)} bitwise equal" if not bad else
          f"{len(records) - len(bad)} of {len(records)} bitwise equal; differing: " +
          "; ".join(f"{r['block']} @ {r['tpcs']} {r['share']}" for r in bad)))
    print(f"  path: {summary['environment']['path']}; blocks {summary['blocks']['names']}, layers {summary['blocks']['layer_blocks']}")


def table_quota(batch):
    summary = load_json(batch / "w-green-quota/summary_quota.json")
    if not summary:
        raise FileNotFoundError("w-green-quota")
    reference = MASK_QUOTA / "quota.csv"
    masks = {}
    for r in csv.DictReader(open(reference)):
        masks.setdefault(r["block"], {})[int(r["tpcs"])] = float(r["median"])
    green = summary["quota_median_ms"]
    section("3  Quota response of every block alone — green contexts beside TPC masks, median ms (green / mask = ratio)")
    quotas = sorted({int(q) for values in green.values() for q in values})
    print("  the VLM's quota in TPCs (8 = no partition); each graph holds the witness node")
    print(f"  {'block':7s}" + "".join(f"| {q} TPC{'':>17s}" if q != 8 else "| no partition{'':>11s}" for q in quotas))
    for name in BLOCKS:
        cells = []
        for q in quotas:
            g, m = green[name].get(str(q)), masks.get(name, {}).get(q)
            cells.append(f"| {g:8.2f} / {m:8.2f} = {g / m:5.3f}" if g is not None and m is not None else f"| {'—':>27s}")
        print(f"  {name:7s}" + "".join(cells))
    rows = summary["quota"]
    wrong = [r for r in rows if r["seen_sms"] != list(range(r["sms"]))]
    print(f"  green: {len(rows)} cells, {summary['environment']['iters'] if 'iters' in summary['environment'] else ''}replays a cell, "
          f"the witness on the quota's SMs in {len(rows) - len(wrong)} of them; "
          f"{summary['environment']['path']}.")
    print(f"  mask:  {MASK_QUOTA.relative_to(ROOT).as_posix()}, the same split and token layout, 20 replays a cell.")


def executions(summary):
    """{(mode, quota): entry} of the executions of the whole VLM group: the group with the most blocks in its name."""
    whole = max((key.split("/")[0] for key in summary["executions"]), key=lambda name: name.count("+"))
    out = {}
    for key, entry in summary["executions"].items():
        parts = key.split("/")
        if parts[0] == whole:
            out[(parts[1], next((int(p.split()[0][1:]) for p in parts if p.startswith("@")), 0))] = entry
    return out


def table_pairs(batch):
    green, mask = {}, {}
    for name in GREEN_PAIRS:
        summary = load_json(batch / name / "summary_pairs.json")
        if summary:
            green.update(executions(summary))
    if not green:
        raise FileNotFoundError(", ".join(GREEN_PAIRS))
    for folder in MASK_PAIRS:
        summary = load_json(folder / "summary_pairs.json")
        if summary:
            mask.update(executions(summary))
    section("4  Task book §1.2's executions — the partition by green contexts beside TPC masks "
            "(k = 8 split, 10 Expert steps, stepwise)")
    mid = lambda e, mark: e[mark]["median"]  # noqa: E731
    print(f"  {'execution':18s} {'green ms':>9s} {'mask ms':>9s} {'ratio':>6s}   {'Expert done green / mask':>24s}   "
          f"{'VLM done green / mask':>22s}")
    for mode in ("serial", "dual"):
        g, m = green[(mode, 0)], mask[(mode, 0)]
        print(f"  {mode:18s} {mid(g, 'makespan_ms'):9.2f} {mid(m, 'makespan_ms'):9.2f} "
              f"{mid(g, 'makespan_ms') / mid(m, 'makespan_ms'):6.3f}   {mid(g, 'expert_done_ms'):9.2f} / {mid(m, 'expert_done_ms'):9.2f}"
              f"{'':>4s}   {mid(g, 'vlm_done_ms'):9.2f} / {mid(m, 'vlm_done_ms'):9.2f}")
    quotas = sorted({q for _, q in green if q})
    print(f"\n  {'VLM TPCs':8s} {'fixed green':>12s} {'fixed mask':>11s} {'ratio':>6s} | {'return green':>13s} {'return mask':>12s} "
          f"{'ratio':>6s} | {'net loss green':>14s} {'net loss mask':>13s}")
    serial = {tag: mid((green if tag == "green" else mask)[("serial", 0)], "makespan_ms") for tag in ("green", "mask")}
    for q in quotas:
        line = f"  {q:8d}"
        for mode in ("fixed", "return"):
            g, m = green.get((mode, q)), mask.get((mode, q))
            line += (f" {mid(g, 'makespan_ms'):12.2f} {mid(m, 'makespan_ms'):11.2f} {mid(g, 'makespan_ms') / mid(m, 'makespan_ms'):6.3f} |"
                     if g and m else f" {'—':>12s} {'—':>11s} {'—':>6s} |") if mode == "fixed" else (
                     f" {mid(g, 'makespan_ms'):13.2f} {mid(m, 'makespan_ms'):12.2f} {mid(g, 'makespan_ms') / mid(m, 'makespan_ms'):6.3f} |"
                     if g and m else f" {'—':>13s} {'—':>12s} {'—':>6s} |")
        g, m = green.get(("fixed", q)), mask.get(("fixed", q))
        line += (f" {mid(g, 'makespan_ms') - serial['green']:+14.1f} {mid(m, 'makespan_ms') - serial['mask']:+13.1f}" if g and m else "")
        print(line)
    print("  makespan in ms, medians of 30 iterations. Net loss = fixed makespan − serial makespan.")
    for name in GREEN_PAIRS:
        summary = load_json(batch / name / "summary_pairs.json")
        if not summary:
            continue
        pair = summary["pair"]
        latency = {q: e["return_latency_ms"]["median"] for (mode, q), e in executions(summary).items()
                   if mode == "return" and e["return_latency_ms"]}
        print(f"  {name}: quotas {pair['quotas']}, Expert {pair['expert_steps']} steps; graphs' SMs as captured: " + "; ".join(
            f"{k} {sms_text(v)}" for k, v in pair["graph_sms"].items() if k.startswith("expert") or k.startswith("pg6"))
            + "; return latency ms: " + ", ".join(f"@{q} {v:.2f}" for q, v in latency.items()))
        print(f"    host cost of a graph launch, median µs: " + ", ".join(f"{k.replace('graph_launch_', '')} {v['median']:.1f}"
                                                                           for k, v in summary["cpu_cost_us"].items()))
        if pair["cannot_run"]:
            print(f"    not run: {pair['cannot_run']}")
    print("  mask: " + ", ".join(f.relative_to(ROOT).as_posix().replace("results/", "") for f in MASK_PAIRS) + ".")


def table_profiler(batch):
    summary = load_json(batch / "w-profiler/summary_profiler.json")
    if not summary:
        raise FileNotFoundError("w-profiler")
    section("5  The same graphs outside and inside torch.profiler (CUPTI tracing) — CUDA-event ms, medians. Profiler runs")
    print(f"  {'':10s} {'no profiler':>12s} {'inside':>10s} {'difference':>11s}   {'no profiler':>24s}   {'inside':>24s}")
    for name in [*BLOCKS, "inference"]:
        a, b = summary["no_profiler"][name], summary["inside_profiler"][name]
        span = lambda s: f"[{s['min']:.3f}, {s['max']:.3f}]"  # noqa: E731
        print(f"  {name:10s} {a['median']:12.3f} {b['median']:10.3f} {100 * (b['median'] / a['median'] - 1):+10.2f} %   "
              f"{span(a):>24s}   {span(b):>24s}")
    marker = summary["marker_kernel_us"]
    print(f"  the marker kernel (smid_sweep, the witness node launched directly, before every replay) on the GPU: median "
          f"{marker['median']:.2f} µs, {marker['min']:.2f}..{marker['max']:.2f} (n {marker['n']})")
    print(f"  {summary['kernel_kinds']} kinds of GPU kernel recorded in the session")
    print(f"\n  one inference replay by replay (the trace's second inference): what ran on the GPU between two markers")
    print(f"  {'replay':8s} {'kernels':>7s} {'GPU busy ms':>11s} {'span ms':>8s}  most of the GPU time")
    expert_shown = False
    for segment in summary["segments"]:
        if segment["label"] == "expert":  # the Expert's steps are alike: the first is listed, all give the median below
            if expert_shown:
                continue
            expert_shown = True
        print(f"  {segment['label']:8s} {segment['kernels']:7d} {segment['gpu_us'] / 1e3:11.3f} {segment['span_us'] / 1e3:8.3f}  "
              + "; ".join(f"{k['name'][:44]} x{k['count']} {k['us'] / 1e3:.2f}" for k in segment["top"][:3]))
    expert = [s for s in summary["segments"] if s["label"] == "expert"]
    if expert:
        print(f"  (the Expert step is one of {len(expert)} alike, its first replay shown; median kernels "
              f"{statistics.median(s['kernels'] for s in expert):.0f}, median GPU busy "
              f"{statistics.median(s['gpu_us'] for s in expert) / 1e3:.3f} ms)")


def table_counters(batch):
    for part in ("mask", "green"):
        path = batch / f"ncu-gemm-{part}.txt"
        if path.exists():
            section(f"6  Nsight Compute — {'TPC masks and no partition' if part == 'mask' else 'green contexts'}: SMs a cuBLAS "
                    f"GEMM ran on. Profiler runs, the board's clocks not locked")
            print(path.read_text().rstrip())


def main():
    batch = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        print(f"tables of {batch.name}, written by tables.py")
        for table in (table_witness, table_check, table_quota, table_pairs, table_profiler, table_counters):
            try:
                table(batch)
            except Exception as error:  # noqa: BLE001  - a window that is missing must not hide the others
                print(f"\n[{table.__name__[6:]}] not tabulated: {error!r}")
    (batch / "tables.txt").write_text(out.getvalue())
    sys.stdout.write(out.getvalue())


if __name__ == "__main__":
    main()
