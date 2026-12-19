#!/usr/bin/env python3
"""Task book §1.1's third criterion — interference — for a pairing run in which the VLM side is the whole
chain of sub-blocks (plain python3, no third-party module).

    interference_table.py RUN/summary_pairs.json --quota DIR/summary_quota.json [--out FILE]

  In a fixed or return execution the two sides run on disjoint SMs — the witnesses of the run say so — so the
  SM quota itself does not explain what a side loses beside its time alone on the same number of TPCs. One row
  per VLM quota of the stepwise executions:

    Expert   done in the co-run | alone on its quota (the quota run's step time × the unit's steps) | ratio
    VLM      done in the co-run | alone on its quota (the group's sub-blocks, summed)                | ratio
    makespan of the execution beside the serial one of the same run

  "Alone" is the quota run's cell, in which every block was captured on the lowest SMs; in the pairing run the
  Expert's are the highest ones of its count. The place of the SMs is not controlled for. In a return execution
  the VLM's last sub-blocks ran with all TPCs (pattern 1100), so its VLM ratio is not a partition's.

The ratios are the tools' numbers put side by side; what they say about the source of the interference is the
reader's.
"""
import argparse
import json
import pathlib


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("summary", type=pathlib.Path)
    p.add_argument("--quota", required=True, type=pathlib.Path, help="summary_quota.json of the same token layout")
    p.add_argument("--out", type=pathlib.Path)
    return p.parse_args()


def load(path):
    return json.loads(pathlib.Path(path).read_text())


def main():
    args = parse_args()
    pair, quota = load(args.summary), load(args.quota)["quota_median_ms"]
    cells = quota["expert"]
    full = str(max(int(k) for k in cells))
    executions = pair["executions"]
    steps = pair["pair"]["expert_steps"]
    group = max(pair["pair"]["groups"], key=lambda g: len(g.split("+")))
    blocks = group.split("+")
    vlm_quotas = {int(n): v for n, v in pair["pair"]["quotas"].items()}
    layout = pair["environment"].get("token_layout", "openpi")
    positions = pair["environment"].get("positions_computed") or "not recorded in that run"
    serial = executions.get(f"{group}/serial/stepwise")

    def entry(mode, q, launch):
        by = pair["pair"]["return_by"] if mode == "return" else None  # the key carries it, as pair_run.summarize builds it
        return executions.get("/".join(x for x in (group, mode, launch, by, f"@{q} TPCs" if q else None) if x))

    lines = [f"interference in fixed partitions — {args.summary.parent.name}, group {group}, launch stepwise; "
             f"token layout {layout}, {positions} positions", "",
             "   in a fixed partition each side runs on its own SMs: the ratio is its time in the co-run over its time "
             "alone on the same", "   number of TPCs (quota run; there every block ran on the lowest SMs — the SMs' place "
             "is not controlled for)", ""]
    header = ["VLM / Expert TPCs", "execution", "Expert co-run ms", "alone ms", "ratio", "VLM co-run ms", "alone ms",
              "ratio", "makespan ms", "against serial ms"]
    rows = []
    full_tpcs = int(full)
    for q in sorted(vlm_quotas):
        expert_tpcs = str(full_tpcs - q)
        expert_alone = steps * quota["expert"][expert_tpcs]
        vlm_alone = sum(quota[b][str(q)] for b in blocks)
        for mode in ("fixed", "return"):
            e = entry(mode, q, "stepwise")
            if e is None:
                continue
            pattern = next(iter(e["restricted"]), "")
            rows.append([f"{q} / {expert_tpcs}", mode, f"{e['expert_done_ms']['median']:.2f}", f"{expert_alone:.2f}",
                         f"{e['expert_done_ms']['median'] / expert_alone:.2f}", f"{e['vlm_done_ms']['median']:.2f}",
                         f"{vlm_alone:.2f}" + (" *" if "0" in pattern else ""),
                         f"{e['vlm_done_ms']['median'] / vlm_alone:.2f}", f"{e['makespan_ms']['median']:.2f}",
                         f"{e['makespan_ms']['median'] - serial['makespan_ms']['median']:+.2f}"
                         f" ({(e['makespan_ms']['median'] / serial['makespan_ms']['median'] - 1):+.1%})"])
    if serial:
        e_alone, v_alone = steps * quota["expert"][full], sum(quota[b][full] for b in blocks)
        dual = entry("dual", None, "stepwise")
        rows.append([f"none (two streams)", "dual", f"{dual['expert_done_ms']['median']:.2f}", f"{e_alone:.2f}",
                     f"{dual['expert_done_ms']['median'] / e_alone:.2f}", f"{dual['vlm_done_ms']['median']:.2f}",
                     f"{v_alone:.2f}", f"{dual['vlm_done_ms']['median'] / v_alone:.2f}",
                     f"{dual['makespan_ms']['median']:.2f}",
                     f"{dual['makespan_ms']['median'] - serial['makespan_ms']['median']:+.2f}"
                     f" ({(dual['makespan_ms']['median'] / serial['makespan_ms']['median'] - 1):+.1%})"])
    cells_ = [header, *rows]
    widths = [max(len(str(r[i])) for r in cells_) for i in range(len(header))]
    lines.append("  ".join(str(c).rjust(w) if i else str(c).ljust(w) for i, (c, w) in enumerate(zip(header, widths))))
    for r in rows:
        lines.append("  ".join(str(c).rjust(w) if i else str(c).ljust(w) for i, (c, w) in enumerate(zip(r, widths))))
    lines += ["", "   serial, same run and launch: makespan "
              + (f"{serial['makespan_ms']['median']:.2f} ms (Expert done {serial['expert_done_ms']['median']:.2f})"
                 if serial else "not in this run"),
              "   * the return execution: its VLM sub-blocks after the Expert completed ran with all TPCs, so the VLM's "
              "\"alone\" is not", "     what it ran on for the whole execution"]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
