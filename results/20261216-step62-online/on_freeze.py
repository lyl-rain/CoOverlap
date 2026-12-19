#!/usr/bin/env python3
"""Freezes Step 6.2's decision table, window list and expectations for the board (results/20261216-step62-online) —
after the granularity smoke was read, as the user's rule of 2026-12-16 says ("确认误差和显存占用后再冻结正式表").

    python3 -B on_freeze.py          (in the batch folder, on the Mac, after granularity-k4_ref-1L and its .passed, .log,
                                      .clock, .foreign and .mem are pulled from the board)

1. Checks that the three files are what their scripts make — nothing edited by hand: online_table.json is byte for byte
   what on_tables.py compiles from codex/'s frozen copies; on_windows_frozen.csv is what make_windows.py writes; the
   draft expectations are beside them.
2. Reads the granularity window beside Step 6.1's k4_ref windows at 180 ms: a period of the plan composed of
   single-layer graphs (granularity-k4_ref-1L, Step 6.1's code, --co-run select) against the same period as one block
   graph — the cycle by events and the Expert job, medians — and the process's memory (the window's samples, and the
   replay's own record where it has one). Refuses to freeze where a kind of period is off by more than GRANULARITY_MS
   or the memory over MEMORY_GIB: the table's times would then not be what the board does with single-layer graphs —
   the user's call, not this script's.
3. Writes on_expectations.txt (the draft's text, titled frozen, with the gate, the granularity reading and the decision
   appended) and on_frozen.sha256 over the three files; on_frozen.meta.json says how and when. Once: a frozen file is
   never re-frozen here — another table or another window list is another batch folder.
"""
import csv
import hashlib
import json
import pathlib
import sys
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_windows  # noqa: E402
import on  # noqa: E402
import on_tables  # noqa: E402

GRANULARITY = HERE / "granularity-k4_ref-1L"
S61 = HERE.parent / "20261216-step61-static-plans"
GRANULARITY_MS = 1.5      # a kind of period's cycle and Expert job, single-layer composition against the block graph
MEMORY_GIB = 40.0         # the process's peak resident memory (the board has 64 GB, 45 GiB free at a start)
FROZEN = ("online_table.json", "on_windows_frozen.csv", "on_expectations.txt")


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def median(values):
    s = sorted(values)
    return (s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2) if s else float("nan")


def as_made():
    """The table and the window list are what their scripts write; -> the table's sha256."""
    table, _, _ = on_tables.build(tuple(on.quotas()))     # the capture menu as on.py names it: 1, 2
    text = json.dumps(table, indent=1) + "\n"
    got = sha256(HERE / "online_table.json")
    if got != hashlib.sha256(text.encode()).hexdigest():
        raise SystemExit("online_table.json is not what on_tables.py compiles from codex/: not freezing an edited table")
    rows = make_windows.windows("r1")
    with open(HERE / "on_windows_frozen.csv") as f:
        listed = list(csv.DictReader(f))
    if [{k: str(v) for k, v in r.items()} for r in rows] != listed:
        raise SystemExit("on_windows_frozen.csv is not what make_windows.py writes for r1: not freezing an edited list")
    if not (HERE / "on_expectations_draft.txt").exists():
        raise SystemExit("on_expectations_draft.txt is not beside the table")
    return got, len(rows)


def granularity():
    """The granularity window read beside Step 6.1's k4_ref windows at 180 ms."""
    if not (GRANULARITY / "summary_replay.json").exists() or not (GRANULARITY.parent / (GRANULARITY.name + ".passed")).exists():
        raise SystemExit(f"{GRANULARITY.name} is not here with its .passed marker: the single-layer graphs were not confirmed")
    kinds = on.plan_kinds()
    single, first_seen = {}, []
    for r in csv.DictReader(open(GRANULARITY / "periods_P180.csv")):
        if r["blocks"] not in single:
            single[r["blocks"]], first_seen = [], first_seen + [r["blocks"]]
        single[r["blocks"]].append((float(r["period_response_ms"]) - float(r["wake_late_ms"]), float(r["expert_ms"]), float(r["vlm_ms"])))
    if sorted(first_seen) != sorted(kinds):
        raise SystemExit(f"the granularity window's kinds of period are {first_seen}, not the plan's {kinds}")
    block = {}
    for folder in sorted(S61.glob("s61-k4_ref-180-r[0-9]")):
        if (folder / "periods_P180.csv").exists() and (folder.parent / (folder.name + ".passed")).exists():
            for r in csv.DictReader(open(folder / "periods_P180.csv")):
                block.setdefault(r["blocks"], []).append((float(r["period_response_ms"]) - float(r["wake_late_ms"]), float(r["expert_ms"]), float(r["vlm_ms"])))
    one = on.policy()
    plan_edges = [one.edges[one.plan[p]] for p in sorted(one.plan)]
    if ["+".join(on.BLOCKS[e.i:e.j]) for e in plan_edges] != first_seen:   # the plan's periods, met in plan order
        raise SystemExit(f"the window met its kinds of period as {first_seen}, the plan names them {[e.id for e in plan_edges]}")
    rows = []
    for tick, (new, old, edge) in enumerate(zip(first_seen, on.BLOCK_KINDS, plan_edges), 1):
        a, b = single[new], block.get(old) or []
        row = {"tick": tick, "single": new, "block": old, "n_single": len(a), "n_block": len(b),
               "cycle_single": median([x[0] for x in a]), "cycle_block": median([x[0] for x in b]),
               "expert_single": median([x[1] for x in a]), "expert_block": median([x[1] for x in b]),
               "vlm_single": median([x[2] for x in a]), "table_expert": edge.expert, "table_joint": edge.joint, "table_publish": edge.publish,
               "edge": edge.id}
        row["cycle_diff"], row["expert_diff"] = row["cycle_single"] - row["cycle_block"], row["expert_single"] - row["expert_block"]
        row["cycle_minus_table"] = row["cycle_single"] - edge.expert      # the Expert finishes these four periods: its time is the cycle
        rows.append(row)
    summary = json.loads((GRANULARITY / "summary_replay.json").read_text())
    env = summary["environment"]
    peaks = []
    for line in (GRANULARITY.parent / (GRANULARITY.name + ".mem")).read_text().splitlines():   # "<time> VmHWM: <KiB> VmRSS: <KiB>"
        words = line.split()
        peaks += [int(words[i + 1]) / 2 ** 20 for i, w in enumerate(words[:-1]) if w == "VmHWM:" and words[i + 1].isdigit()]
    if len(peaks) < 3:
        raise SystemExit(f"{GRANULARITY.name}.mem holds {len(peaks)} readable samples: the process's memory was not sampled")
    memory = {"peak_rss_gib_samples": max(peaks) if peaks else None, "peak_rss_gib": (env.get("memory") or {}).get("peak_rss_gib"),
              "torch_max_reserved_gib": (env.get("memory") or {}).get("torch_max_reserved_gib"), "capture_seconds": env.get("capture_seconds")}
    clock = (GRANULARITY.parent / (GRANULARITY.name + ".clock")).read_text().splitlines()
    foreign = (GRANULARITY.parent / (GRANULARITY.name + ".foreign"))
    warm = [run["warm_up"] for run in summary["runs"].values()]
    log = (GRANULARITY.parent / (GRANULARITY.name + ".log")).read_text(errors="replace")
    witness = next((line.strip() for line in log.splitlines() if "witness of the 2 side" in line), "")
    return {"rows": rows, "memory": memory, "clock_samples": len(clock), "foreign_samples": len(foreign.read_text().splitlines()) if foreign.exists() else 0,
            "warm_up": warm[0] if warm else None, "witness": witness, "code": "pi05/replay_run.py md5 19d5c0fbf4614455614b1309e9ea91bd, m3.py 395729d5b59725296b35a0b76dcf85e0 (Step 6.1's)"}


def main():
    if (HERE / "on_frozen.sha256").exists():
        raise SystemExit("on_frozen.sha256 is already here: the table, the window list and the expectations are frozen — "
                         "another table or list is another batch folder")
    digest, count = as_made()
    g = granularity()
    worst = max(max(abs(r["cycle_diff"]), abs(r["expert_diff"])) for r in g["rows"])
    peak = g["memory"]["peak_rss_gib_samples"] or g["memory"]["peak_rss_gib"] or 0.0
    print(f"online_table.json sha256 {digest}; the window list: {count} windows as make_windows.py writes them")
    peaks_text = (GRANULARITY.parent / (GRANULARITY.name + ".mem")).read_text().splitlines()
    print(f"the granularity window {GRANULARITY.name}: {g['clock_samples']} clock samples, {g['foreign_samples']} foreign samples; "
          f"warm-up Expert {json.dumps((g['warm_up'] or {}).get('expert_ms'))}; peak RSS {peak:.2f} GiB")
    for r in g["rows"]:
        print(f"  tick {r['tick']} {r['single']:42s} cycle {r['cycle_single']:8.3f} against {r['cycle_block']:8.3f} ({r['cycle_diff']:+.3f}); "
              f"Expert {r['expert_single']:8.3f} against {r['expert_block']:8.3f} ({r['expert_diff']:+.3f}); the table {r['table_expert']:.2f} "
              f"({r['cycle_minus_table']:+.3f}); n {r['n_single']} / {r['n_block']}")
    if worst > GRANULARITY_MS:
        raise SystemExit(f"not freezing: a kind of period is off by {worst:.2f} ms (more than {GRANULARITY_MS:g} ms) — the table's "
                         "times are not what the board does with single-layer graphs; the table or its margins come first (the user's call)")
    if peak > MEMORY_GIB:
        raise SystemExit(f"not freezing: the process peaks at {peak:.1f} GiB of resident memory (more than {MEMORY_GIB:g})")
    when = datetime.now()
    draft = (HERE / "on_expectations_draft.txt").read_text()
    title, rest = draft.split("\n", 1)
    assert "（草稿）" in title, title
    lo, hi = on.EXPERT_GATE
    one = on.policy()
    home = min(one.plan_quotas)      # the warm-up runs under the original plan's quota (replay_run.py: replay.home_quota)
    layer = median([e.expert for e in one.edges.values() if e.j == e.i + 1 and e.q == home and e.i > 0])
    siglip = median([e.expert for e in one.edges.values() if (e.i, e.j, e.q) == (0, 1, home)])
    warm = (g["warm_up"] or {}).get("expert_ms") or {}
    warm_median, warm_max = warm.get("median", float("nan")), warm.get("max", float("nan"))
    L = [title.replace("（草稿）", f"（冻结 {when:%Y-%m-%d %H:%M}）"), rest.rstrip("\n"), "",
         f"5. 门槛与粒度冒烟（冻结前落实，{when:%Y-%m-%d}）",
         f"  Expert 预热门槛 {lo:g}–{hi:g} ms：预热每拍是一个单层子块陪着整个 Expert 任务（原计划的配额 2/6）；决策表给 PaliGemma 层的拍 "
         f"{layer:.2f} ms、SigLIP 的拍 {siglip:.2f} ms（Step 6.1 块图的门槛 155–176 对应的预热中位数是 166.5–168.45 ms），"
         f"板上这一窗实测 {warm_median:.1f} ms（最大 {warm_max:.1f}）。",
         "  粒度冒烟 granularity-k4_ref-1L（板上现有代码，--co-run select，单层图组合出原计划，P = 180 ms，250 刷新）对 Step 6.1 的块图窗口 k4_ref @ 180：",
         f"  {'周期（单层图组合）':44s} {'周期 ms':>9s} {'块图':>9s} {'差':>7s} {'Expert ms':>10s} {'块图':>9s} {'差':>7s} {'决策表':>9s} {'实测−表':>8s}   n"]
    for r in g["rows"]:
        L.append(f"  {'第 ' + str(r['tick']) + ' 拍 ' + r['single']:40s} {r['cycle_single']:9.3f} {r['cycle_block']:9.3f} {r['cycle_diff']:+7.3f} "
                 f"{r['expert_single']:10.3f} {r['expert_block']:9.3f} {r['expert_diff']:+7.3f} {r['table_expert']:9.2f} {r['cycle_minus_table']:+8.3f}   "
                 f"{r['n_single']} / {r['n_block']}")
    high = max(-r["cycle_minus_table"] for r in g["rows"])
    L += [f"  对块图最大的差 {worst:.3f} ms（门槛 {GRANULARITY_MS:g} ms），四处都是单层图组合略快；对决策表自己的四条原计划边，实测周期比表的 Expert 时间低 "
          f"{min(-r['cycle_minus_table'] for r in g['rows']):.2f}–{high:.2f} ms（表偏保守）；",
          f"  进程常驻内存峰值 {peak:.2f} GiB（/proc 每 5 秒采样 {len(peaks_text)} 个；门槛 {MEMORY_GIB:g} GiB）；",
          "  结论：决策表按编译结果冻结，不为单层图的组合代价修正任何时间；冒烟之后图捕获的耗时与 torch 的预留由每种策略的冒烟窗记录。",
          "  （本文件由 on_freeze.py 从草稿生成；冻结后不再改动。）"]
    (HERE / "on_expectations.txt").write_text("\n".join(L) + "\n")
    with open(HERE / "on_frozen.sha256", "w") as f:
        for name in FROZEN:
            f.write(f"{sha256(HERE / name)}  {name}\n")
    meta = {"when": when.strftime("%Y-%m-%d %H:%M:%S"), "table_sha256": digest, "windows": count, "expert_gate_ms": [lo, hi],
            "granularity": {"window": GRANULARITY.name, "rule_ms": GRANULARITY_MS, "worst_ms": round(worst, 3), "memory_rule_gib": MEMORY_GIB,
                            **g}, "codex": on_tables.verified_copies()}
    (HERE / "on_frozen.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print((HERE / "on_frozen.sha256").read_text().rstrip())
    print(f"frozen at {when:%Y-%m-%d %H:%M:%S}: on_expectations.txt, on_frozen.sha256, on_frozen.meta.json")


if __name__ == "__main__":
    main()
