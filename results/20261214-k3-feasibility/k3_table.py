#!/usr/bin/env python3
"""The k = 3 windows as tables (results/20261214-k3-feasibility and results/20261214-k3-feasibility-l9): what the user
asked to record for the short test of 2026-12-14 — per window the period response, the Expert's and the VLM's
completion, the violations and their longest run, the backlog's slope, t_publish; the two 8-layer blocks at their two
start positions; the frozen model's predictions against what the replay did — and scheme C beside scheme D at each
budget.

    python3 k3_table.py [batch folder]        (on the Mac, after the batch has been synced back from the board)

Writes k3_table.txt, k3_windows.csv, k3_kinds.csv, k3_model.csv in the batch folder. Definitions, all read from a
window's own files (periods_P*.csv, refreshes_P*.csv, leadin_P*.csv, summary_replay.json, the driver's log and its
samples):
  the marks        as pi05/replay_run.py defines them: the main mark period_response_wall_ms (r_j -> the host's
                   completion notice), expert_response_ms (r_j -> the Expert job done, by events), the VLM's
                   completion r_j -> its last sub-block's end (wake_late_ms + vlm_start_ms + vlm_span_ms, by events),
                   and a period's GPU cycle by events (period_response_ms - wake_late_ms): what a pairing cell measures
  a violation      the main mark over the budget (the tool's on_time False)
  inherited / own  a violating period that was launched late (wake_late_ms > 0.5 ms) carried the periods before it:
                   its violation is "inherited"; a period launched on time that is still over the budget is the
                   period's "own". The own rate is over the periods launched on time.
  the backlog      wake_late_ms: its slope (least squares, us a period), its maximum, the last period launched late;
                   "steady" figures are over what comes after that period
  the lead-in      the untimed periods before the counted ones: their number, composition and longest cycle. The tool
                   indexes the plan by (index - lead-in) modulo k and takes the next sub-blocks of the scratch
                   refresh, so a lead-in that is not a multiple of k runs the plan a phase off and hands the counted
                   periods a backlog (the first run of 2026-12-14: 8 periods, siglip | pg0 | pg1+pg2, ~289 ms a
                   16-layer period); k3.py's check refuses such a lead-in since
  the screening line   violations <= 1 % of the periods: the user's suggested research screening condition of
                   2026-12-14 ("例如可以暂定 1% … 研究筛选条件"), not a requirement of the task book; a window with no
                   violation at all is listed apart ("零违约")
  t_publish        refreshes_P*.csv: the refresh's release -> the host's observation of its last sub-block's event
What the tables say is the student's reading.
"""
import csv
import json
import pathlib
import statistics
import sys
import time
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
WINDOWS = [("C", 185), ("D", 185), ("D", 190), ("C", 190)]      # in run order
KINDS = ["siglip+pg0", "pg1", "pg2"]
CYCLE = [["siglip", "pg0"], ["pg1"], ["pg2"]]                    # --plan 2,1,1
PERIOD_OF = {"siglip+pg0": 1, "pg1": 2, "pg2": 3}
K = len(CYCLE)
SLOPE_TOL_US = 1.0        # us a period: a backlog that grows no faster
SCREEN_PCT = 1.0          # % of the periods: the user's suggested screening line
LATE_MS = 0.5             # a period launched later than this after its release was held back by the periods before it
BASELINES = [             # the user's table of 2026-12-14: the complete refresh time at 185 ms (t_publish; serial: the ready time)
    ("串行基线 k = 8（3,2,3,2,3,2,3）", 1462.92, "results/20261212-lifecycle: lv-serial-P185, t_publish 中位数"),
    ("优化串行 k = 6（4+4+4+4+2）", 1083.10, "results/20261210-replay-corun: s2-P185 三个窗口, ready 中位数"),
    ("固定分区 2/6 k = 4（方案 A）", 668.07, "results/20261212-lifecycle: lv-fixed-P185, t_publish 中位数"),
]


def quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    low = int(pos)
    return s[low] + (s[min(low + 1, len(s) - 1)] - s[low]) * (pos - low)


def slope(values):
    """least squares of the values against their index, per step."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx, my = (n - 1) / 2, statistics.fmean(values)
    return sum((x - mx) * (y - my) for x, y in zip(xs, values)) / sum((x - mx) ** 2 for x in xs)


def longest_run(flags):
    best = run = 0
    for one in flags:
        run = run + 1 if one else 0
        best = max(best, run)
    return best


def f(x, nd=2, sign=False):
    return "—" if x is None else f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def width(text):
    """a cell's width on the page: a CJK character counts two (the tables carry Chinese row labels)."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(text))


def pad(text, w, right):
    return " " * (w - width(text)) + str(text) if right else str(text) + " " * (w - width(text))


def table(headers, rows, right_from=0):
    widths = [max(width(x) for x in col) for col in zip(headers, *rows)] if rows else [width(h) for h in headers]
    out = ["  ".join(pad(h, w, i >= right_from) for i, (h, w) in enumerate(zip(headers, widths))).rstrip()]
    out.append("  ".join("-" * w for w in widths))
    for r in rows:
        out.append("  ".join(pad(x, w, i >= right_from) for i, (x, w) in enumerate(zip(r, widths))).rstrip())
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def load_window(folder, plan, budget):
    """One window's periods, lead-in, refreshes and summary; None with the reason when the window is not there."""
    name = f"k3-{plan}-{budget}"
    base = folder / name
    if not (base / "summary_replay.json").exists():
        return None, f"{name}: no window (not measured or not passed)"
    summary = json.load(open(base / "summary_replay.json"))
    run = summary["runs"][f"P={budget:g}"]

    def rows(pattern):
        out = []
        for path in sorted(base.glob(pattern)):
            out += list(csv.DictReader(open(path)))
        return out
    clock = folder / f"{name}.clock"
    return {"name": name, "plan": plan, "budget": budget, "summary": summary, "run": run, "periods": rows("periods_P*.csv"),
            "refreshes": rows("refreshes_P*.csv"), "lead": rows("leadin_P*.csv"),
            "foreign": len([x for x in (folder / f"{name}.foreign").read_text().splitlines() if x.strip()])
            if (folder / f"{name}.foreign").exists() else 0,
            "clock": sorted({int(x.split()[1]) for x in clock.read_text().splitlines()
                             if len(x.split()) > 1 and x.split()[1].isdigit()}) if clock.exists() else []}, ""


def window_row(w):
    p, P = w["periods"], w["budget"]
    wall = [float(r["period_response_wall_ms"]) for r in p]
    wake = [float(r["wake_late_ms"]) for r in p]
    viol = [r["on_time"] != "True" for r in p]
    late = [x > LATE_MS for x in wake]
    n = len(p)
    q = max(n // 4, 1)
    last_late = max((i for i, x in enumerate(late) if x), default=-1)
    tpub = [float(r["t_publish_ms"]) for r in w["refreshes"]]
    steady = [float(r["t_publish_ms"]) for r in w["refreshes"] if K * int(r["refresh"]) > last_late]
    lead = w["lead"]
    lead_cycles = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in lead]
    return {"window": w["name"], "plan": w["plan"], "budget_ms": P, "periods": n, "refreshes": len(w["refreshes"]),
            "violations": sum(viol), "violation_pct": 100.0 * sum(viol) / n if n else None,
            "viol_inherited": sum(v and x for v, x in zip(viol, late)), "viol_own": sum(v and not x for v, x in zip(viol, late)),
            "n_on_time_launches": sum(not x for x in late), "own_viol_pct": 100.0 * sum(v and not x for v, x in zip(viol, late)) / max(sum(not x for x in late), 1),
            "late_launches": sum(late), "last_late_launch": last_late,
            "longest_run": longest_run(viol), "expert_late": sum(r["expert_on_time"] != "True" for r in p),
            "wake_max_ms": max(wake) if wake else None, "wake_p50_ms": quantile(wake, 0.5) if wake else None,
            "wake_first_quarter_ms": statistics.fmean(wake[:q]), "wake_last_quarter_ms": statistics.fmean(wake[-q:]),
            "slope_us_per_period": 1000.0 * slope(wake) if n > 1 else None,
            "screen_1pct": sum(viol) <= SCREEN_PCT * n / 100.0 if n else None, "zero_violation": sum(viol) == 0,
            "wall_p50_ms": quantile(wall, 0.5), "wall_p95_ms": quantile(wall, 0.95), "wall_p99_ms": quantile(wall, 0.99),
            "wall_max_ms": max(wall), "slack_p50_ms": P - quantile(wall, 0.5),
            "demand_ms": statistics.fmean(float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in p),
            "tpub_p50_ms": quantile(tpub, 0.5), "tpub_p95_ms": quantile(tpub, 0.95), "tpub_p99_ms": quantile(tpub, 0.99),
            "tpub_max_ms": max(tpub), "tpub_minus_2P_ms": quantile(tpub, 0.5) - 2 * P,
            "steady_n": len(steady), "steady_tpub_p50_ms": quantile(steady, 0.5) if steady else None,
            "steady_tpub_p99_ms": quantile(steady, 0.99) if len(steady) > 1 else None,
            "ready_wall_p50_ms": quantile([float(r["ready_wall_ms"]) for r in w["refreshes"]], 0.5),
            "publish_obs_p50_ms": quantile([float(r["publish_obs_ms"]) for r in w["refreshes"]], 0.5),
            "timeouts": sum(r["timeout"] == "True" for r in w["refreshes"]), "k_hist": json.dumps(w["run"]["k_histogram"]),
            "mismatches": w["run"]["lifecycle"]["version_mismatches"], "foreign_samples": w["foreign"],
            "gpu_clocks_hz": "/".join(str(x) for x in w["clock"]),
            "lead_in": len(lead), "lead_in_aligned": len(lead) % K == 0 and all(
                r["blocks"] == "+".join(CYCLE[int(r["period"]) % K]) for r in lead),
            "lead_in_composition": " | ".join(r["blocks"] for r in lead), "lead_in_max_cycle_ms": max(lead_cycles) if lead_cycles else None}


def kind_rows(w):
    out = []
    for kind in KINDS:
        mine = [r for r in w["periods"] if r["blocks"] == kind]
        if not mine:
            continue
        late = [float(r["wake_late_ms"]) > LATE_MS for r in mine]
        viol = [r["on_time"] != "True" for r in mine]
        wall = [float(r["period_response_wall_ms"]) for r in mine]
        cycle = [float(r["period_response_ms"]) - float(r["wake_late_ms"]) for r in mine]
        expert = [float(r["expert_ms"]) for r in mine]
        eresp = [float(r["expert_response_ms"]) for r in mine]
        vspan = [float(r["vlm_span_ms"]) for r in mine]
        vdone = [float(r["wake_late_ms"]) + float(r["vlm_start_ms"]) + float(r["vlm_span_ms"]) for r in mine]
        out.append({"window": w["name"], "plan": w["plan"], "budget_ms": w["budget"], "period": PERIOD_OF[kind], "kind": kind,
                    "quota": f'{mine[0]["vlm_tpcs"]}/{mine[0]["expert_tpcs"]}', "n": len(mine),
                    "wall_p50_ms": quantile(wall, 0.5), "wall_p95_ms": quantile(wall, 0.95), "wall_p99_ms": quantile(wall, 0.99), "wall_max_ms": max(wall),
                    "cycle_p50_ms": quantile(cycle, 0.5), "cycle_p99_ms": quantile(cycle, 0.99),
                    "expert_p50_ms": quantile(expert, 0.5), "expert_p95_ms": quantile(expert, 0.95), "expert_p99_ms": quantile(expert, 0.99),
                    "expert_response_p50_ms": quantile(eresp, 0.5), "expert_response_p99_ms": quantile(eresp, 0.99),
                    "vlm_span_p50_ms": quantile(vspan, 0.5), "vlm_span_p99_ms": quantile(vspan, 0.99),
                    "vlm_done_p50_ms": quantile(vdone, 0.5), "vlm_done_p95_ms": quantile(vdone, 0.95), "vlm_done_p99_ms": quantile(vdone, 0.99),
                    "violations": sum(viol), "viol_inherited": sum(v and x for v, x in zip(viol, late)),
                    "viol_own": sum(v and not x for v, x in zip(viol, late)), "n_on_time": sum(not x for x in late),
                    "last": "Expert" if quantile(expert, 0.5) >= quantile(vdone, 0.5) else "VLM",
                    "slack_p50_ms": w["budget"] - quantile(wall, 0.5)})
    return out


def main():
    folder = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    pred = list(csv.DictReader(open(folder / "k3_predictions_frozen.csv")))
    meta = json.loads((folder / "k3_predictions_frozen.meta.json").read_text())
    winp = {(r["plan"], int(r["budget"]), r["model"]): r for r in csv.DictReader(open(folder / "k3_windows_frozen.csv"))}
    pj = {(r["plan"], int(r["period"]), r["model"]): r for r in pred if r["joint_pred_ms"]}
    order = ["M0a", "M0b", "M1a-abs", "M1a-lin", "M1a-tab", "M1b", "M2"]
    models = sorted({r["model"] for r in pred}, key=order.index)
    selected = meta["m1a_selected"]
    log = (folder / "driver.log").read_text() if (folder / "driver.log").exists() else ""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")

    windows, wrows, krows, missing = [], [], [], []
    for plan, budget in WINDOWS:
        w, why = load_window(folder, plan, budget)
        if w is None:
            missing.append(why)
            continue
        windows.append(w)
        wrows.append(window_row(w))
        krows += kind_rows(w)
    kinds = {(k["window"], k["kind"]): k for k in krows}
    aligned = all(r["lead_in_aligned"] for r in wrows) if wrows else None

    L = [f"k = 3 可行性短测 — {folder.name}                                        tables built {stamp} by k3_table.py", "=" * 132,
         "split SigLIP + 2 | 8 | 8 (--block-layers 2,8,8), --plan 2,1,1: one refresh = 3 periods — SigLIP + pg0 | pg1 (layers 2–9) | pg2 (layers 10–17).",
         "C = fixed VLM 3 / Expert 5 TPCs in every period; D = SigLIP + pg0 at 2/6, the two 8-layer blocks at 3/5. 561 layout, 10 Expert steps a period",
         "as one graph, two KV versions (--lifecycle), clocks locked (2201.6 / 1300.5 / 3199 MHz), no load, SM mask (libsmctrl).",
         "A violation = the main mark period_response_wall_ms over the budget: inherited (the period was launched late, wake_late > 0.5 ms) or own",
         "(launched on time, still over). The screening line = violations <= {:g} % of the periods (the user's suggested research screening condition,".format(SCREEN_PCT),
         "not a task-book requirement). A short test of 100 refreshes a window: it says whether k = 3 is worth continuing with, not that the deadline",
         "holds in the long run.", ""]
    if aligned is False:
        L += ["THE LEAD-IN OF THESE WINDOWS IS NOT A MULTIPLE OF 3: its periods were siglip | pg0 | pg1+pg2 (a 16-layer period of ~289 ms) and every",
              "counted window starts with the backlog that made — the inherited violations below are that backlog draining. The run with the lead-in",
              "aligned (9 periods) is results/20261214-k3-feasibility-l9.", ""]
    L += ["0. The board's run (the driver's log)"]
    for line in log.splitlines():
        if any(key in line for key in ("===== start", "===== finished", "own checks", "busy", "quiet for", "noted", "another account", "not running", "failed", "missing")):
            L.append("   " + line[:200])
    if missing:
        L += ["   NOT MEASURED: " + "; ".join(missing)]
    if not windows:
        (folder / "k3_table.txt").write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return

    # ---- 1. per window ------------------------------------------------------------------------------------------
    L += ["", "1. Per window: the violations (all, inherited, own), the backlog, the main mark, t_publish"]
    rows_ = []
    for r in wrows:
        state = "零违约" if r["zero_violation"] else ("≤ 1 %" if r["screen_1pct"] else "> 1 %")
        rows_.append([r["window"], r["budget_ms"], r["periods"], f'{r["violations"]} ({r["violation_pct"]:.1f} %) {state}', r["viol_inherited"],
                      f'{r["viol_own"]} / {r["n_on_time_launches"]} ({r["own_viol_pct"]:.1f} %)', r["longest_run"], r["late_launches"],
                      r["last_late_launch"], f(r["wake_max_ms"]), f(r["slope_us_per_period"], 1, True),
                      f(r["wall_p50_ms"]), f(r["wall_p95_ms"]), f(r["wall_p99_ms"]), f(r["wall_max_ms"]),
                      f(r["tpub_p50_ms"]), f(r["tpub_p99_ms"]), f(r["steady_tpub_p50_ms"]), f(r["steady_tpub_p99_ms"]), r["steady_n"]])
    L += table(["window", "P ms", "n", "violations (all)", "inherited", "own / on-time launches", "longest", "late launches", "last late idx",
                "wake max", "backlog us/period", "mark p50", "p95", "p99", "max", "t_pub p50", "p99", "steady t_pub p50", "p99", "n"],
               rows_, right_from=1)
    L += ["   ms. own = the period's own overrun over the periods launched on time; wake max = the largest wake_late; steady t_pub = over the refreshes",
          "   that start after the last late launch (n of them).",
          "   t_publish p50 minus 2P: " + ", ".join(f'{r["window"]} {r["tpub_minus_2P_ms"]:+.2f}' for r in wrows) + " ms.",
          "   the lead-in (untimed): " + "; ".join(
              f'{r["window"]}: {r["lead_in"]} periods' + ("" if r["lead_in_aligned"] else " (NOT a multiple of 3: the plan a phase off)")
              + f', its longest cycle {r["lead_in_max_cycle_ms"]:.1f} ms' for r in wrows) + ".",
          "   k per refresh " + "; ".join(f'{r["window"]}: {r["k_hist"]}, timeouts {r["timeouts"]}, reader mismatches {r["mismatches"]}, '
                                          f'foreign samples {r["foreign_samples"]}, GPU clock {r["gpu_clocks_hz"]} Hz' for r in wrows)]

    # ---- 2. per kind of period -----------------------------------------------------------------------------------
    L += ["", "2. Per kind of period: the main mark, then the Expert's completion and the VLM's completion (r_j -> done, by events) and the period's GPU cycle"]
    rows_ = []
    for k in krows:
        rows_.append([k["window"], k["kind"], k["quota"], k["n"], f(k["wall_p50_ms"]), f(k["wall_p95_ms"]), f(k["wall_p99_ms"]),
                      f(k["expert_response_p50_ms"]), f(k["expert_p99_ms"]), f(k["vlm_done_p50_ms"]), f(k["vlm_done_p95_ms"]), f(k["vlm_done_p99_ms"]),
                      f(k["cycle_p50_ms"]), f(k["cycle_p99_ms"]), f(k["vlm_span_p50_ms"]), f(k["expert_p50_ms"]), k["last"],
                      f'{k["violations"]} = {k["viol_inherited"]} + {k["viol_own"]}/{k["n_on_time"]}'])
    L += table(["window", "period", "q", "n", "mark p50", "p95", "p99", "Expert done p50", "p99", "VLM done p50", "p95", "p99",
                "cycle p50", "p99", "T_V span", "T_E", "ends last", "viol. = inh. + own/on-time"], rows_, right_from=3)
    L += ["   ms. Expert done = r_j -> the Expert job's end; VLM done = r_j -> the period's last sub-block's end; cycle = start event -> the period's end (the pairing",
          "   cells' joint, by events: the backlog does not enter it); T_E / T_V span = the Expert job's / the period's sub-blocks' own GPU time.",
          "   viol. = this kind's violations: all = inherited + own / the periods of the kind launched on time."]

    # ---- 3. the two 8-layer blocks --------------------------------------------------------------------------------
    L += ["", "3. The two 8-layer blocks at their two start positions (pg1 = layers 2–9, pg2 = layers 10–17), both at 3/5"]
    rows_ = []
    for w in windows:
        a, b = kinds.get((w["name"], "pg1")), kinds.get((w["name"], "pg2"))
        if a and b:
            rows_.append([w["name"], f(a["cycle_p50_ms"]), f(b["cycle_p50_ms"]), f(b["cycle_p50_ms"] - a["cycle_p50_ms"], sign=True),
                          f(a["expert_p50_ms"]), f(b["expert_p50_ms"]), f(b["expert_p50_ms"] - a["expert_p50_ms"], sign=True),
                          f(a["vlm_span_p50_ms"]), f(b["vlm_span_p50_ms"]), f(b["vlm_span_p50_ms"] - a["vlm_span_p50_ms"], sign=True),
                          f(a["cycle_p99_ms"]), f(b["cycle_p99_ms"])])
    L += table(["window", "pg1 cycle", "pg2 cycle", "pg2 − pg1", "pg1 T_E", "pg2 T_E", "diff", "pg1 T_V", "pg2 T_V", "diff", "pg1 p99", "pg2 p99"],
               rows_, right_from=1)
    L += ["   ms, medians (p99: the cycle's) of the counted periods. V6_L8_q3 (the pg1 block alone, n = 30): joint 183.90, T_E 183.90, T_V 156.82;",
          "   pg2 was never measured before this batch."]

    # ---- 4. C beside D --------------------------------------------------------------------------------------------
    L += ["", "4. Scheme C beside scheme D at each budget (they differ in the first period only: 3/5 against 2/6)"]
    rows_ = []
    for budget in (185, 190):
        c = next((r for r in wrows if r["plan"] == "C" and r["budget_ms"] == budget), None)
        d = next((r for r in wrows if r["plan"] == "D" and r["budget_ms"] == budget), None)
        if c and d:
            kc, kd = kinds[(c["window"], "siglip+pg0")], kinds[(d["window"], "siglip+pg0")]
            rows_.append([budget, f(kc["cycle_p50_ms"]), f(kd["cycle_p50_ms"]), f(kd["cycle_p50_ms"] - kc["cycle_p50_ms"], sign=True),
                          f(c["tpub_p50_ms"]), f(d["tpub_p50_ms"]), f(d["tpub_p50_ms"] - c["tpub_p50_ms"], sign=True),
                          f'{c["violations"]} ({c["violation_pct"]:.1f} %)', f'{d["violations"]} ({d["violation_pct"]:.1f} %)',
                          f'{c["viol_own"]} ({c["own_viol_pct"]:.1f} %)', f'{d["viol_own"]} ({d["own_viol_pct"]:.1f} %)',
                          f(c["demand_ms"]), f(d["demand_ms"]), f(c["steady_tpub_p50_ms"]), f(d["steady_tpub_p50_ms"])])
    L += table(["P ms", "C first period", "D first period", "D − C", "C t_pub p50", "D t_pub p50", "D − C", "C violations", "D violations",
                "C own", "D own", "C demand", "D demand", "C steady t_pub", "D steady t_pub"], rows_, right_from=1)
    L += ["   ms. first period = SigLIP + pg0's GPU cycle (median); own = the periods' own violations (their rate over the periods launched on time);",
          "   demand = the mean GPU cycle over the window's periods; steady t_pub = section 1's."]

    # ---- 5. the context of the user's table -------------------------------------------------------------------------
    L += ["", "5. The complete refresh time beside the user's table of 2026-12-14 (t_publish medians; arithmetic only)"]
    rows_ = [[name, f(ms), "", source] for name, ms, source in BASELINES]
    for r in wrows:
        state = "零违约" if r["zero_violation"] else f'{r["violations"]} violations'
        rows_.append([f'k = 3 scheme {r["plan"]}, {r["budget_ms"]} ms ({state})', f(r["tpub_p50_ms"]), f(r["steady_tpub_p50_ms"]), "this batch"])
    L += table(["scheme", "complete refresh ms", "steady ms", "where"], rows_)
    k6 = next((ms for name, ms, _ in BASELINES if "k = 6" in name), None)
    k4 = next((ms for name, ms, _ in BASELINES if "k = 4" in name), None)
    if k6:
        L += ["   against the optimised serial k = 6 at 185 ms (" + f"{k6:.2f}" + "): " + "; ".join(
            f'{r["plan"]} @ {r["budget_ms"]} {100.0 * (r["steady_tpub_p50_ms"] - k6) / k6:+.1f} %' for r in wrows if r["steady_tpub_p50_ms"] is not None)
            + (f". Against the fixed 2/6 k = 4 at 185 ms ({k4:.2f}): " + "; ".join(
                f'{r["plan"]} @ {r["budget_ms"]} {100.0 * (r["steady_tpub_p50_ms"] - k4) / k4:+.1f} %' for r in wrows if r["steady_tpub_p50_ms"] is not None) + "." if k4 else "")]

    # ---- 6. the frozen model against the replay ---------------------------------------------------------------------
    digest = (folder / "k3_predictions_frozen.sha256").read_text().split()[0]
    L += ["", f"6. The frozen model's predictions against the replay (predictions written {meta['written']}, k3_predictions_frozen.csv sha256 {digest[:16]}…;",
          f"the M1a the protocol selected: {selected})"]
    mrows = []
    for w in windows:
        for kind in KINDS:
            k = kinds.get((w["name"], kind))
            if not k:
                continue
            for m in models:
                pr = pj.get((w["plan"], PERIOD_OF[kind], m))
                if not pr:
                    continue
                jp, te, tv = float(pr["joint_pred_ms"]), float(pr["te_pred_ms"]), float(pr["tv_pred_ms"])
                mrows.append({"window": w["name"], "plan": w["plan"], "budget": w["budget"], "kind": kind, "model": m,
                              "joint_pred": jp, "joint_meas": k["cycle_p50_ms"], "joint_err": jp - k["cycle_p50_ms"],
                              "joint_err_pct": 100.0 * (jp - k["cycle_p50_ms"]) / k["cycle_p50_ms"],
                              "te_pred": te, "te_meas": k["expert_p50_ms"], "te_err": te - k["expert_p50_ms"],
                              "tv_pred": tv, "tv_meas": k["vlm_span_p50_ms"], "tv_err": tv - k["vlm_span_p50_ms"],
                              "ends_last_pred": pr["ends_last"], "ends_last_meas": "E" if k["last"] == "Expert" else "V"})
    L += ["   Per kind of period in each window, the joint by events (median): measured, then predicted − measured, ms, per model"]
    rows_ = []
    for w in windows:
        for kind in KINDS:
            k = kinds.get((w["name"], kind))
            if not k:
                continue
            cells = []
            for m in models:
                r = next((x for x in mrows if x["window"] == w["name"] and x["kind"] == kind and x["model"] == m), None)
                cells.append(f(r["joint_err"], sign=True) if r else "n/a")
            rows_.append([w["name"], kind, k["quota"], f(k["cycle_p50_ms"])] + cells)
    L += table(["window", "period", "q", "meas."] + [m + (" *" if m == selected else "") for m in models], rows_, right_from=3)
    L += [f"   * the selected form of M1a. T_E and T_V apart, {selected} only:"]
    rows_ = []
    for r in mrows:
        if r["model"] == selected:
            rows_.append([r["window"], r["kind"], f(r["te_meas"]), f(r["te_err"], sign=True), f(r["tv_meas"]), f(r["tv_err"], sign=True),
                          f'{r["ends_last_pred"]}/{r["ends_last_meas"]}'])
    L += table(["window", "period", "T_E meas", "err", "T_V meas", "err", "last pred/meas"], rows_, right_from=2)
    L += ["   Per model over every (window, kind) the model predicts — the joint by events"]
    rows_ = []
    for m in models:
        g = [r for r in mrows if r["model"] == m]
        if not g:
            continue
        errs = [r["joint_err"] for r in g]
        rows_.append([m + (" *" if m == selected else ""), len(g), f(statistics.fmean(abs(e) for e in errs)),
                      f(statistics.fmean(abs(r["joint_err_pct"]) for r in g)), f(min(errs), sign=True), f(max(errs), sign=True),
                      ", ".join(f'{r["joint_err"]:+.1f}' for r in g)])
    L += table(["model", "n", "MAE ms", "MAPE %", "min err", "max err", "errors, ms (C185: s+0, pg1, pg2 | D185 … | D190 … | C190 …)"], rows_, right_from=1)
    g = [r for r in mrows if r["model"] == selected]
    if g:
        L += [f"   {selected}: the two 8-layer blocks (pg1 and pg2, all four windows): errors "
              + ", ".join(f'{r["joint_err"]:+.2f}' for r in g if r["kind"] != "siglip+pg0") + " ms; the first periods: "
              + ", ".join(f'{r["window"]} {r["joint_err"]:+.2f}' for r in g if r["kind"] == "siglip+pg0") + " ms."]
    L += ["   The window-level calls of the frozen file k3_windows_frozen.csv (wall = joint + the host's notice; feasible = every period within the",
          "   budget; t_pub = 2P + T_V(pg2) + the host overhead when feasible). Measured: all violations against the 1 % line, and the own rate."]
    rows_ = []
    for r in wrows:
        wr = winp.get((r["plan"], r["budget_ms"], selected))
        if wr:
            finite = wr["tpub_pred_ms"] not in ("diverging", "") and r["steady_tpub_p50_ms"] is not None
            terr = f(float(wr["tpub_pred_ms"]) - r["steady_tpub_p50_ms"], sign=True) if finite else "—"
            rows_.append([r["window"], wr["wall_pred_ms"], wr["feasible_pred"], f(float(wr["demand_pred_ms"])),
                          "yes" if r["screen_1pct"] else "no", f'{r["viol_own"]} ({r["own_viol_pct"]:.1f} %)', f(r["demand_ms"]),
                          f(r["steady_tpub_p50_ms"]),
                          wr["tpub_pred_ms"] if wr["tpub_pred_ms"] == "diverging" else f(float(wr["tpub_pred_ms"])), terr])
    L += table(["window", "walls predicted", "feasible pred", "demand pred", "meas. ≤ 1 % (all)", "own viol.", "demand meas.", "steady t_pub meas.",
                "t_pub pred", "err"], rows_, right_from=1)

    text = "\n".join(L) + "\n"
    (folder / "k3_table.txt").write_text(text)
    write_csv(folder / "k3_windows.csv", wrows)
    write_csv(folder / "k3_kinds.csv", krows)
    write_csv(folder / "k3_model.csv", mrows)
    print(text)


if __name__ == "__main__":
    main()
