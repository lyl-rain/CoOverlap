#!/usr/bin/env python3
"""Step 7.2's entry — one scheduler at one budget, or all of them over a grid of budgets (the user's "完善调度器对照组"
of 2026-12-18). The schedulers themselves are pi05/schedulers.py; this writes what a board batch reads.

  python3 -B tools/pi05_scheduler.py --scheduler dp --period-ms 185 [--out DIR]
      the plan table of one scheduler at one budget, its record (the six items of the request), the replayer's plan
      file (--co-run select, single-layer graphs) and the replay command; --out writes them, --run starts the replay
      on the board through tools/pi05_replay.sh (nothing is started without it)
  python3 -B tools/pi05_scheduler.py --scheduler all --scan 150:220:0.1 --out DIR
      every scheduler over the grid: records.csv (a row a scheduler and budget), timing.csv (what each cost to plan),
      plans_<scheduler>.csv and .txt (the plan tables), select/ (the replayer's plan file once a distinct plan),
      measurements.csv (identical plans measured once) and summary.txt

Offline on the Mac; nothing here needs torch or the board. The models, the margin and the operators are not touched:
every number comes from the frozen timing table.
"""
import argparse
import hashlib
import json
import os
import pathlib
import platform
import shlex
import statistics
import sys
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pi05"))
import schedulers as S   # noqa: E402

ROOT = HERE.parent
REPLAY = ROOT / "tools" / "pi05_replay.sh"
MEASUREMENT_COLUMNS = ("period_ms", "plan_id", "path", "k", "publish_ms", "min_slack_ms", "schedulers",
                       "n_schedulers", "online_twin")
PLAN_LONG_COLUMNS = ("scheduler", "period_ms", *S.PLAN_COLUMNS)


def sha256_of(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def period_tag(period):
    return str(float(period))            # as Codex's compiler names its tables: P180.0


def wide(text):
    """A cell's width on a terminal: a CJK character counts two."""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(text))


def put(text, width, align=">"):
    text = str(text)
    pad = " " * max(0, width - wide(text))
    return text + pad if align == "<" else pad + text


# ---- one scheduler at one budget ---------------------------------------------------------------------------

def one(edges, period, name, repeats=15, table_repeats=3, refreshes=250, replay_out=None):
    """-> what is printed and written of one scheduler at one budget: the plan rows, the record, the timing row, the
    replayer's plan file text and option list (the static schedulers), the online table and its option list (the
    adaptive one)."""
    solved = S.solve_budget(edges, period, schedulers=(name,), repeats=repeats, table_repeats=table_repeats,
                            with_table=name == "adaptive")
    path, record, timing = solved["plans"][name], solved["records"][name], solved["timing"][name]
    out = {"period": period, "scheduler": name, "record": record, "timing": timing, "path": path, "refreshes": refreshes}
    if path is not None:
        tag = f"P{period_tag(period)}_{name}"
        out.update({"rows": S.plan_rows(path, period), "facts": S.facts(path, period),
                    "select_text": S.select_text(path, f"chosen by {name} at P = {period:g} ms"),
                    "select_file": f"select/{S.plan_id(path)}.csv"})
        out["replay_static"] = S.replay_args_static(path, period, out["select_file"], replay_out or f"{tag}_replay", refreshes)
    if name == "adaptive" and path is not None:
        out["table_text"] = solved["table"]
        out["table_sha256"] = solved["table_sha256"]
        out["table_file"] = f"table_P{period_tag(period)}_publish_adaptive.json"
        out["replay_adaptive"] = S.replay_args_adaptive(json.loads(solved["table"]), out["table_file"],
                                                        replay_out or f"P{period_tag(period)}_adaptive_replay", refreshes)
    return out


def block_text(result):
    """One budget of one scheduler as it is printed and as it stands in a plan book."""
    record, rows, timing = result["record"], result.get("rows", []), result["timing"]
    name, period = result["scheduler"], result["period"]
    lines = [f"{name} — P = {period:g} ms"]
    if record["status"] != "RUN":
        return lines + [f"  no plan: {record['why']}"]
    f = result["facts"]
    lines.append(f"  完整刷新周期数 k = {f['k']}；预测 KV 发布时间 {f['publish_ms']:.3f} ms（双方完成 {f['ready_ms']:.3f} ms）；"
                 f"最小安全余量 {f['min_slack_ms']:.3f} ms；模型外推候选：{'有' if f['extrapolated_edges'] else '无'}"
                 f"（{f['extrapolated_edges']} 条边）；配额 {record['quotas'] or '只用串行'}")
    lines.append(f"  对模型穷举最优的差距（{record['space']}）：{record['gap_ticks']:+d} 拍 / {record['gap_publish_ms']:+.3f} ms 发布 / "
                 f"{record['gap_slack_ms']:+.3f} ms 余量；对全部候选的穷举最优：{record['full_gap_ticks']:+d} 拍 / "
                 f"{record['full_gap_publish_ms']:+.3f} ms / {record['full_gap_slack_ms']:+.3f} ms")
    cost = (f"算法规划时间 {timing['plan_us']:.1f} µs（{timing['repeats']} 次的中位；候选生成 {timing['candidates_us']:.1f} µs；"
            f"看过 {timing['examined']} 条边、比较 {timing['relaxed']} 次")
    if name == "adaptive":
        cost += f"；编表 {timing['table_compile_us']:.0f} µs；每拍查表 {timing['decide_us']:.1f} µs（最大 {timing['decide_us_max']:.1f}）"
    lines.append("  " + cost + "）")
    lines.append("  计划 " + record["path"])
    widths = [max(11, wide(cell)) for cell in S.PLAN_COLUMNS_ZH[:11]]
    lines.append("  " + " ".join(put(cell, w, "<") for cell, w in zip(S.PLAN_COLUMNS_ZH[:11], widths)))
    for row in rows:
        lines.append("  " + " ".join(put(row[c], w) for c, w in zip(S.PLAN_COLUMNS[:11], widths)))
    return lines


def write_one(result, out):
    """The files of one scheduler at one budget under `out` -> (the record as written, {what: path}). A plan file
    that exists with another content is refused (a plan's name is its path: the same name must be the same plan)."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"P{period_tag(result['period'])}_{result['scheduler']}"
    written = {}
    record = {"scheduler": result["scheduler"], "period_ms": result["period"], "record": result["record"],
              "timing": result["timing"]}
    if result["record"]["status"] == "RUN":
        plan_file = out / f"{tag}_plan.csv"
        plan_file.write_text("# " + " | ".join(S.PLAN_COLUMNS_ZH) + "\n" + ",".join(S.PLAN_COLUMNS) + "\n"
                             + "".join(",".join(str(row[c]) for c in S.PLAN_COLUMNS) + "\n" for row in result["rows"]),
                             encoding="utf-8")
        written["计划表"] = plan_file
        (out / "select").mkdir(exist_ok=True)
        select_file = out / result["select_file"]
        if select_file.exists() and not S.same_plan(select_file.read_text(), result["path"]):
            raise SystemExit(f"{select_file} exists with another plan: a plan's name must be one plan")
        if not select_file.exists():
            select_file.write_text(result["select_text"])
        written["回放计划文件"] = select_file
        record.update({"plan_rows": result["rows"], "select_file": str(select_file),
                       "select_sha256": hashlib.sha256(result["select_text"].encode()).hexdigest(),
                       "replay_static": ["bash", str(REPLAY), *result["replay_static"]]})
        if result["scheduler"] == "adaptive":
            table_file = out / result["table_file"]
            if table_file.exists() and table_file.read_text() != result["table_text"]:
                raise SystemExit(f"{table_file} exists with another content: choose a fresh --out")
            table_file.write_text(result["table_text"])
            written["在线表"] = table_file
            record.update({"online_table": str(table_file), "online_table_sha256": result["table_sha256"],
                           "replay_adaptive": ["bash", str(REPLAY), *result["replay_adaptive"]]})
    record_file = out / f"{tag}_record.json"
    record_file.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    written["记录"] = record_file
    return record, written


def absolute(result, out):
    """The replay option lists of a written result, pointing at the files under `out`."""
    out = pathlib.Path(out).resolve()
    if result["record"]["status"] != "RUN":
        return {}
    argv = list(result["replay_static"])
    argv[argv.index("--select-plan") + 1] = str(out / result["select_file"])
    lists = {"static": argv}
    if result["scheduler"] == "adaptive":
        argv = list(result["replay_adaptive"])
        argv[argv.index("--online-table") + 1] = str(out / result["table_file"])
        lists["adaptive"] = argv
    return lists


# ---- the scan ----------------------------------------------------------------------------------------------

def book_text(name, results):
    lines = [f"{name} — plans by budget (Step 7.2; pi05/schedulers.py over the frozen timing table; the five fits' "
             f"maximum; D = P, δ = {S.MARGIN:g} ms; the same ranking for every scheduler)"]
    for result in results:
        lines += block_text(result) + [""]
    return "\n".join(lines)


def measurement_plan(measurements, periods):
    """measurement_plan.txt: the windows a board batch would run — the integer budgets and the comparison script's
    selected points, one line a (budget, plan): the plan, what the model says of it, the schedulers it serves."""
    chosen = sorted({p for p in periods if float(p).is_integer()} | {177.0, 185.0, 188.0, 190.0, 191.0, 218.0, 220.0})
    lines = ["The measurement plan of the static schedulers — identical plans measured once (measurements.csv in full)",
             "=" * 110,
             "a line a (budget, plan): k, the predicted KV publication and the smallest slack by the frozen model; the static",
             "schedulers that chose it. The adaptive scheduler's window is its own at every budget (the decision between the",
             "periods differs), also where its initial plan is one of these (mark *).", ""]
    said = 0
    for period in chosen:
        rows = [m for m in measurements if abs(float(m["period_ms"]) - period) < 1e-9]
        if not rows:
            continue
        said += 1
        lines.append(f"P = {period:g} ms — {len(rows)} window{'s' if len(rows) > 1 else ''}")
        for m in rows:
            lines.append(f"   {m['path']:<34s} k = {m['k']}  publish {float(m['publish_ms']):9.3f} ms  slack {float(m['min_slack_ms']):7.3f} ms"
                         f"   {m['schedulers']}{'  *' if m['online_twin'] else ''}")
    lines += ["", f"{len(chosen)} budgets asked for, {said} with a plan."]
    return "\n".join(lines) + "\n"


def summarize(records, timing, measurements, edges_path, schedulers, checked=(0, 0)):
    """summary.txt's text from the scan's in-memory rows."""
    by = {(r["scheduler"], float(r["period_ms"])): r for r in records}
    tby = {(t["scheduler"], float(t["period_ms"])): t for t in timing}
    budgets = sorted({float(r["period_ms"]) for r in records})
    plans_of = lambda name: [by[(name, p)] for p in budgets if by.get((name, p), {}).get("status") == "RUN"]   # noqa: E731
    dp_at = lambda r: by.get(("dp", float(r["period_ms"])), {}).get("status") == "RUN"                       # noqa: E731
    full = plans_of("dp")
    lines = ["Step 7.2 — the schedulers over the frozen model", "=" * 110]
    lines.append(f"grid: {len(budgets)} budgets, {budgets[0]:g}–{budgets[-1]:g} ms; the whole candidate set has a complete plan at "
                 f"{len(full)} of them" + (f" ({full[0]['period_ms']}–{full[-1]['period_ms']})" if full else "")
                 + f"; the timing table {edges_path.name}, sha256 {S.TIMING_SHA256[:16]}…; margin {S.MARGIN:g} ms, D = P")
    lines.append("")
    lines.append("scheduler       budgets  = dp's  = optimum  +periods  +publication  −slack  extrapol.  "
                 "plan µs a budget (median, min…max)  examined  relaxed  dp calls")
    for name in schedulers:
        mine = plans_of(name)
        if not mine:
            lines.append(f"{name:15s} {0:7d}")
            continue
        same_dp = sum(r["path"] == by[("dp", float(r["period_ms"]))]["path"] for r in mine if dp_at(r))
        is_opt = sum(r["same_as_full_optimum"] == 1 for r in mine)
        more = sum(r["full_gap_ticks"] > 0 for r in mine)
        later = sum(r["full_gap_publish_ms"] > 1e-6 for r in mine)
        less = sum(r["full_gap_slack_ms"] > 1e-6 for r in mine)
        extrap = sum(r["extrapolated_edges"] > 0 for r in mine)
        times = [tby[(name, float(r["period_ms"]))]["plan_us"] for r in mine]
        looked = statistics.mean(tby[(name, float(r["period_ms"]))]["examined"] for r in mine)
        compared = statistics.mean(tby[(name, float(r["period_ms"]))]["relaxed"] for r in mine)
        calls = tby[(name, float(mine[0]["period_ms"]))]["dp_calls"]
        lines.append(f"{name:15s} {len(mine):7d} {same_dp:7d} {is_opt:9d} {more:9d} {later:13d} {less:7d} {extrap:10d}  "
                     f"{statistics.median(times):8.1f} ({min(times):.1f}…{max(times):.1f})  {looked:8.0f} {compared:8.0f} {calls:8d}")
    lines.append("  budgets: with a plan; = dp's: the plan is dp's; = optimum: it is the whole set's exhaustive optimum; "
                 "+periods / +publication / −slack: budgets where it")
    lines.append("  uses more periods, publishes later or keeps less slack than that optimum; extrapol.: budgets whose plan has "
                 "an edge without a measurement of")
    lines.append("  the same configuration; plan µs: the algorithm's own time a budget, the shared candidate generation apart")
    lines.append("")
    if "dp" in schedulers and "best-fixed" in schedulers:
        both = [(by[("best-fixed", p)], by[("dp", p)]) for p in budgets
                if by.get(("best-fixed", p), {}).get("status") == "RUN" and by.get(("dp", p), {}).get("status") == "RUN"]
        count = {"fewer": 0, "earlier": 0, "slack": 0, "equal": 0}
        for a, b in both:
            if a["k"] > b["k"]:
                count["fewer"] += 1
            elif float(a["publish_ms"]) - float(b["publish_ms"]) > 1e-5:
                count["earlier"] += 1
            elif float(b["min_slack_ms"]) - float(a["min_slack_ms"]) > 1e-5:
                count["slack"] += 1
            else:
                count["equal"] += 1
        lines.append(f"dp against best-fixed at the {len(both)} budgets where both have a plan (the comparison script's statuses, "
                     f"which name dp's gain): dp uses fewer periods at {count['fewer']}, publishes earlier at {count['earlier']}, "
                     f"only keeps more slack at {count['slack']}; equal at {count['equal']}")
    for name in ("greedy", "adaptive"):
        if name in schedulers and full:
            same = sum(1 for p in budgets if dp_at(by.get((name, p), {"period_ms": p}))
                       and by.get((name, p), {}).get("path") == by[("dp", p)]["path"])
            lines.append(f"{name}'s plan is dp's at {same} of the {len(full)} budgets where dp has a plan"
                         + (f"; not dp's or no plan at {len(full) - same}" if len(full) != same else ""))
    if "serial" in schedulers and plans_of("serial"):
        mine = plans_of("serial")
        lines.append(f"serial: a plan at {mine[0]['period_ms']}–{mine[-1]['period_ms']} ms ({len(mine)} budgets)")
    if "manual-fixed" in schedulers and plans_of("manual-fixed"):
        mine = plans_of("manual-fixed")
        same = sum(r["path"] == by[("dp", float(r["period_ms"]))]["path"] for r in mine if dp_at(r))
        lines.append(f"manual-fixed: a plan at {mine[0]['period_ms']}–{mine[-1]['period_ms']} ms ({len(mine)} budgets); "
                     f"it is dp's plan at {same} of them")
    lines.append("")
    cells = sum(m["n_schedulers"] for m in measurements)
    per_budget = {}
    for m in measurements:
        per_budget[m["period_ms"]] = per_budget.get(m["period_ms"], 0) + 1
    spread = {}
    for n in per_budget.values():
        spread[n] = spread.get(n, 0) + 1
    lines.append(f"identical plans (the static schedulers): {cells} (scheduler, budget) cells -> {len(measurements)} (budget, plan) "
                 f"windows = {len(measurements) / cells:.1%} of the cells; {len({m['plan_id'] for m in measurements})} distinct plans")
    lines.append("  distinct static plans a budget: " + ", ".join(f"{n}: {c} budgets" for n, c in sorted(spread.items())))
    for name in schedulers:
        if name == "adaptive":
            continue
        total = sum(name in m["schedulers"].split("|") for m in measurements)
        shared = sum(name in m["schedulers"].split("|") and m["n_schedulers"] > 1 for m in measurements)
        if total:
            lines.append(f"  {name}: {total} plans, {shared} of them another static scheduler's plan at the same budget")
    twins = sum(m["online_twin"] for m in measurements)
    lines.append(f"the adaptive scheduler's initial plan equals a static plan at {twins} budgets — its windows are its own there: "
                 "the decision between the periods differs")
    if "adaptive" in schedulers:
        rows = [tby[("adaptive", float(r["period_ms"]))] for r in plans_of("adaptive")]
        if rows:
            lines.append(f"adaptive: the online table compiled in {statistics.median(t['table_compile_us'] for t in rows):.0f} µs "
                         f"(median over budgets); one decision {statistics.median(t['decide_us'] for t in rows):.1f} µs (median), "
                         f"{max(t['decide_us_max'] for t in rows):.1f} µs (largest); the nominal path reproduces dp's plan at "
                         f"{sum(t['nominal_path_reproduced'] is True for t in rows)} of {len(rows)} budgets")
    oracle = [t for t in timing if t["scheduler"] == "exhaustive-optimum"]
    if oracle:
        lines.append(f"the exhaustive optimum (every shortest plan enumerated): {statistics.median(t['plan_us'] for t in oracle):.0f} µs "
                     f"(median), {max(t['relaxed'] for t in oracle)} shortest plans at the most")
    lines.append(f"planning times were measured on this Mac ({platform.machine()}, Python {platform.python_version()}); "
                 "the board's are its own")
    if checked[0]:
        lines.append(f"checked by the executor's own code: all {checked[0]} plan files read by replay_run.py's read_plan and every "
                     f"plan's option list parsed by its parse_args; the adaptive option list parsed at {checked[1]} budgets")
    return "\n".join(lines) + "\n"


def conditions(edges_path, schedulers, periods):
    code = {rel: sha256_of(ROOT / rel) for rel in ("pi05/schedulers.py", "tools/pi05_scheduler.py", "pi05/replay_run.py",
                                                   "pi05/online_policy.py", "tools/pi05_full_tpc.py")}
    return {"step": "7.2", "title": "完善调度器对照组 — the schedulers over the frozen model, offline",
            "schedulers": list(schedulers),
            "ranking": "the fewest periods, then the earliest KV publication (k − 1)·P + U, then the largest minimum "
                       "slack, then the fewest extrapolated edges",
            "conditions": {"hardware": "AGX Orin 64GB", "model": "π0.5",
                           "input_layout": "contract = 561 positions (--layout contract)",
                           "precision": "BF16, the accepted configuration of tools/pi05_replay.sh",
                           "expert": "10 steps a period (--steps 10 --num-steps 10)", "vlm": "SigLIP + 18 PaliGemma layers",
                           "gpu_partition": "SM mask (the lowest q TPCs for the VLM, the rest for the Expert job)",
                           "quota_range_tpcs": list(S.QUOTAS),
                           "performance_model": "the frozen timing table: the five fits' maximum an edge "
                                                f"({edges_path.name}, sha256 {S.TIMING_SHA256})",
                           "margin_ms": S.MARGIN, "deadline": "D = P",
                           "cuda_graph": "single-layer graphs (--block-layers " + ",".join(["1"] * (S.END - 1)) + ")",
                           "kv_versions": "2, double buffer (--lifecycle --versions 2)",
                           "opportunistic_append": "off (--append none)", "external_load": "none"},
            "executor": {"static": "--co-run select --select-plan <plan file>",
                         "adaptive": "--co-run online --policy full --online-table <table> --online-quotas 1,2,3,4,5,6,7"},
            "hand_written_plan": list(S.MANUAL_PLAN),
            "grid": {"from": periods[0], "to": periods[-1], "points": len(periods)},
            "code_sha256": code}


def scan(edges, edges_path, periods, out, schedulers=S.SCHEDULERS, repeats=15, table_repeats=3, log=None):
    """Every scheduler over every budget -> the files under `out` (summary.txt last). -> the summary's text."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    say = log or (lambda text: None)
    records, timing, measurements, books, select_notes = [], [], [], {name: [] for name in schedulers}, {}
    adaptive_checked = 0
    for n, period in enumerate(periods):
        solved = S.solve_budget(edges, period, schedulers=schedulers, repeats=repeats, table_repeats=table_repeats,
                                with_table=n % 25 == 0)
        records += list(solved["records"].values())
        timing += list(solved["timing"].values())
        measurements += S.dedup([solved], S.STATIC)
        for name in schedulers:
            if solved["plans"][name] is not None:
                books[name].append({"period": period, "scheduler": name, "record": solved["records"][name],
                                    "timing": solved["timing"][name], "path": solved["plans"][name],
                                    "rows": S.plan_rows(solved["plans"][name], period),
                                    "facts": S.facts(solved["plans"][name], period)})
                select_notes.setdefault(solved["plans"][name], {"names": [], "period": period})["names"].append(name)
        if solved["table"] is not None:        # every 25th budget: the online option list through the executor's parser
            S.check_adaptive(S.replay_args_adaptive(json.loads(solved["table"]), out / "table.json", out / "replay", 250),
                             solved["table"])
            adaptive_checked += 1
        if n % 50 == 0:
            say(f"{n + 1}/{len(periods)} budgets")
    S.write_csv(out / "records.csv", records, S.RECORD_COLUMNS)
    S.write_csv(out / "timing.csv", timing, S.TIMING_COLUMNS)
    S.write_csv(out / "measurements.csv", measurements, MEASUREMENT_COLUMNS)
    (out / "measurement_plan.txt").write_text(measurement_plan(measurements, periods), encoding="utf-8")
    for name in schedulers:
        if books[name]:
            S.write_csv(out / f"plans_{name}.csv", ({"scheduler": name, **row} for r in books[name] for row in r["rows"]),
                        PLAN_LONG_COLUMNS)
            (out / f"plans_{name}.txt").write_text(book_text(name, books[name]), encoding="utf-8")
    (out / "select").mkdir(exist_ok=True)
    read_plan = S.executor()[1]
    for path, chosen in select_notes.items():
        note = (f"chosen by {', '.join(dict.fromkeys(chosen['names']))} at {len(chosen['names'])} budgets of the scan, "
                f"{chosen['period']:g} ms the first; the replayer's --co-run select reads it with --block-layers "
                f"{','.join(['1'] * (S.END - 1))}")
        file = out / "select" / f"{S.plan_id(path)}.csv"
        file.write_text(S.select_text(path, note))
        # the executor's own reader on the file and its own parser on the plan's option list (at the plan's first budget)
        if [row[0] for row in read_plan(file)] != ["siglip"] + [f"pg{n}" for n in range(S.END - 1)]:
            raise AssertionError(f"{file.name} is not read as the 19 sub-blocks of the single-layer split")
        S.check_static(S.replay_args_static(path, chosen["period"], file, out / "replay", 250), file)
    (out / "conditions.json").write_text(json.dumps(conditions(edges_path, schedulers, periods), indent=1, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    text = summarize(records, timing, measurements, edges_path, schedulers, checked=(len(select_notes), adaptive_checked))
    (out / "summary.txt").write_text(text, encoding="utf-8")
    return text


# ---- the command line ---------------------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scheduler", choices=(*S.SCHEDULERS, "all"), required=True)
    parser.add_argument("--period-ms", type=float, help="one budget in ms (one scheduler or `all`)")
    parser.add_argument("--scan", help="lo:hi:step — a grid of budgets instead of one")
    parser.add_argument("--out", type=pathlib.Path, help="where the files go (the scan and --run need it)")
    parser.add_argument("--timing", type=pathlib.Path, help=f"the frozen timing table (default: the first of {S.TIMING_SOURCES})")
    parser.add_argument("--refreshes", type=int, default=250, help="refreshes a replay window in the replay commands")
    parser.add_argument("--repeats", type=int, default=15, help="how often a scheduler is timed at a budget")
    parser.add_argument("--run", action="store_true", help="one scheduler, one budget, --out and --replay-out: start the replay "
                                                          "on the board through tools/pi05_replay.sh")
    parser.add_argument("--replay-out", type=pathlib.Path, help="with --run: the replay's --out directory (must not exist)")
    args = parser.parse_args(argv)
    if not args.period_ms and not args.scan:
        parser.error("give --period-ms or --scan")
    if args.period_ms and args.scan:
        parser.error("--period-ms and --scan are alternatives")
    if args.scan and not args.out:
        parser.error("--scan writes a record folder: give --out")
    if args.run and (args.scan or args.scheduler == "all" or not args.out or not args.replay_out):
        parser.error("--run takes one scheduler, one budget, --out and --replay-out")
    try:
        edges, edges_path = S.load_timing(args.timing)
    except ValueError as exc:
        parser.error(str(exc))
    if args.scan:
        try:
            periods = S.periods_of(args.scan)
        except ValueError as exc:
            parser.error(str(exc))
        text = scan(edges, edges_path, periods, args.out, schedulers=S.SCHEDULERS if args.scheduler == "all" else (args.scheduler,),
                    repeats=args.repeats, log=lambda t: print(t, file=sys.stderr, flush=True))
        print(text)
        return 0
    names = S.SCHEDULERS if args.scheduler == "all" else (args.scheduler,)
    result = None
    for name in names:
        result = one(edges, args.period_ms, name, repeats=args.repeats, refreshes=args.refreshes,
                     replay_out=args.out / f"P{period_tag(args.period_ms)}_{name}_replay" if args.out else None)
        written = write_one(result, args.out)[1] if args.out else {}
        print("\n".join(block_text(result)))
        if result["record"]["status"] == "RUN":
            if args.out:
                print("  " + "；".join(f"{what} {path}" for what, path in written.items()))
            if name == "adaptive":
                print("  在线机制的回放命令：" + shlex.join(["bash", str(REPLAY), *result["replay_adaptive"]]))
                print("  它的初始计划的静态对照：" + shlex.join(["bash", str(REPLAY), *result["replay_static"]]))
            else:
                print("  回放命令：" + shlex.join(["bash", str(REPLAY), *result["replay_static"]]))
        print()
    if args.run:
        start_replay(result, args, parser)
    return 0


def start_replay(result, args, parser):
    """--run: the replay of one written scheduler through tools/pi05_replay.sh — on the board only (its python
    environment is there); nothing is started unless every check passes."""
    if result["record"]["status"] != "RUN":
        parser.error(f"{args.scheduler} has no plan at {args.period_ms:g} ms")
    if not REPLAY.is_file():
        parser.error(f"{REPLAY} is not here: --run works in the tree of the board")
    if args.replay_out.exists():
        parser.error(f"{args.replay_out} exists: a replay needs a fresh --replay-out")
    lists = absolute(result, args.out)
    if args.scheduler == "adaptive":
        argv = [*lists["adaptive"]]
        S.check_adaptive(argv, result["table_text"])
        if not S.policy_class()(json.loads(result["table_text"])).best_publish_suffix:
            parser.error("this tree's pi05/online_policy.py has no best_publish_suffix: the adaptive table needs it")
    else:
        argv = [*lists["static"]]
        S.check_static(argv, lists["static"][lists["static"].index("--select-plan") + 1])
    argv = [str(args.replay_out.resolve()) if argv[i - 1] == "--out" else x for i, x in enumerate(argv)]
    os.execvp("bash", ["bash", str(REPLAY), *argv])


if __name__ == "__main__":
    sys.exit(main())
