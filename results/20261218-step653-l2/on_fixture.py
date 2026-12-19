#!/usr/bin/env python3
"""A window of Step 6.5.3 as files, for the tests and the dry run of results/20261218-step653-l2 (Step 6.5's
on_fixture.py with what Step 6.5.1 adds): what pi05/replay_run.py writes for --co-run online under a window of
on_windows_frozen.csv. The period, lead-in, refresh and incomplete rows are the real loop's own: tests/online_fake.py
runs the tool's online_replay, online_figures and summarize on a virtual clock, under the real policy on the batch's
frozen table (the user's six policies over its three tables), with the window's loss sequence (--loss-sequence: every
period takes its release number's line of the file) and a fake replay whose period times are the table's plus a small
jitter. The rest of the summary — the board, the model, the precision, the clocks, the proof's marks, the load times —
is a real window of Step 6.1's at the window's budget (the template: results/20261216-step61-static-plans/
s61-k4_ref-180-r1), with the online parts rewritten. Not measurements.

    write(folder, name, refreshes=12, lead_in=None, locked=True, foreign=0, change=None, fault=None, template=TEMPLATE,
          log=True)   -> the folder; `name` a window of on_windows_frozen.csv, `lead_in` the window's by default.
        change  {dotted key: value} in the summary (tests/m3_fixture.py's set_path)
        fault   what to break, for a check's test: "decision" (a launched period recorded with another origin),
                "decision_ms" (one period in ten decided in 3 ms), "witness" (a graph of the quota 2 side ran outside
                its SMs), "work" (a refresh with 17 layers), "k" (a refresh's period count one over), "reader" (a refresh
                without its first action), "xt" (a period's reader saw another x_t), "tail" (every tenth period of the
                first kind: its Expert job 20 ms over), "table" (another table's sha256 recorded), "policy" (another
                policy recorded), "lead" (a lead-in period missing), "quota" (a launched period's vlm_tpcs column lies);
                Step 6.5's: "seq_value" (a period's recorded sequence value off by 1 ms), "seq_missing" (a period's
                value emptied), "seq_index" (two neighbouring periods' values swapped), "seq_wait" (a period waited
                3 ms over its value), "seq_d" (a period's d recorded below its value), "seq_load" (a refresh's
                recorded load off its periods'), "seq_sha" (another sequence's sha256 recorded), "seq_name" (another
                file's name recorded), "append_rule" (an appended period recorded with one layer fewer than the rule
                gives), "append_unasked" (a co-run period of an appending window that did not ask the rule);
                Step 6.5.1's, on the check's row of every refresh's work (the faults of the layers need a window whose
                refresh is given up — t653-abandon, t653-abandon-append, t653-abandon-none): "unfinished_layers" (a
                given-up refresh's layers recorded one over), "unfinished_full" (a given-up refresh recorded with all 18),
                "unfinished_appended" (its layers recorded without the ones it appended), "discarded" (a completed
                refresh recorded with a discarded layer), "period_layers" (a period recorded with a layer more than it
                ran: the summary agrees with the period rows, the refresh's row does not), "layers_summary" (the
                summary's layers_completed one over its period rows)
    on_fixture.py <folder> <window> [refreshes] [lead-in]     from the command line
"""
import copy
import csv
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on  # noqa: E402
sys.path.insert(0, str(next(base for base in (HERE, HERE / "tests", HERE.parent.parent / "tests")
                        if (base / "online_fake.py").exists())))          # the live tree's tests/; the frozen copy's tests/
import online_fake as of  # noqa: E402  (the frozen copy carries it; the live tree keeps it in tests/)
import m3_fixture  # noqa: E402  (likewise)

m3 = on.m3
# the real tool's source: the frozen copy beside this script (the batch folder's code/, or this script in a frozen
# copy), else the live tree's — in a dry run's sandbox the real tree (DRYRUN_REAL), where the sandbox's own copy of
# replay_run.py is the stub
REPLAY = (pathlib.Path(os.environ["DRYRUN_REAL"]) / "pi05" / "replay_run.py" if os.environ.get("DRYRUN_REAL")
          else next(base / "pi05" / "replay_run.py" for base in (HERE / "code", HERE, HERE.parent.parent)
                    if (base / "pi05" / "replay_run.py").exists()))
# a real window of Step 6.1 at this budget: the batch folder's results/, or the frozen copy's (code/ -> results/)
def template_of(period_ms):
    """A real window of Step 6.1 at this budget: the plan at 180 ms (block graphs) — the stub's template."""
    name = f"s61-k4_ref-{period_ms:g}-r1"
    return next(base / "20261216-step61-static-plans" / name for base in (HERE.parent, HERE.parent.parent)
                if (base / "20261216-step61-static-plans" / name / "summary_replay.json").exists())


TEMPLATE = template_of(180)
FAULTS = ("decision", "decision_ms", "witness", "work", "k", "reader", "xt", "tail", "table", "policy", "lead", "quota",
          # Step 6.5's: the loss sequence and the append
          "seq_value", "seq_missing", "seq_index", "seq_wait", "seq_d", "seq_load", "seq_sha", "seq_name", "append_rule", "append_unasked",
          # Step 6.5.1's: the layers of a window in which a refresh is given up
          "unfinished_layers", "unfinished_full", "unfinished_appended", "discarded", "period_layers", "layers_summary")
GIVES_UP = {"unfinished_layers", "unfinished_full", "unfinished_appended"}     # these need an unfinished refresh in the window


def proof(fault=None):
    """The witness of the online run as the tool records it: per captured quota the Expert job's graphs on SMs 2q..15
    and all 19 sub-blocks' on 0..2q-1, both versions; the unmasked graphs on all 16 SMs; the coverage counted."""
    names, sides = on.BLOCKS, {}
    all16 = list(range(2 * m3.BOARD["tpcs"]))
    for q in on.quotas():
        vlm_sms, expert_sms = list(range(2 * q)), list(range(2 * q, 2 * m3.BOARD["tpcs"]))
        sms = {"expert": expert_sms, **{b: list(vlm_sms) for b in names}}
        wrong = {}
        if fault == "witness" and q == max(on.quotas()):
            wrong[names[5]] = "ran on SM " + str(expert_sms[0])        # a masked graph outside its side
            sms[names[5]] = vlm_sms + [expert_sms[0]]
        one = {"names": names, "sms": sms, "vlm_sms": vlm_sms, "expert_sms": expert_sms, "wrong": wrong,
               "expert_done_ms": 176.0 + 2.0 * q,                     # the proof periods' marks: invented, not read by a check
               "vlm_block_end_ms": [round(168.0 * (i + 1) / len(names) * q / 2, 1) for i in range(len(names))]}
        sides[str(q)] = {**one, "versions": {"1": {**one, "wrong": dict(wrong)}}}
    serial = {"names": names, "sms": {"expert": all16, **{b: all16 for b in names}}, "vlm_sms": [], "expert_sms": [], "wrong": {},
              "expert_done_ms": 138.7, "vlm_block_end_ms": [round(9.78 * (i + 1), 1) for i in range(len(names))]}
    sides["serial"] = {**serial, "versions": {"1": copy.deepcopy(serial)}}
    menu = on.quotas()
    coverage = {"quotas": menu, "sub_blocks": len(names), "versions": m3.VERSIONS, "witness_periods": (len(menu) + 1) * m3.VERSIONS,
                "masked_vlm_graphs": len(menu) * len(names) * m3.VERSIONS, "masked_job_graphs": len(menu) * m3.VERSIONS,
                "unmasked_graphs": (len(names) + 1) * m3.VERSIONS}
    return {"sides": sides, "coverage": coverage,
            "wrong": {f"{label}:{name}": seen for label, one in sides.items() for name, seen in one["wrong"].items()}}


def break_rows(name, rows, refresh, incomplete, fault):
    """The fault, in the rows themselves (the summary is made from them afterwards)."""
    w, loss = on.window(name), float(on.window(name)["loss_ms"])
    counted = [r for r in rows if r["refresh"] != ""]
    if fault == "decision":
        r = next(r for r in counted if r["origin"] == "plan")
        r["origin"] = "replan"
    elif fault == "decision_ms":
        for r in rows[::10]:
            r["decision_ms"] = 3.0
    elif fault == "work":
        refresh[0]["layers"] = 17
    elif fault in GIVES_UP:             # Step 6.5.1's: the row of a refresh the loop gave up
        if not incomplete:
            raise SystemExit(f"on_fixture.py: the fault {fault} needs a window in which a refresh is given up; {name} gives none up")
        r = incomplete[0]
        if fault == "unfinished_layers":
            r["layers"] = int(r["layers"]) + 1
        elif fault == "unfinished_full":
            r["layers"] = 18
        else:
            appended = sum(len(x["appended"].split("+")) for x in rows if x["refresh"] == r["refresh"] and x["appended"])
            if not appended:
                raise SystemExit(f"on_fixture.py: the fault {fault} needs a given-up refresh that appended a layer; {name}'s appended none")
            r["layers"] = int(r["layers"]) - appended
    elif fault == "discarded":          # a completed refresh recorded with a layer it dropped
        refresh[0]["discarded_layers"] = 1
    elif fault == "period_layers":      # a period recorded with a layer more than it ran
        r = next(r for r in counted if r["status"] == "RUN")
        r["layers"] = int(r["layers"]) + 1
    elif fault == "k":
        refresh[0]["k"] = int(refresh[0]["k"]) + 1
    elif fault == "reader":
        refresh[0]["t_action_ms"], refresh[0]["first_action_period"] = "", int(refresh[0]["first_action_period"]) + 1
    elif fault == "xt":
        counted[3]["xt_ok"] = "False" if isinstance(counted[3]["xt_ok"], str) else False
    elif fault == "tail":
        first = next(r for r in counted if r["status"] == "RUN")
        for r in [x for x in counted if x["blocks"] == first["blocks"]][::10]:
            r["expert_ms"] = float(r["expert_ms"]) + 20.0
            r["expert_response_ms"] = float(r["expert_response_ms"]) + 20.0
    elif fault == "seq_value":           # a period's recorded value off by 1 ms: the sequence row
        next(r for r in counted if float(r["seq_ms"]) > 0)["seq_ms"] = str(float(next(r for r in counted if float(r["seq_ms"]) > 0)["seq_ms"]) + 1.0)
    elif fault == "seq_missing":         # a period's value emptied: the sequence row
        next(r for r in counted if float(r["seq_ms"]) > 0)["seq_ms"] = ""
    elif fault == "seq_index":           # two neighbouring periods' values swapped: the sequence row
        a_, b_ = next((x, y) for x, y in zip(counted, counted[1:]) if x["seq_ms"] != y["seq_ms"])
        a_["seq_ms"], b_["seq_ms"] = b_["seq_ms"], a_["seq_ms"]
    elif fault == "seq_wait":            # a period waited 3 ms over its value: the sequence row
        r = next(r for r in counted if float(r["seq_ms"]) > 0)
        r["loss_ms"] = str(float(r["loss_ms"]) + 3.0)
    elif fault == "seq_d":               # a period's d recorded below its value: the sequence row
        next(r for r in counted if float(r["seq_ms"]) >= 5.0)["d_ms"] = "0.5"
    elif fault == "seq_load":            # a refresh's recorded load off its periods': the sequence row
        refresh[0]["seq_loss_ms"] = float(refresh[0]["seq_loss_ms"]) + 1.0
    elif fault == "append_rule":         # an appended period recorded with one layer fewer than the rule gives
        r = next(r for r in counted if r["appended"])
        r["appended"] = "+".join(r["appended"].split("+")[:-1])
        r["layers"], r["n_blocks"] = int(r["layers"]) - 1, int(r["n_blocks"]) - 1
        for x in refresh:
            if x["refresh"] == r["refresh"]:
                x["appended_layers"] = str(int(x["appended_layers"]) - 1)
    elif fault == "append_unasked":      # a co-run period of an appending window that did not ask the rule
        next(r for r in counted if r["execution"] == "co-run" and r["status"] == "RUN" and r["both_done_ms"] != "")["both_done_ms"] = ""
    elif fault == "quota":
        r = next(r for r in counted if r["status"] == "RUN" and r["execution"] == "co-run")
        r["vlm_tpcs"], r["expert_tpcs"] = r["expert_tpcs"], r["vlm_tpcs"]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def log_lines(w, name, period_ms, periods, lead_in, refreshes, sides, coverage, incomplete):
    """The lines of a window's log that the driver and the checks read."""
    policy = on.policy()
    text = ["loaded; token layout contract: 561 positions computed, 561 live; prompt 49 tokens",
            "lifecycle: 2 versions, inputs A only, restart False; the init proof, versions and graphs bitwise: input A ok",
            "graphs captured; sub-blocks " + str(on.BLOCKS) + "; Expert job 10 step(s); prefix 561 positions in the VLM's graphs, "
            f"561 in the Expert's; a refresh released as the policy and --refresh-release {w['release']} decide",
            f"co-run online: policy {w['policy']}; the tables online_table.json (P = {period_ms:g} ms, δ = {policy.margin:g} ms, "
            f"profile {policy.table.get('profile')}); the original plan "
            + " | ".join(f"{policy.edges[e].label} at {policy.edges[e].q}/{m3.BOARD['tpcs'] - policy.edges[e].q}" for e in policy.plan.values())
            + f"; every sub-block's graphs under quotas {on.quotas()} beside the unmasked ones; the first period's loss "
              f"{float(w['loss_ms']):g} ms, the loss sequence {w['sequence']} ({len(on.sequence_values(name))} periods), "
              f"append {w['append']}, its x_t equal to the step graphs' on the same noise"]
    for label, one in sides.items():
        text.append(f"  witness of the {label} side ({len(one['names'])} sub-blocks), by events: Expert job {one['expert_done_ms']:.1f} ms, "
                    f"the last sub-block ended {one['vlm_block_end_ms'][-1]:.1f} ms; "
                    + ", ".join(f"{name} SMs {sms}" for name, sms in list(one["sms"].items())[:2])
                    + f" … {len(one['sms'])} graphs witnessed")
    text.append(f"  the proof's coverage: {coverage}")
    text.append(f"  P = {period_ms:g} ms: {periods} periods after a lead-in of {lead_in}, {refreshes} refreshes, 1 s")
    text.append(f"wrote out: periods_P{period_ms:g}.csv, leadin_P{period_ms:g}.csv, refreshes_P{period_ms:g}.csv"
                + (f", incomplete_P{period_ms:g}.csv" if incomplete else "") + ", summary_replay.json")
    return text


def write(folder, name, refreshes=12, lead_in=None, locked=True, foreign=0, change=None, fault=None, template=TEMPLATE, log=True):
    if fault is not None and fault not in FAULTS:
        raise SystemExit(f"on_fixture.py knows no fault {fault!r}: one of {FAULTS}")
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w = on.window(name)
    period_ms, loss = float(w["budget_ms"]), float(w["loss_ms"])
    values, meta = on.sequence_values(name), on.sequence_meta(name)     # Step 6.5: every period's loss, by release number
    lead_in = int(w["lead_in"]) if lead_in is None else lead_in
    if template is TEMPLATE:                         # the caller named none: the real window of this budget
        template = template_of(period_ms)
    policy = on.policy(name)
    world = of.World(REPLAY, decision_us=12.0)       # a decision costs the host 12 us
    every = int(w["release"][6:]) if w["release"].startswith("every:") else None
    _, rows, lead, refresh, incomplete, _ = world.run(policy, w["policy"], loss, refreshes=refreshes, lead_in=lead_in, jitter=0.25,
                                                       append=w["append"], append_overhead=float(w["overhead"]),
                                                       release_every=every, refresh_release=w["release"],
                                                       loss_sequence={"values": values, "sha256": meta["sha256"], "name": w["sequence"]})
    if fault == "lead":
        lead = lead[:-1]
    else:
        break_rows(name, rows, refresh, incomplete, fault)
    figures = world.online_figures(rows, refresh, incomplete, world.args, len(policy.plan))
    witness = proof(fault)

    doc = json.load(open(template / "summary_replay.json"))
    env, old = doc["environment"], list(doc["runs"].values())[0]
    made = world.summarize(rows, refresh, period_ms)
    if fault == "layers_summary":       # the summary's total one over what the period rows add up to
        made["layers_completed"] += 1
    run = {**copy.deepcopy(old), **made, "online": figures,
           "lead_in_periods": len(lead),
           "lead_in_figures": {mark: world.distribution(row[mark] for row in lead if row[mark] != "") for mark in world.ns["PERIOD_MARKS"]}}
    if "no_violation_bound" not in made:
        # the template's window (Step 6.1's k4_ref at the window's budget) has no violation and carries the zero's bound; summarize() writes
        # it only for a window without violations, as main() does. Round 1's stub kept it for every window, violations or not
        # (found 2026-12-17 by test_online_glue.py's key comparison on a window with violations; read by no check).
        run.pop("no_violation_bound", None)
    doc["runs"] = {f"P={period_ms:g}": run}
    k = len(policy.plan)
    env.update({"plan": [1], "k": k, "arrive_periods": k, "periods_per_refresh": k, "block_layers": [1] * on.LAYERS,
                "blocks_per_period": 1, "refreshes": refreshes, "lead_in_periods": lead_in, "layers_in_split": on.LAYERS,
                "online": {"policy": w["policy"], "table": str(on.table(w["table"])),
                           "table_sha256": ("0" * 64 if fault == "table" else
                                            on.hashlib.sha256(on.table(w["table"]).read_bytes()).hexdigest()),
                           "period_ms": policy.period, "margin_ms": policy.margin, "deadline_ms": policy.deadline,
                           "expert_margin_ms": policy.expert_margin, "profile": policy.table.get("profile"),
                           "plan": [policy.plan[p] for p in sorted(policy.plan)], "plan_periods": k,
                           "quotas_captured": on.quotas(name), "menu_quotas": policy.menu,
                           "first_tick_loss_ms": 0.0, "tick_losses_ms": {},
                           "loss_sequence": {"name": "seq_L0.txt" if fault == "seq_name" else w["sequence"],
                                             "sha256": "0" * 64 if fault == "seq_sha" else meta["sha256"], "periods": len(values),
                                             "mean_ms": sum(values) / len(values), "max_ms": max(values),
                                             "share_over_zero": sum(v > 0 for v in values) / len(values)},
                           "refresh_release": w["release"], "append": w["append"], "append_overhead_ms": float(w["overhead"])},
                "capture_seconds": 142.6, "memory": {"peak_rss_gib": 9.87, "torch_max_allocated_gib": 8.91, "torch_max_reserved_gib": 9.64},
                "kernels": env["kernels"].split(";")[0] + "; the online scheduler's replay: every sub-block's graphs under each quota of "
                           "--online-quotas beside the unmasked ones; a period runs the edge the policy chose; every graph holds the smid witness"})
    if fault == "policy":
        env["online"]["policy"] = "fixed" if w["policy"] != "fixed" else "layers"
    env["co_run"] = {"mode": "online", "vlm_tpcs": None, "expert_tpcs": None, "quotas": on.quotas(name),   # as main() writes it: a quota a period
                     "launch": env["co_run"]["launch"], "expert_job": env["co_run"]["expert_job"], "proof": witness}
    doc["blocks"] = list(on.BLOCKS)
    doc["fixture"] = f"on_fixture.py from {template.name} and the real loop on a virtual clock: not a measurement"
    for dotted, value in (change or {}).items():
        m3_fixture.set_path(doc, dotted, value)
    (folder / "summary_replay.json").write_text(json.dumps(doc, indent=2) + "\n")
    write_csv(folder / f"periods_P{period_ms:g}.csv", rows)
    write_csv(folder / f"leadin_P{period_ms:g}.csv", lead)
    write_csv(folder / f"refreshes_P{period_ms:g}.csv", refresh)
    if incomplete:
        write_csv(folder / f"incomplete_P{period_ms:g}.csv", incomplete)
    lines = log_lines(w, name, period_ms, len(rows), len(lead), len(refresh), witness["sides"], witness["coverage"], incomplete)
    if log:
        text = "\n".join(m3_fixture.lock_lines(locked) + lines + (m3_fixture.restore_lines() if locked else []))   # a smoke: the board's own limits, read
        folder.with_name(folder.name + ".log").write_text("# command: (the fixture's)\n" + text + "\n")
        samples = "".join(f"21:00:{30 * i % 60:02d} 1300500000 cpu 55000 gpu 48000 tj 54000 cpukhz=2201600/2201600/2201600 emc=3199000000\n"
                          for i in range(1 + int(len(rows) * period_ms / 30000))) if locked else ""
        folder.with_name(folder.name + ".clock").write_text(samples)
        folder.with_name(folder.name + ".foreign").write_text("".join("21:00:00 someone 40 % something\n" for _ in range(foreign)))
    return lines


if __name__ == "__main__":
    a = sys.argv[1:]
    lines = write(a[0], a[1], int(a[2]) if len(a) > 2 else 12, int(a[3]) if len(a) > 3 else None, log=False)
    print("\n".join(lines))
