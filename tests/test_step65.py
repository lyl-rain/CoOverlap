#!/usr/bin/env python3
"""Step 6.5 — the six policies on the batch's decision table and --loss-sequence in the loop as written (pi05/replay_run.py's
online_replay and online_figures, without torch or a board, on tests/online_fake.py's virtual clock), under the real
policy (pi05/online_policy.py on results/20261217-step65-random/table_P180.json).

What is checked:
  - the table file is what on_tables.py compiles from the frozen copies of Codex's scheduler (the three tables recompiled
    here and compared row by row), and the copies are the bytes CODEX.sha256 names; the quota table's and the fixedq
    table's edge sets are inside the menu's: the quota table is the plan's boundaries at quotas 1, 2 and the serial
    side, the fixedq table every edge but quota 1's;
  - the sequences: the four files are what make_sequences.py writes from its seed (their bytes too), every value in its
    range, L3's runs of 2–4 periods at 20 ms after gaps of 2–10;
  - the six policies on a grid of (prefix, d): the admitted original edge is kept; every launch is feasible at its delay
    and leaves a complete path; Fixed and Quota run the plan's edge wherever they run one — the same edge at every
    (prefix, d), Fixed over the limit, Quota forced — and never leave the plan's prefixes; Layers never pauses (its
    forced launches are exactly where Full pauses); Full and Full-Q2 never force an edge nor run the plan over;
    Full-Q2 never launches quota 1; each table's status is exact dispatch's;
  - the loop under the sequences, for every (environment, policy), lead-in 8 and 12 refreshes: every period's recorded
    value is its release number's line (the counted periods numbered from the lead-in's end), waited whole, that
    period's d carrying it; the release clock never moved; each refresh's recorded load is the sum over its periods;
    every period's decision is the policy's at its own recorded (prefix, d); the tool's figures against the batch's
    figures_of on the same rows;
  - the index is the release's, not the refresh's tick: a pause in a refresh's first period leaves the next line to the
    next period; an abandoned refresh's periods take theirs once; a file too short stops the replay;
  - Quota and Fixed run the same edges in the same periods under every sequence; at L0 the six policies run one path;
  - --loss-sequence's reading (loss_sequence, read out of the source).
Usage: test_step65.py <path to replay_run.py> [the batch folder]"""
import argparse
import ast
import collections
import hashlib
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPLAY = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "pi05" / "replay_run.py"
BATCH = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parent / "results" / "20261217-step65-random"
sys.path.insert(0, str(BATCH))
sys.path.insert(0, str(BATCH / "codex"))
sys.path.insert(0, str(HERE))
import online_fake as of                   # noqa: E402  (the virtual clock and the fake replay: tests/online_fake.py)
import on                                   # noqa: E402  (the batch's: its windows, its sequences, its simulation)
import make_sequences                       # noqa: E402
import schedule                             # noqa: E402  (Codex's, frozen)
import on_tables                            # noqa: E402

op = of.op
world = of.World(REPLAY)              # the loop as written, exec'd from the source
checks = 0
TABLE = BATCH / "table_P180.json"


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL after {checks} checks: {what}")


def raises(fn, what, phrase=None):
    try:
        fn()
    except (ValueError, SystemExit) as why:
        ok(phrase is None or phrase in str(why), f"{what} — refused: {str(why)[:110]}")
        return
    ok(False, what + " — not refused")


# ---- the table is the compiled one ---------------------------------------------------------------------------

for line in (BATCH / "codex" / "CODEX.sha256").read_text().splitlines():
    want, name = line.split()
    ok(hashlib.sha256((BATCH / "codex" / name).read_bytes()).hexdigest() == want, f"codex/{name} is the frozen bytes")
table = json.loads(TABLE.read_text())
policy = op.Policy(table)
ok(policy.period == 180 and policy.margin == 3 and policy.deadline == 180 and policy.expert_margin == 0, "P, δ, D, m_E")
ok(len(policy.edges) == 1520 and sum(e.known for e in policy.edges.values()) == 105, "1,520 edges, 105 known")
edges = schedule.load("guard")
ok({e.id for e in edges} == set(policy.edges) and all(
    abs(policy.edges[e.id].joint - e.joint) < 1e-9 and abs(policy.edges[e.id].expert - e.expert) < 1e-9 for e in edges),
   "the file's edges are timing.csv's, with its maxima")
allowed = {name: set(table["allowed"][name]) for name in ("quota", "menu", "fixedq")}
ok(allowed["quota"] == {e.id for e in edges if e.q in (1, 2, 8) and (e.i, e.j) in on_tables.BOUNDARIES}
   and allowed["fixedq"] == {e.id for e in edges if e.q in (2, 8)} and allowed["menu"] == {e.id for e in edges if e.q in (1, 2, 8)}
   and allowed["quota"] < allowed["menu"] and allowed["fixedq"] < allowed["menu"]
   and allowed["menu"] - allowed["fixedq"] == {e.id for e in edges if e.q == 1},
   f"the quota table: the plan's boundaries at quotas 1, 2 and serial ({len(allowed['quota'])} edges); fixedq: every edge but quota 1's "
   f"({len(allowed['fixedq'])}); menu: all of them ({len(allowed['menu'])})")
ok(table["tables"].keys() == {"quota", "menu", "fixedq"} and policy.policies == ("fixed", "quota", "layers", "full", "fixedq"),
   "three tables in the file; fixed, quota, layers, full and fixedq run on it (not dynq: Step 6.5's Full is the menu table with pauses)")
ok(op.TABLE_OF == {"quota": "quota", "layers": "menu", "full": "menu", "fixedq": "fixedq", "dynq": "dynq"} and op.PAUSING == ("full", "fixedq", "dynq")
   and op.APPENDABLE == ("layers", "full", "fixedq", "dynq"), "which table a policy reads, which pause, which take an append")
recompiled = {name: on_tables.decisions.compile_table(180, "guard", 3, None, 0, allowed[name]) for name in allowed}
for name, compiled in recompiled.items():
    rows = table["tables"][name]
    ok(sorted(rows, key=int) == [str(i) for i in range(19)], f"the {name} table has every prefix")
    for prefix, bins in compiled.items():
        mine = rows[str(prefix)]
        ok(len(mine) == len(bins), f"{name} prefix {prefix}: {len(bins)} rows")
        for (limit, status, path), row in zip(bins, mine):
            ok(row[0] == limit and row[1] == status and row[3] == [e.id for e in path] and row[2] == (path[0].id if path else None),
               f"{name} prefix {prefix}: the row is the compiled one")
ok(policy.plan == {0: "0-3/SigLIP+2/2/Fixed", 3: "3-9/6/2/Fixed", 9: "9-15/6/2/Fixed", 15: "15-19/4/2/Fixed"} and policy.menu == [1, 2],
   "the original plan SigLIP+2 | 6 | 6 | 4 at 2/6; the capture menu quotas 1 and 2")
ok(sorted(policy.append_rules) == ["R2", "R3"] and all(len(v) == 18 for v in policy.append_rules.values())
   and policy.append_rules["R2"]["3"][0] == [1, 9.77933333333334], "the append rules R2 and R3 as Step 6.2 compiled them: 18 prefixes each")
ok(on_tables.build() == table, "the file is what on_tables.py builds from the frozen copies")

# ---- the sequences ---------------------------------------------------------------------------------------------

ok({w["sequence"] for w in on.windows()} == {f"seq_{env}.txt" for env in on.ENVIRONMENTS} == {f"seq_{env}.txt" for env in make_sequences.ENVIRONMENTS}
   and all(w["sequence"] == f"seq_{w['env']}.txt" for w in on.windows()), "a sequence file an environment, each window its environment's")
meta = json.loads((BATCH / "on_sequences.json").read_text())


def runs_of(values, wanted):
    """The lengths of the runs of `wanted` in values."""
    out, run = [], 0
    for v in values + [None]:
        if v == wanted:
            run += 1
        elif run:
            out.append(run)
            run = 0
    return out


first_of = {env: next(w["window"] for w in on.windows() if w["env"] == env) for env in on.ENVIRONMENTS}
for env, what in make_sequences.ENVIRONMENTS.items():
    values = on.sequence_values(first_of[env])
    ok(values == make_sequences.make(env) and (BATCH / f"seq_{env}.txt").read_text() == make_sequences.text_of(env, what, values),
       f"{env}: seq_{env}.txt is what make_sequences.py writes from seed {make_sequences.SEED + int(env[1])}, the bytes too")
    ok(meta["files"][f"seq_{env}.txt"] == json.loads(json.dumps(make_sequences.record_of(       # as JSON writes it: the run lengths' keys are text there
        env, what, values, hashlib.sha256((BATCH / f"seq_{env}.txt").read_bytes()).hexdigest()))), f"{env}: on_sequences.json's record is the file's")
    ok(len(values) == make_sequences.LENGTH == 4096, f"{env}: {len(values)} periods")
ok(on.sequence_values(first_of["L0"]) == [0.0] * 4096, "L0: no loss")
ok(all(0 <= v <= 10 for v in on.sequence_values(first_of["L1"])) and 4.9 <= sum(on.sequence_values(first_of["L1"])) / 4096 <= 5.1, "L1: every period 0–10 ms, the mean near 5")
ok(all(0 <= v <= 20 for v in on.sequence_values(first_of["L2"])) and 9.8 <= sum(on.sequence_values(first_of["L2"])) / 4096 <= 10.2, "L2: every period 0–20 ms, the mean near 10")
l3 = on.sequence_values(first_of["L3"])
ok(set(l3) == {0.0, 20.0} and set(runs_of(l3, 20.0)) <= {2, 3, 4} and set(runs_of(l3, 0.0)[:-1]) <= set(range(2, 11)) and runs_of(l3, 0.0)[0] >= 2,
   f"L3: bursts of 2–4 periods at 20 ms after gaps of 2–10 quiet periods ({len(runs_of(l3, 20.0))} bursts, the first gaps {runs_of(l3, 0.0)[:5]})")
print(f"  the table and the sequences: {checks} checks so far")

# ---- the policies on a grid -------------------------------------------------------------------------------------

grid = [0.25 * k for k in range(161)]           # 0 .. 40 ms
TABLE_OF = {**op.TABLE_OF, "fixed": "menu"}     # Fixed reads no table (the plan's edge whatever d): its edge is the menu's, its path the menu's
tally = {n: collections.Counter() for n in policy.policies}
quota_other, forced_where_full_pauses = [], collections.Counter()
for name in policy.policies:
    for prefix in range(19):
        if name in ("fixed", "quota") and prefix not in policy.plan:
            raises(lambda name=name, prefix=prefix: policy.decide(name, prefix, 0.0), f"{name} has no original edge from prefix {prefix}", "no original edge")
            continue
        for d in grid:
            dec = policy.decide(name, prefix, d)
            original = policy.plan.get(prefix)
            if original is not None and policy.admitted(policy.edges[original], d):
                ok(dec["status"] == "RUN" and dec["edge"].id == original and dec["origin"] == "plan", f"{name} {prefix} {d}: the admitted original edge is kept")
            if dec["status"] == "RUN":
                edge = dec["edge"]
                tally[name][dec["origin"]] += 1
                ok(edge.id in allowed[TABLE_OF[name]] and edge.i == prefix, f"{name} {prefix} {d}: the edge is one of the policy's table's, from this prefix")
                if dec["origin"] in ("plan", "replan"):
                    ok(policy.admitted(edge, d) and dec["expert_over"] == dec["joint_over"] == 0, f"{name} {prefix} {d}: an admitted launch, feasible")
                ok(schedule.plan(180, "guard", edge.j, margin=3, allowed=allowed[TABLE_OF[name]]) is not None, f"{name} {prefix} {d}: a complete path remains")
                if name == "fixed":
                    ok(dec["origin"] in ("plan", "plan-over") and edge.id == original, f"fixed {prefix} {d}: the plan's edge whatever d ({dec['origin']})")
                elif name == "quota":
                    ok(edge.id == original and edge.q == 2 and dec["origin"] in ("plan", "forced"), f"quota {prefix} {d}: the plan's edge at quota 2, kept or forced ({dec['origin']})")
                    if dec["origin"] == "forced":
                        quota_other.append((prefix, d))
                elif name == "layers":
                    ok(dec["origin"] in ("plan", "replan", "forced"), f"layers {prefix} {d}: never over the limit")
                else:
                    ok(dec["origin"] in ("plan", "replan"), f"{name} {prefix} {d}: a pausing policy never forces an edge nor runs the plan over")
                    if name == "fixedq":
                        ok(edge.q in (2, 8), f"fixedq {prefix} {d}: never a quota-1 edge ({edge.id})")
            else:
                ok(name in op.PAUSING, f"{name} {prefix} {d}: only a pausing policy pauses ({dec['status']})")
                tally[name][dec["status"]] += 1
                after = schedule.plan(180, "guard", prefix, margin=3, allowed=allowed[TABLE_OF[name]])
                if dec["status"] == "DEFER_ONE_TICK":
                    ok(d > 0 and after is not None, f"{name} {prefix} {d}: a pause leaves a path after it")
                elif dec["status"] == "NO_REFRESH_PATH":
                    ok(after is None, f"{name} {prefix} {d}: no refresh path indeed")
                else:
                    ok(dec["status"] == "EXPERT_AT_RISK", f"{name} {prefix} {d}: a known status")
            if name == "layers" and dec["origin"] == "forced":
                forced_where_full_pauses[policy.decide("full", prefix, d)["status"]] += 1
ok(tally["fixed"] == {"plan": 97, "plan-over": 547} and tally["quota"] == {"plan": 97, "forced": 547} and len(quota_other) == 547,
   f"Fixed and Quota: the plan's edge 97 times admitted, 547 times over the limit — Quota's forced edge is that same edge every time")
ok(all((lambda a, b: (a["status"], a["edge"].id if a["edge"] else None) == (b["status"], b["edge"].id if b["edge"] else None))(
    policy.decide("quota", p, d), policy.decide("fixed", p, d)) for p in policy.plan for d in grid),
   "Quota and Fixed: the same status and the same edge at every (prefix, d) of the plan — the same replay under any sequence")
ok(tally["layers"] == {"plan": 97, "replan": 2043, "forced": 919} and tally["full"] == {"plan": 97, "replan": 2043, "DEFER_ONE_TICK": 747, "EXPERT_AT_RISK": 172}
   and tally["fixedq"] == {"plan": 97, "replan": 1953, "DEFER_ONE_TICK": 837, "EXPERT_AT_RISK": 172}, f"what each policy does on the grid: {dict((n, dict(c)) for n, c in tally.items())}")
ok(forced_where_full_pauses == {"DEFER_ONE_TICK": 747, "EXPERT_AT_RISK": 172}, f"Layers forces an edge exactly where Full pauses ({dict(forced_where_full_pauses)})")
other_edge = collections.Counter()       # the user's rule of 2026-12-16: lookup and dispatch need not be the same edge — the status must agree
for name in ("quota", "menu", "fixedq"):
    for prefix in range(19):
        for d in grid:
            status, edge, _path = policy.lookup(name, prefix, d)
            exact_status, exact = schedule.dispatch(180, "guard", prefix, d, 3, None, 0, allowed[name])
            ok(status == exact_status, f"the {name} table's status at {prefix} {d} is exact dispatch's ({status})")
            if edge is not None and exact is not None and exact.edges and edge.id != exact.edges[0].id:
                other_edge[name] += 1
ok(all(count <= 161 * 19 for count in other_edge.values()), f"where a table's edge is another admitted one than exact dispatch's: {dict(other_edge)}")
raises(lambda: policy.decide("dynq", 0, 0.0), "the dynq policy does not run on this table (no dynq table)")
raises(lambda: policy.decide("fixedq", 0, -1.0), "a negative delay")
raises(lambda: policy.decide("full", 0, float("nan")), "a NaN delay")
ok(policy.decide("full", 19, 0.0)["status"] == "COMPLETE", "the end is complete")
print(f"  the policies on the grid: {checks} checks so far")

# ---- the loop under the sequences --------------------------------------------------------------------------------

P = policy.period
LATER, FIRST = policy.table["overheads"]["later_tick_ms"], policy.table["overheads"]["first_tick_ms"]
LEAD, REFRESHES = 8, 12


def sequence_of(window):
    return {"values": on.sequence_values(window), "sha256": on.sequence_meta(window)["sha256"], "name": on.window(window)["sequence"]}


def run(window, policy_obj=None, **more):
    w = on.window(window)
    return world.run(policy_obj or policy, w["policy"], 0.0, refreshes=more.pop("refreshes", REFRESHES), lead_in=more.pop("lead_in", LEAD), jitter=0.0,
                     append=w["append"], append_overhead=float(w["overhead"]), release_every=None, refresh_release="after",
                     loss_sequence=more.pop("loss_sequence", sequence_of(window)), **more)


def same(a, b, digits=6):
    return a == b or (a is not None and b is not None and abs(a - b) < 10 ** -digits)


print(f"every (environment, policy): {REFRESHES} refreshes after a lead-in of {LEAD} — each period its release number's line; the clock unmoved")
paths = {}
for w in on.windows():
    window, name, append = w["window"], w["policy"], w["append"]
    seq, meta = on.sequence_values(window), on.sequence_meta(window)
    fake, rows, lead, refresh, incomplete, figures = run(window)
    every = [r for r in rows + lead if r["tick"] != ""]
    counted = [r for r in rows if r["refresh"] != ""]
    ok(len(every) == len(rows) + len(lead) and len(refresh) + len(incomplete) == REFRESHES, f"{window}: every period row is a period; {len(refresh)} complete, {len(incomplete)} incomplete refreshes")
    ok(all(r["seq_ms"] == seq[on.index_of(r, LEAD)] for r in every),
       f"{window}: every period's recorded value is its release number's line of {w['sequence']} ({len(counted)} counted periods from line {LEAD}, {len(lead)} lead-in from line 0)")
    ok(all(abs(r["loss_ms"] - r["seq_ms"]) < 2e-6 for r in every),      # the clock's microsecond
       f"{window}: every period waited its line's loss whole")
    ok(all(abs(float(r["release_ms"]) - int(r["period"]) * P) < 1e-9 for r in every), f"{window}: every period's release is period × P — the clock never moved")

    def backlog(group):     # what each period of a list inherits from the one before it (the lead-in's and the counted rows' clocks start apart)
        out = {id(group[0]): 0.0} if group else {}
        for a, b in zip(group, group[1:]):
            out[id(b)] = max(0.0, float(a["release_ms"]) + float(a["period_response_wall_ms"]) - float(b["release_ms"]))
        return out
    lead_rows, counted_rows = [r for r in lead if r["tick"] != ""], [r for r in rows if r["tick"] != ""]
    inherited = {**backlog(lead_rows), **backlog(counted_rows)}
    if lead_rows and counted_rows:     # the first counted period inherits the lead-in's last period's overrun (the counted clock starts LEAD periods in)
        inherited[id(counted_rows[0])] = max(0.0, float(lead_rows[-1]["release_ms"]) + float(lead_rows[-1]["period_response_wall_ms"]) - LEAD * P)
    ok(all(abs(float(r["d_ms"]) - inherited[id(r)] - float(r["seq_ms"])) < 5e-3 for r in every),      # within the clock's microsecond
       f"{window}: every period's d is its line's loss plus what the period before left it — the loss is seen in full, and once")
    ok(all(abs(float(r["wake_late_ms"]) - float(r["d_ms"]) - (FIRST if r["tick"] == 1 else LATER)) < 5e-3 for r in every),
       f"{window}: the launch is d plus the release's own overhead late (the first period's: its snapshot's)")
    ok([on.index_of(r, LEAD) for r in rows] == sorted(on.index_of(r, LEAD) for r in rows) and [on.index_of(r, LEAD) for r in lead] == sorted(on.index_of(r, LEAD) for r in lead),
       f"{window}: the release numbers run in order")
    # every period's decision is the policy's at its own recorded (prefix, d)
    off = [(r["period"], r["status"], r["edge"], r["origin"]) for r in every
           if (lambda dec: (r["status"], r["edge"], r["origin"]) != (dec["status"], dec["edge"].id if dec["edge"] else "", dec["origin"]))(policy.decide(name, int(r["prefix"]), float(r["d_ms"])))]
    ok(not off, f"{window}: every period ran what the policy decides at that period's own (prefix, d) ({off[:2]})")
    ok(all(abs(float(f["seq_loss_ms"]) - sum(r["seq_ms"] for r in counted if r["refresh"] == f["refresh"])) < 1e-6 for f in refresh)
       and all(abs(float(f["seq_loss_ms"]) - sum(r["seq_ms"] for r in incomplete if r["refresh"] == f["refresh"])) < 1e-6 for f in incomplete),
       f"{window}: each refresh's recorded load is the sum over its periods")
    # the figures: the sequence's record, the distributions over the periods and the refreshes; against the batch's figures_of
    ok(figures["loss_sequence"] == {"name": w["sequence"], "sha256": meta["sha256"], "periods": len(seq)} and figures["tick_losses_ms"] == {}
       and figures["tick_loss_injections"] == 0 and figures["first_tick_loss_ms"] == 0.0, f"{window}: the figures record the sequence file, and nothing else as a loss")
    ok(figures["seq_ms"]["n"] == figures["seq_taken_ms"]["n"] == len(rows) and figures["seq_loss_ms"]["n"] == len(refresh)
       and same(figures["seq_ms"]["max"], max(r["seq_ms"] for r in rows)) and same(figures["seq_taken_ms"]["max"], max(r["loss_ms"] for r in rows))
       and same(figures["seq_loss_ms"]["max"], max(float(f["seq_loss_ms"]) for f in refresh)), f"{window}: the sequence's figures count every counted period and every completed refresh")
    mine = on.figures_of(rows, refresh, incomplete)
    ok(mine["k"] == {str(k): n for k, n in figures["k_histogram"].items()} and mine["appended_layers"] == figures["appended_layers"]
       and mine["pauses"] == figures["pauses"] and mine["refreshes_started"] == figures["refreshes_started"] and mine["refreshes_completed"] == figures["refreshes_completed"]
       and same(mine["completion_rate"], 100 * figures["completion_rate"]) and same(mine["kv_ready_ms"]["median"], figures["kv_ready_ms"]["median"])
       and same(mine["t_action_ms"]["median"], figures["t_action_ms"]["median"]),
       f"{window}: the batch's figures_of and the tool's on the same rows (k {mine['k']}, KV ready {mine['kv_ready_ms']['median']:.2f})")
    ok(same(mine["periods"]["expert_rate"], 100 * figures["periods"]["expert_violations"] / figures["periods"]["n"])
       and same(mine["periods"]["joint_rate"], 100 * figures["periods"]["joint_violations"] / figures["periods"]["n"])
       and same(mine["first_tick"]["expert_rate"], 100 * figures["first_tick"]["expert_violations"] / figures["first_tick"]["n"]),
       f"{window}: the violation rates agree (Expert {mine['periods']['expert_rate']:.1f} %, joint {mine['periods']['joint_rate']:.1f} %)")
    # what each policy may run, whatever the sequence
    sides = sorted({int(r["vlm_tpcs"]) for r in counted if r["status"] == "RUN"})
    origins = sorted({r["origin"] for r in counted if r["origin"]})
    pauses = sum(int(r["pause"]) for r in counted)
    ok(all(r["status"] == "RUN" and r["execution"] == "co-run" and r["vlm_tpcs"] == 2 and r["expert_tpcs"] == 6 and r["edge"] == policy.plan[int(r["prefix"])]
           for r in counted) if name == "fixed" else True, f"{window}: Fixed runs the plan's edge every period at 2/6 ({origins})")
    ok(all(r["edge"] == policy.plan[int(r["prefix"])] and r["vlm_tpcs"] == 2 for r in counted) if name == "quota" else True, f"{window}: Quota runs the plan's edges at 2/6 ({origins})")
    ok(pauses == 0 if name in ("quota", "layers") else True, f"{window}: a policy without a pause never pauses ({pauses})")
    ok("forced" not in origins if name in ("full", "fixedq") else True, f"{window}: a pausing policy never forces an edge ({origins})")
    ok("plan-over" not in origins if name != "fixed" else True, f"{window}: no policy but Fixed runs the plan over ({origins})")
    ok(set(sides) <= ({2, 8} if name in ("fixed", "quota", "fixedq") else {1, 2, 8}), f"{window}: the VLM TPCs the periods ran {sides}")
    ok(all(sum(int(x["layers"]) for x in counted if x["refresh"] == f["refresh"]) == 18 for f in refresh), f"{window}: every complete refresh 18 layers")
    paths[window] = [(r["status"], r["edge"]) for r in every]
for env in on.ENVIRONMENTS:
    ok(paths[f"s65-{env}-Fixed-r1"] == paths[f"s65-{env}-Quota-r1"], f"{env}: Quota and Fixed run the same edges in the same periods")
ok(all(paths[f"s65-L0-{tag}-r1"] == paths["s65-L0-Fixed-r1"] for tag in on.TAGS.values()), "L0: the six policies run one path, the plan's")
ok(all(sum(int(r["appended"] != "") for r in [x for x in run(f"s65-L0-{tag}-r1")[1]]) == 0 for tag in ("FullRet", "Full", "FullQ2")), "L0: no layer is appended")
print(f"  the loop under the sequences: {checks} checks so far")

print("the index is the release's, not the refresh's tick: a pause in a refresh's first period; an abandoned refresh; a file too short")


class Stub:
    """The policy with one decision replaced (what it decides there is given)."""

    def __init__(self, inner, instead):
        self.inner, self.instead = inner, instead

    def decide(self, name, prefix, d):
        own = self.instead(name, prefix, d)
        return own if own is not None else self.inner.decide(name, prefix, d)

    def __getattr__(self, item):
        return getattr(self.inner, item)


L1 = on.sequence_values("s65-L1-Full-r1")
seen = {"deferred": False}


def defer_first(name, prefix, d):
    if prefix == 0 and not seen["deferred"]:
        seen["deferred"] = True
        return {"status": "DEFER_ONE_TICK", "edge": None, "origin": "DEFER_ONE_TICK", "delay": d, "expert_over": 0.0, "joint_over": 0.0, "table_status": "DEFER_ONE_TICK"}
    return None


fake, rows, lead, refresh, incomplete, figures = run("s65-L1-Full-r1", Stub(policy, defer_first), lead_in=0)
first = [r for r in rows if str(r["refresh"]) == "0"]          # the rows name their refresh as text
ok(first[0]["status"] == "DEFER_ONE_TICK" and first[0]["tick"] == 1 and first[0]["seq_ms"] == L1[0] and first[1]["tick"] == 2 and first[1]["seq_ms"] == L1[1]
   and [r["seq_ms"] for r in first] == L1[:len(first)] and abs(refresh[0]["seq_loss_ms"] - sum(r["seq_ms"] for r in first)) < 1e-9
   and int(refresh[0]["pauses"]) >= 1,
   f"a pause in a refresh's first period: that period takes line 0, the next release is the refresh's second period and takes line 1, whatever it decides there "
       f"({[(r['period'], r['tick'], r['status'], r['seq_ms']) for r in first[:4]]})")
ok(figures["seq_loss_ms"]["n"] == REFRESHES, "every refresh's record counts its own periods' lines, the paused one included")
seen["abandoned"] = False


def abandon_once(name, prefix, d):
    if prefix == 3 and d > 0 and not seen["abandoned"]:
        seen["abandoned"] = True
        return {"status": "NO_REFRESH_PATH", "edge": None, "origin": "NO_REFRESH_PATH", "delay": d, "expert_over": 0.0, "joint_over": 0.0, "table_status": "NO_REFRESH_PATH"}
    return None


fake, rows, lead, refresh, incomplete, figures = run("s65-L1-Layers-r1", Stub(policy, abandon_once), lead_in=0)
gone = [r for r in rows if str(r["refresh"]) == str(incomplete[0]["refresh"])]
after = [r for r in rows if str(r["refresh"]) == str(int(incomplete[0]["refresh"]) + 1)]
ok(len(incomplete) == 1 and gone and gone[-1]["status"] == "NO_REFRESH_PATH" and abs(incomplete[0]["seq_loss_ms"] - sum(r["seq_ms"] for r in gone)) < 1e-9
   and all(r["seq_ms"] == on.sequence_values("s65-L1-Layers-r1")[r["period"]] for r in gone)
   and after and after[0]["period"] == gone[-1]["period"] + 1 and after[0]["tick"] == 1,
   f"an abandoned refresh: its periods take their lines once each, its record their sum; the next refresh starts at the next release ({len(gone)} periods)")
short = {"values": L1[:LEAD + 20], "sha256": "0" * 64, "name": "short.txt"}
raises(lambda: run("s65-L1-Fixed-r1", loss_sequence=short), "a sequence file too short for the refreshes asked", "too short")
raises(lambda: run("s65-L1-Full-r1", loss_sequence=short, refreshes=5), "a file that covers the fewest periods but not the pauses: stops where it runs out", "too short")

# ---- --loss-sequence's reading -----------------------------------------------------------------------------------

source = REPLAY.read_text()
part = [ast.get_source_segment(source, n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "loss_sequence"]
ns = {"argparse": argparse, "pathlib": pathlib, "hashlib": hashlib}
exec("\n\n".join(part), ns)
loss_sequence = ns["loss_sequence"]
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    (tmp / "a.txt").write_text("# a comment\n0\n5.5\n\n 20 \n7 # after a number\n")
    got = loss_sequence(tmp / "a.txt")
    ok(got == {"values": [0.0, 5.5, 20.0, 7.0], "sha256": hashlib.sha256((tmp / "a.txt").read_bytes()).hexdigest(), "name": "a.txt"},
       f"--loss-sequence read: one number a line, comments and blank lines ignored ({got['values']})")
    ok(loss_sequence(on.table("seq_L1.txt"))["values"] == L1, "the batch's file as the tool reads it is on.sequence_values'")
    for bad in ("abc", "-1", "nan", "inf", "1e400", "5 ms", "5,5"):
        (tmp / "b.txt").write_text(f"0\n{bad}\n")
        raises(lambda bad=bad: loss_sequence(tmp / "b.txt"), f"--loss-sequence line {bad!r} refused", "one non-negative number")
    (tmp / "c.txt").write_text("# nothing\n\n")
    raises(lambda: loss_sequence(tmp / "c.txt"), "an empty sequence refused", "has no period")
    raises(lambda: loss_sequence(tmp / "nowhere.txt"), "a missing file refused", "cannot be read")
print(f"test_step65.py: {checks} checks, pass")
