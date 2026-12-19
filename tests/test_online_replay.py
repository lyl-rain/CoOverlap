#!/usr/bin/env python3
"""online_replay and online_figures of pi05/replay_run.py — the online loop as written, without torch or a board — on
a virtual clock (tests/online_fake.py: the fake replay's period times are the frozen table's own, and it charges the
modelled release overhead of a period so that the loop's d is what the deterministic simulation of on_tables.py
assumes — X plus the backlog on a first period, the backlog on a later one), under the real policy
(pi05/online_policy.py on the batch's draft table).

What is checked, for every policy and every X of the first round:
  - the periods of the last refresh: the same statuses and edges, one by one, as on_tables.simulate predicts on the
    frozen times; the same k, Expert and joint violations, KV ready time and first action on the new KV;
  - the release rule (--refresh-release after): a refresh starts in the period after the one before it ended;
  - the loss is taken once per refresh, in its first period, after the snapshot, whatever the policy then decides
    (a pause brings no second one); the recorded loss is X; d at the decision and the decision's own time recorded;
  - the rows: the first reader on a new version launches at k*P after the refresh's release, its action's time is
    k*P + that period's Expert response; the observation's age at each release; every refresh 18 layers;
Then the other paths: the fixed arrival with superseded refreshes; a refresh abandoned by the policy; a policy that
never ends a refresh; the append (Step 6.3) inside a period's marks; and the figures' counts against the rows.
Usage: test_online_replay.py <path to replay_run.py> [the batch folder]"""
import json
import pathlib
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
BATCH = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "results" / "20261216-step62-online"
sys.path.insert(0, str(BATCH))
sys.path.insert(0, str(HERE))
import online_fake as of                   # noqa: E402  (the virtual clock and the fake replay: tests/online_fake.py)
import on_tables                           # noqa: E402

op = of.op
world = of.World(sys.argv[1])              # the loop as written, exec'd from the source
MAIN = world.MAIN
checks = 0


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL after {checks} checks: {what}")


POLICY = of.load_policy(BATCH / "online_table_draft.json")
FIRST, LATER = POLICY.table["overheads"]["first_tick_ms"], POLICY.table["overheads"]["later_tick_ms"]


def run(policy_obj, name, loss, **more):
    """One replay on the virtual clock: (the fake, the counted rows, the lead-in's rows, the refreshes, the
    incomplete ones, the figures); every version-pool state of the fake is a check."""
    return world.run(policy_obj, name, loss, note=ok, **more)


print("every policy, every X of the first round: the last refresh against the deterministic simulation")
P = POLICY.period
for loss in on_tables.LOSSES:
    for name in POLICY.policies:                    # the policies this table file carries (Step 6.2's four)
        fake, rows, lead_in, refreshes, incomplete, figures = run(POLICY, name, loss)
        sim = on_tables.simulate(POLICY, name, float(loss))
        last = [r for r in rows if r["refresh"] == 2]
        ok([(r["status"], r["edge"] or None) for r in last] == [(p["status"], p["edge"]) for p in sim["periods"]],
           f"{name} X={loss}: statuses and edges {[(r['status'], r['edge']) for r in last]} against the simulation "
           f"{[(p['status'], p['edge']) for p in sim['periods']]}")
        ok(refreshes[-1]["k"] == sim["k"] and refreshes[-1]["pauses"] == sim["pauses"]
           and sum(not r["expert_on_time"] for r in last) == sim["expert_late"]
           and sum(not r["on_time"] for r in last) == sim["joint_late"]
           and (not last[0]["expert_on_time"]) == bool(sim["first_expert_late"]),
           f"{name} X={loss}: k {refreshes[-1]['k']}, {sim['pauses']} pause(s), Expert {sim['expert_late']} / joint {sim['joint_late']} violations")
        ok(abs(refreshes[-1]["t_publish_ms"] - sim["kv_ready_ms"]) < 5e-3,  # the simulation prints to 10 us
           f"{name} X={loss}: KV ready {refreshes[-1]['t_publish_ms']:.2f} (simulation {sim['kv_ready_ms']:.2f})")
        ok(not incomplete and len(refreshes) == 3 and len(last) == sim["k"] and not fake.discards[1:],
           f"{name} X={loss}: three complete refreshes, none unfinished")
        # the release rule: the period after the one before ended
        ok(all(b["release_period"] == a["ready_period"] + 1 for a, b in zip(refreshes, refreshes[1:])),
           f"{name} X={loss}: each refresh starts in the period after the one before it ended")
        # the loss: once per refresh, in its first period, after the snapshot
        for index, record in enumerate(refreshes):
            mine = [r for r in rows if r["refresh"] == index]
            ok([r["tick"] for r in mine if r["loss_ms"] != ""] == [1] and abs(mine[0]["loss_ms"] - loss) < 1e-9
               and abs(mine[0]["snapshot_ms"] - FIRST) < 2e-6 and mine[0]["loss_ms"] >= 0,
               f"{name} X={loss}, refresh {index}: the loss taken once, in the first period, {mine[0]['loss_ms']} ms after the snapshot")
            ok([r["tick"] for r in mine] == list(range(1, len(mine) + 1)) and record["loss_ms"] == loss,
               f"{name} X={loss}, refresh {index}: ticks 1..{len(mine)}, the refresh's loss {record['loss_ms']}")
            ok(sum(int(r["layers"]) for r in mine) == 18 and all(r["decision_ms"] != "" and r["decision_ms"] >= 0 for r in mine),
               f"{name} X={loss}, refresh {index}: 18 layers, every period's decision timed")
        # the chain: the first reader on the new version, its action, the observation's age
        for record in refreshes[:-1]:
            after = next(r for r in rows if r["period"] == record["ready_period"] + 1)   # the first reader's period
            ok(abs(record["t_consume_ms"] - (record["k"] * P + after["wake_late_ms"] - record["t_publish_ms"])) < 1e-6
               and record["first_action_period"] == record["release_period"] + record["k"]
               and abs(record["first_action_expert_response_ms"] - after["expert_response_ms"]) < 1e-6,
               f"{name} X={loss}: the first reader on the new version launches at k*P after the release ({record['t_consume_ms']:.2f} ms after the publish)")
        ok(abs(refreshes[1]["t_action_ms"] - sim["first_action_ms"]) < 5e-3,
           f"{name} X={loss}: the first action on the new KV {refreshes[1]['t_action_ms']:.2f} ms (simulation {sim['first_action_ms']:.2f})")
        ok(all(abs(r["obs_age_ms"] - (r["period"] - refreshes[r["reader_refresh"]]["release_period"]) * P) < 1e-6
               for r in rows if isinstance(r["reader_refresh"], int)),
           f"{name} X={loss}: the observation's age at the release is the age of the refresh that built the version read")
        ok(figures["first_tick"]["expert_violations"] == sum(not r["expert_on_time"] for r in rows if r["tick"] == 1)
           and figures["periods"]["expert_violations"] == sum(not r["expert_on_time"] for r in rows)
           and figures["refreshes_completed"] == 3 and figures["completion_rate"] == 1.0,
           f"{name} X={loss}: the figures count what the rows say")
        ok(refreshes[-1]["within_plan"] == (sim["k"] <= 4) and figures["k_histogram"].get(refreshes[-1]["k"], 0) >= 1,
           f"{name} X={loss}: within the plan's periods {refreshes[-1]['within_plan']} (k = {refreshes[-1]['k']})")
print(f"  {checks} checks so far")

print("what each policy does at each X, as the expectations say (the last refresh's first period)")
for loss, name, status, edge, origin in (
        (0, "fixed", "RUN", "0-3/SigLIP+2/2/Fixed", "plan"), (5, "fixed", "RUN", "0-3/SigLIP+2/2/Fixed", "plan-over"),
        (10, "quota", "RUN", "0-3/SigLIP+2/2/Fixed", "forced"), (2, "layers", "RUN", "0-2/SigLIP+1/2/Fixed", "replan"),
        (5, "layers", "RUN", "0-2/SigLIP+1/2/Fixed", "replan"), (10, "layers", "RUN", "0-1/SigLIP/2/Fixed", "forced"),
        (10, "full", "DEFER_ONE_TICK", "", "DEFER_ONE_TICK"), (20, "full", "DEFER_ONE_TICK", "", "DEFER_ONE_TICK")):
    fake, rows, lead_in, refreshes, incomplete, figures = run(POLICY, name, loss)
    first = [r for r in rows if r["refresh"] == 2][0]
    ok((first["status"], first["edge"], first["origin"]) == (status, edge, origin),
       f"{name} X={loss}: the first period {first['status']} {first['edge']} ({first['origin']})")
    if status != "RUN":
        ok(first["blocks"] == "" and first["pause"] == 1 and first["layers"] == 0 and first["execution"] == "serial"
           and int(first["expert_tpcs"]) == 8 and first["loss_ms"] == loss and [r["loss_ms"] for r in rows if r["refresh"] == 2][1] == "",
           f"{name} X={loss}: a pause is the Expert job alone on all TPCs; no second loss in that refresh")
        ok(figures["pauses"] == {"DEFER_ONE_TICK": 3} and figures["refreshes_with_a_pause"] == 3 and figures["within_plan"] == 0,
           f"{name} X={loss}: the figures' pauses and the plan's periods")
    ok(all(r["appended"] == "" for r in rows) and figures["appended_layers"] == 0, f"{name} X={loss}: no append without --append")
    ok(figures["decision_ms"]["n"] == len(rows) and figures["kv_ready_ms"]["n"] == 3 and figures["t_action_ms"]["n"] == 2,
       f"{name} X={loss}: decision times, KV ready times and first actions counted (the last refresh's action is never launched)")

print("the fixed arrival (--refresh-release every:4) with a refresh of five periods: each one is superseded")
fake, rows, lead_in, refreshes, incomplete, figures = run(POLICY, "full", 10, release_every=4, refresh_release="every:4")
ok([r["status"] for r in incomplete] == ["superseded"] * 3 and [r["k"] for r in incomplete] == [4, 4, 4] and not refreshes
   and len(fake.discards) == 3 + 1, f"three superseded refreshes of 4 periods each (plus the lead-in's), none completed: {incomplete}")
ok(figures["completion_rate"] == 0 and figures["incomplete"] == {"superseded": 3} and figures["refreshes_started"] == 3
   and figures["within_plan_rate"] is None, "the figures of a run without a completed refresh")
ok([r["release_period"] for r in incomplete] == [0, 4, 8], "released every four periods whatever was in progress")
fake, rows, lead_in, refreshes, incomplete, figures = run(POLICY, "fixed", 0, release_every=4, refresh_release="every:4")
ok(not incomplete and len(refreshes) == 3 and [r["release_period"] for r in refreshes] == [0, 4, 8]
   and all(r["k"] == 4 for r in refreshes), "every:4 with a refresh of four periods: nothing to supersede")


class Stub:
    """The frozen policy with one prefix's decision replaced (what it decides there is given)."""

    def __init__(self, inner, instead):
        self.inner, self.instead = inner, instead     # instead(prefix, d) -> the decision, or None for the inner's own
        self.table, self.period, self.plan, self.plan_quotas, self.edges = inner.table, inner.period, inner.plan, inner.plan_quotas, inner.edges
        self.append_rules = inner.append_rules

    def decide(self, name, prefix, d):
        own = self.instead(prefix, d)
        return own if own is not None else self.inner.decide(name, prefix, d)

    def solo(self, prefix):
        return self.inner.solo(prefix)

    def append(self, mode, prefix, elapsed, overhead):
        return self.inner.append(mode, prefix, elapsed, overhead)


print("a refresh the policy abandons (NO_REFRESH_PATH): unpublished, discarded, the next one in the next period")
def abandon_after_a_loss(prefix, d):
    return None if d <= 8 else {"status": "NO_REFRESH_PATH", "edge": None, "origin": "NO_REFRESH_PATH", "delay": d}
stub = Stub(POLICY, abandon_after_a_loss)
fake, rows, lead_in, refreshes, incomplete, figures = run(stub, "full", 10)
ok([r["status"] for r in incomplete] == ["abandoned"] * 3 and [r["k"] for r in incomplete] == [1, 1, 1] and not refreshes
   and [r["status"] for r in rows] == ["NO_REFRESH_PATH"] * 3 and [r["release_period"] for r in incomplete] == [0, 1, 2],
   f"each refresh is abandoned in its first period, the next starts in the next period: {incomplete}")
ok(figures["incomplete"] == {"abandoned": 3} and figures["pauses"] == {"NO_REFRESH_PATH": 3} and not fake.publishes
   and fake.lifecycle["published"] == 0,
   "the abandoned ones are counted apart; nothing published but the warm-up's version")

print("a policy that never ends a refresh: the loop does not run for good")
stub = Stub(POLICY, lambda prefix, d: {"status": "DEFER_ONE_TICK", "edge": None, "origin": "DEFER_ONE_TICK", "delay": d})
fake, rows, lead_in, refreshes, incomplete, figures = run(stub, "full", 0)
ok([r["status"] for r in incomplete] == ["stuck"] * 3 and [r["k"] for r in incomplete] == [15, 15, 15]
   and [r["release_period"] for r in incomplete] == [0, 15, 30],
   "a refresh past 3k + 2 periods is given up as stuck (its 15th), the next one in the next period")

print("the append (Step 6.3) at P = 190 ms on the same tables: inside the period's marks")
table = json.loads((BATCH / "online_table_draft.json").read_text())
table["period_ms"] = table["deadline_ms"] = 190.0
WIDER = op.Policy(table)
fake, rows, lead_in, refreshes, incomplete, figures = run(WIDER, "layers", 0, append="R2")
first = [r for r in rows if r["refresh"] == 2][0]
ok(first["appended"] == "pg2" and first["blocks"] == "siglip+pg0+pg1" and int(first["layers"]) == 3 and first["n_blocks"] == 3
   and first["restricted"] == "1110" and first["origin"] == "plan",
   f"the first period: SigLIP+2 beside the job, then one full-GPU layer appended ({first['appended']}), 3 layers in all")
sim_edge = POLICY.edges["0-3/SigLIP+2/2/Fixed"]
ok(abs(first[MAIN] - (sim_edge.joint + POLICY.edges["3-4/1/8/Serial"].tail)) < 0.01,
   f"the appended layer is in the period's response: {first[MAIN]:.2f} = J {sim_edge.joint:.2f} + the tail {POLICY.edges['3-4/1/8/Serial'].tail:.2f}")
ok(refreshes[-1]["appended_layers"] == sum(len(r["appended"].split("+")) for r in rows if r["refresh"] == 2 and r["appended"])
   and figures["appended_layers"] == sum(r["appended_layers"] for r in refreshes),
   f"the refresh and the figures count the appended layers ({refreshes[-1]['appended_layers']})")
ok(all(sum(int(r["layers"]) for r in rows if r["refresh"] == i) == 18 for i in range(3)) and not incomplete, "every refresh still 18 layers, completed")
last = [r for r in rows if r["refresh"] == 2][-1]
ok(last["appended"] == "" and abs(refreshes[-1]["t_publish_ms"] - ((last["period"] - refreshes[-1]["release_period"]) * 190
   + last["d_ms"] + WIDER.edges[last["edge"]].publish)) < 1e-6,
   "a last period without an append: the KV's completion event is its last sub-block's, as in the static replay")
fake, rows, lead_in, refreshes, incomplete, figures = run(WIDER, "layers", 0, append="R3")
ok(all(r["appended"] == "" for r in rows) and not incomplete and [r["k"] for r in refreshes] == [4, 4, 4]
   and figures["appended_layers"] == 0 and set(figures["origins"]) == {"plan"},
   f"R3 at 190 ms: no count that shortens the rest fits behind the plan's periods — nothing appended, the plan's four "
   f"periods ({figures['origins']})")

print("an append that finishes the refresh: the KV's completion event is behind it")
short = WIDER.edges["16-18/2/2/Fixed"]
stub = Stub(WIDER, lambda prefix, d: WIDER._run(short, "replan", d, "stub") if prefix == 16 else None)
fake, rows, lead_in, refreshes, incomplete, figures = run(stub, "layers", 0, append="R2")
last = [r for r in rows if r["refresh"] == 2][-1]
ok(last["edge"] == short.id and last["appended"] == "pg17" and int(last["layers"]) == 3 and last[MAIN] > short.joint + 5
   and refreshes[-1]["k"] == 4 and refreshes[-1]["layers"] == 18 and not incomplete,
   f"the last period runs two layers beside the job and appends the last ({last[MAIN]:.2f} ms: J {short.joint:.2f} + the tail)")
ok(abs(refreshes[-1]["t_publish_ms"] - ((last["period"] - refreshes[-1]["release_period"]) * 190 + last[MAIN])) < 1e-6
   and abs(refreshes[-1]["ready_ms"] - ((last["period"] - refreshes[-1]["release_period"]) * 190 + last["d_ms"] + last[MAIN])) < 1e-6,
   "the publish is stamped after the appended layer, and the refresh's ready time has the period's whole response")
ok(refreshes[-1]["appended_layers"] == 4 and figures["appended_layers"] == sum(r["appended_layers"] for r in refreshes),
   "the appended layers of the refresh are counted, the finishing one included")

print(f"test_online_replay.py: {checks} checks pass")
