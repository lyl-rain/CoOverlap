#!/usr/bin/env python3
"""OnlineReplay of pi05/replay_run.py — period, period_as, the append and the proof, as written, without torch or a
board, on a fake GPU of test_replay_corun.py's kind: streams whose work runs side by side on a virtual clock, events
the host sees completed once the clock has passed them, and graph replays that write the SMs they ran on into their
witness buffers. The split is single layers (SigLIP and 18 PaliGemma layers), the graphs of every sub-block under two
quotas beside the unmasked ones, two life-cycle versions.

What is checked. The warm-up's period runs under the original plan's quota. A period's work as decided between the
periods runs under the side it names: every sub-block as the graph of that quota, the Expert job as that side's job
graph of the reader's version, or the Expert job alone on all TPCs, or the serial side's job-then-sub-blocks; an
uncaptured quota is refused. The append: decided once both sides are done, with the time used since the release; the
appended sub-blocks run on all TPCs on the VLM stream after the join, and the period's end event, its VLM-done event,
its publish stamp and its done time are taken again behind them; nothing appended when the callable says 0, at the
end of the refresh, or on the serial side. The side is restored after every period. The proof: per quota one witness
period with every sub-block under the partition, per version as the builder — the coverage is counted — and a masked
graph that ran elsewhere is named.

Usage: test_online_corun.py <path to replay_run.py>"""
import ast
import collections
import contextlib
import sys
import textwrap
import types

source = open(sys.argv[1]).read()
tree = ast.parse(source)


import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import online_gpu_fake as gpu         # noqa: E402  (the fake GPU and its harness: Stream, Event, Graph, Blocks, make)

source = open(sys.argv[1]).read()
gpu.classes_from(source)
from online_gpu_fake import *          # noqa: E402,F401,F403,E303  (now Replay / OnlineReplay are the real classes on the fake)


failed = 0


def check(condition, message):
    global failed
    print(("  ok   " if condition else "  FAIL ") + message)
    failed += not condition


def as_run(r):
    return (r.mode, r.quota, r.expert_key, r.job is r.as_run[3], r.jobs is r.as_run[4], r.vlm_sms, r.expert_sms) == \
        ("online", None, None, True, True, [], [])


print("the warm-up's period: under the original plan's quota; the Expert job alone without sub-blocks")
r = make()
m = r.period(["siglip"])
check(m["plan_entry"] == ("co-run", 2, 6) and r.versions[1].calls == [("siglip", ("siglip", 2))] and m["restricted"] == "1"
      and m["appended"] == [] and m["reader_version"] == 0 and m["build_version"] == 1 and m["xt_ok"] is True and as_run(r),
      "period(['siglip']): the graph of quota 2 beside the job of that side (version 0's), the side restored")
m = r.period([])
check(m["plan_entry"] == ("serial", 8, 8) and m["restricted"] == "" and r.versions[1].calls == [("siglip", ("siglip", 2))]
      and m["start"].elapsed_time(m["expert_done"]) == 139.0 and as_run(r),
      "period([]): the Expert job alone on all TPCs, the job of all TPCs")
r = make(home=3)
try:
    r.period(["siglip"])
    check(False, "a home quota without captured graphs is refused")
except SystemExit:
    check(True, "a home quota without captured graphs is refused")

print("a period's work as decided between the periods (period_as)")
r = make()
m = r.period_as(["pg0", "pg1", "pg2"], "co-run", 2)
check(m["plan_entry"] == ("co-run", 2, 6) and r.versions[1].calls == [("pg0", ("pg0", 2)), ("pg1", ("pg1", 2)), ("pg2", ("pg2", 2))]
      and m["restricted"] == "111" and m["layers"] == 3 and m["appended"] == [] and m["both_done_ms"] is None
      and m["publish_ns"] == m["marks"][-1][2].at and m["end"].at == 170_000_000 and as_run(r),
      "co-run at quota 2: every sub-block as the graph of that quota, the job of that side; nothing appended; restored")
m = r.period_as(["pg3", "pg4"], "co-run", 1)
check(m["plan_entry"] == ("co-run", 1, 7) and r.versions[1].calls[-2:] == [("pg3", ("pg3", 1)), ("pg4", ("pg4", 1))]
      and m["start"].elapsed_time(m["expert_done"]) == 156.0 and as_run(r),
      "co-run at quota 1: the graphs of quota 1, the job of 7 TPCs")
m = r.period_as([], "serial", 8)
check(m["plan_entry"] == ("serial", 8, 8) and m["restricted"] == "" and len(r.versions[1].calls) == 5
      and m["start"].elapsed_time(m["expert_done"]) == 139.0 and m["publish_ns"] is None and as_run(r),
      "a pause: the Expert job alone on all TPCs (the serial side), no sub-block, no publish stamp")
m = r.period_as(["pg5"], "serial", 8)
check(m["plan_entry"] == ("serial", 8, 8) and m["restricted"] == "0" and r.versions[1].calls[-1] == ("pg5", None)
      and m["start"].elapsed_time(m["expert_done"]) == 139.0 and m["start"].elapsed_time(m["end"]) == 148.8
      and m["publish_ns"] - m["launch"] == 148_800_000 and m["appended"] == [] and as_run(r),
      "a serial edge: the job of all TPCs first, then the sub-blocks on all TPCs, restricted 0")
try:
    r.period_as(["pg5"], "co-run", 3)
    check(False, "an uncaptured quota is refused")
except SystemExit:
    check(True, "an uncaptured quota is refused")

print("the append (Step 6.3): decided once both sides are done, with the time used since the release; the appended")
print("sub-blocks run on all TPCs after the join, and the period's marks are taken again behind them")
r = make()
seen = {}
m = r.period_as(["pg0", "pg1", "pg2"], "co-run", 2, append=lambda at, elapsed: seen.update(at=at, elapsed=elapsed) or 2,
                release_ns=0, prefix_after=4)
check(seen == {"at": 4, "elapsed": 170.0}, "the callable sees the prefix after the edge and 170 ms used: the job's end and the join")
check(r.versions[1].calls == [("pg0", ("pg0", 2)), ("pg1", ("pg1", 2)), ("pg2", ("pg2", 2)), ("pg3", None), ("pg4", None)]
      and m["appended"] == ["pg3", "pg4"] and [name for name, _, _ in m["marks"]] == ["pg0", "pg1", "pg2", "pg3", "pg4"]
      and m["layers"] == 5 and m["restricted"] == "11100" and m["both_done_ms"] == 170.0,
      "two layers appended as the unmasked graphs, in the marks, in the layers, restricted 0")
check(m["end"].at == 189_600_000 and m["vlm_done"].at == 189_600_000 and m["publish_ns"] == 189_600_000
      and m["done"] == 189_600_000 and m["start"].elapsed_time(m["end"]) == 189.6,
      "the end event, the VLM-done event, the publish stamp and the done time are behind the appended layers")
check(m["append_gap_ms"] == 0.0 and m["append_host_ms"] == 0.0,
      "the append's own cost is measured (both None without an append, 0.0 on this fake, which has no launch cost)")


def slow_append(at, elapsed):     # a decision that costs the host 2.5 ms: the appended graph starts 2.5 ms behind the gate
    now[0] += 2_500_000
    return 1


r = make()
m = r.period_as(["pg0", "pg1", "pg2"], "co-run", 2, append=slow_append, release_ns=0, prefix_after=4)
check(m["append_gap_ms"] == 2.5 and m["append_host_ms"] == 2.5 and m["both_done_ms"] == 170.0 and m["appended"] == ["pg3"]
      and m["end"].at == 172_500_000 + 9_800_000,
      "what the append costs is measured: on the GPU's clock from the gate at the both-done stamp to the appended graph's start, and on the host's")
r = make()
m = r.period_as(["pg0", "pg1", "pg2"], "co-run", 2, append=lambda at, elapsed: 0, release_ns=0, prefix_after=4)
check(m["appended"] == [] and m["both_done_ms"] == 170.0 and len(m["marks"]) == 3 and m["end"].at == 170_000_000
      and m["publish_ns"] == m["marks"][-1][2].at and len(r.versions[1].calls) == 3 and as_run(r)
      and m["append_gap_ms"] is None and m["append_host_ms"] is None,
      "the callable says 0: the period is exactly the one without an append (the build's last event stamped before the join); no cost measured")
m = r.period_as(["pg0", "pg1", "pg2"], "co-run", 2, append=lambda at, elapsed: 5, release_ns=0, prefix_after=19)
check(m["appended"] == [] and m["both_done_ms"] is None, "an edge that ends the refresh (prefix 19): the callable is not asked")
m = r.period_as(["pg5"], "serial", 8, append=lambda at, elapsed: 5, release_ns=0, prefix_after=7)
check(m["appended"] == [], "the serial side never appends")
m = r.period_as(["pg5"], "co-run", 2, append=lambda at, elapsed: 5, prefix_after=7)
check(m["appended"] == [] and m["both_done_ms"] is None, "no release time given: nothing is appended")
m = r.period_as(["pg16", "pg17"], "co-run", 2, append=lambda at, elapsed: 5, release_ns=0, prefix_after=19)
check(m["appended"] == [] and m["both_done_ms"] is None, "the last two layers: nothing left to append")

print("the proof: per quota one witness period with EVERY sub-block under the partition, per version as the builder;")
print("the unmasked graphs in one serial period; the coverage counted; a graph elsewhere is named")
r = make()
for version in r.versions:
    version.calls.clear()
proof = r.proof()
labels = {"serial", "1", "2"}
check(not proof["wrong"] and set(proof["sides"]) == labels and all(one["names"] == NAMES for one in proof["sides"].values()),
      "nothing wrong; a side per quota and the serial one, each with all 19 sub-blocks")
check(all(proof["sides"][q]["sms"][name] == VLM_SMS[int(q)] for q in ("1", "2") for name in NAMES)
      and all(proof["sides"][q]["sms"]["expert"] == EXPERT_SMS[int(q)] for q in ("1", "2"))
      and all(proof["sides"][q]["versions"][1]["sms"][name] == VLM_SMS[int(q)] for q in ("1", "2") for name in NAMES)
      and all(proof["sides"][q]["versions"][1]["sms"]["expert"] == EXPERT_SMS[int(q)] for q in ("1", "2")),
      "every sub-block's graph of each quota on the VLM's SMs of that quota, both versions; both versions' job graphs on the Expert's")
check(all(collections.Counter(version.calls) == collections.Counter([(name, None) for name in NAMES] + [(name, (name, q)) for q in (1, 2) for name in NAMES])
          for version in r.versions),
      "each version ran, as the builder, every sub-block once unmasked and once under each quota")
check(proof["coverage"] == {"quotas": [1, 2], "sub_blocks": 19, "versions": 2, "witness_periods": 6,
                            "masked_vlm_graphs": 76, "masked_job_graphs": 4, "unmasked_graphs": 40},
      f"the coverage is counted: {proof['coverage']}")
check(r.lifecycle["published"] == 0 and r.lifecycle["building"] == 1 and as_run(r), "the proof leaves the versions' state and the side as it found them")
r = make()
r.versions[1].sets[("pg5", 2)]["pg5"]["graph"].sms = list(range(16))
proof = r.proof()
check(any(key.endswith(":pg5") for key in proof["wrong"]) and list(proof["sides"]["2"]["wrong"]) == ["v1:pg5"],
      f"a masked graph that ran on all SMs is named: {sorted(proof['wrong'])}")
print("all checks passed" if not failed else f"{failed} check(s) failed")
sys.exit(1 if failed else 0)
