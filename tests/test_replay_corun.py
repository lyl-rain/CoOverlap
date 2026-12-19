#!/usr/bin/env python3
"""Replay.period, Replay._co_run and corun_proof of pi05/replay_run.py — the functions as written, without torch or
a board — on a fake GPU: streams whose work runs side by side on a virtual clock, events that the host sees completed
once the clock has passed them, and graph replays that write the SMs they ran on into their witness buffers.

What is checked. The witness period of corun_proof replays every graph under the partition, in fixed and in return,
also when the host is slow between the sub-blocks' launches and the Expert job is over long before the last ones are
launched: the proof reads those graphs' witnesses, so a sub-block replayed unmasked there is read as "wrong SMs"
although the mask works (found in the code review of 2026-12-11; force_fixed had no part in the choice of the graph).
And the timed periods keep their behaviour: in return a sub-block launched after the Expert's completion runs on all
TPCs and is a return; in fixed every one is limited; in dual none; the serial period's events are in their order.

Usage: test_replay_corun.py <path to replay_run.py>"""
import ast
import contextlib
import sys
import textwrap
import types

source = open(sys.argv[1]).read()
tree = ast.parse(source)
replay_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Replay")
methods = {n.name: n for n in replay_class.body if isinstance(n, ast.FunctionDef)}
assert "def period(self, names, force_fixed=False):" in source and "_co_run" in methods, \
    "Replay.period(self, names, force_fixed=False) and its _co_run"

now = [0]  # the host's virtual clock, ns; the GPU's work is placed on the same clock
streams = []


class Stream:
    """Work enqueued on a stream starts when the stream is free and not before the host enqueues it; two streams run
    side by side."""

    def __init__(self):
        self.free_at = 0
        streams.append(self)

    def wait_stream(self, other):
        self.free_at = max(self.free_at, other.free_at)

    def synchronize(self):
        now[0] = max(now[0], self.free_at)


current = [None]


class InStream:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        current[0] = self.stream

    def __exit__(self, *exc):
        current[0] = None


class Event:
    def __init__(self, enable_timing=False):
        self.at = self.stream = None

    def record(self, stream=None):
        self.stream = stream or current[0]
        self.at = self.stream.free_at  # reached when the stream is done with what precedes it

    def query(self):
        return self.at is not None and self.at <= now[0]

    def synchronize(self):
        now[0] = max(now[0], self.at)

    def elapsed_time(self, other):
        return (other.at - self.at) / 1e6


class Seen:  # a witness buffer: the SMs a graph ran on
    def __init__(self):
        self.sms = set()

    def zero_(self):
        self.sms.clear()


class Graph:
    def __init__(self, ms, sms=(), seen=None):
        self.ms, self.sms, self.seen = ms, sorted(sms), seen

    def replay(self):
        current[0].free_at = max(current[0].free_at, now[0]) + int(self.ms * 1e6)
        if self.seen is not None:
            self.seen.sms = set(self.sms)


class Witness:
    def buffer(self):
        return Seen()

    def seen_sms(self, seen):
        return sorted(seen.sms)


class Expert:
    def __init__(self, steps):
        self.x_t = types.SimpleNamespace(copy_=lambda noise: None)
        self.timestep, self.times = types.SimpleNamespace(copy_=lambda t: None), list(range(steps))
        self.steps = steps
        self.calls = 0

    def replay_block(self, name, key=None):  # one step of the job in the serial mode
        self.calls += 1
        Graph(15.0, range(16)).replay()


BLOCK = {"siglip": 39.8, "pg0": 29.0, "pg1": 19.3, "pg2": 28.9, "pg3": 19.3, "pg4": 29.2, "pg5": 19.6, "pg6": 29.4}
QUOTA = 2  # the VLM's TPCs


class Blocks:
    """The VLM side's graph sets: {(block, quota): the graphs under the partition}, {None: those of all TPCs}.
    replay_block notes each call and, with a slow host, takes its time before the graph is launched."""

    def __init__(self, vlm_sms, host_ms):
        self.host_ms = host_ms
        self.x_t = types.SimpleNamespace(copy_=lambda noise: None)  # the job's noise goes here (a reader side)
        self.timestep = types.SimpleNamespace(copy_=lambda t: None)
        self.times = list(range(10))  # the denoise schedule a reader's serial steps take
        def graphs(sms, factor=1.0):  # a graph set: each graph with the witness buffer its capture gave it
            sets = {}
            for name, ms in BLOCK.items():
                seen = Seen()
                sets[name] = {"graph": Graph(ms * factor, sms, seen), "seen": seen}
            return sets
        self.sets = {None: graphs(range(16))}
        self.sets.update({(name, QUOTA): graphs(vlm_sms, 2.88) for name in BLOCK})
        for key in list(self.sets):  # the reader's own step graph, as the real capture gives every set one
            seen = Seen()
            self.sets[key]["expert"] = {"graph": Graph(13.8, range(16), seen), "seen": seen}
        self.calls = []

    def replay_block(self, name, key=None):
        self.calls.append((name, key))
        now[0] += int(self.host_ms * 1e6)
        self.sets[key][name]["graph"].replay()


torch = types.SimpleNamespace(cuda=types.SimpleNamespace(stream=InStream, Event=Event,
                                                         synchronize=lambda: now.__setitem__(0, max([now[0]] + [s.free_at for s in streams]))),
                              no_grad=contextlib.nullcontext,
                              equal=lambda a, b: True)  # the life cycle's reader check: the fake x_t always matches
ns = {"torch": torch, "timed": Event, "time": types.SimpleNamespace(perf_counter_ns=lambda: now[0])}
exec(textwrap.dedent("class Replay:\n"
                     + textwrap.indent("\n\n".join(ast.get_source_segment(source, methods[m]) for m in ("period", "_co_run")), "    "))
     + "\n\n" + ast.get_source_segment(source, next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "corun_proof")), ns)


def make(mode, host_ms=0.0, expert_ms=150.0, lifecycle=False):
    """A Replay of the real class, its attributes as __init__ leaves them, on the fake GPU: a job of expert_ms, the
    VLM's TPCs the lowest QUOTA ones and the Expert's the others; a slow host takes host_ms between two launches.
    With `lifecycle`, two versions (each its own Blocks and its own job graph) behind the state the period source
    reads: version 0 published, version 1 building."""
    now[0] = 0
    streams.clear()
    r = ns["Replay"].__new__(ns["Replay"])
    r.mode, r.mark_steps, r.steps, r.noise, r.quota, r.witness = mode, False, 10, "noise", QUOTA, Witness()
    r.blocks, r.layers = list(BLOCK), {name: 3 for name in BLOCK}
    r.stream, r.expert_stream, r.vlm_stream, r.join_stream = (Stream() for _ in range(4))
    r.vlm_sms = sorted(2 * tpc + i for tpc in range(QUOTA) for i in (0, 1))
    r.expert_sms = sorted(2 * tpc + i for tpc in range(QUOTA, 8) for i in (0, 1))
    r.vlm = Blocks(r.vlm_sms, host_ms)
    seen = Seen()
    r.job = {"graph": Graph(expert_ms, r.expert_sms, seen), "seen": seen}
    r.expert = Expert(r.steps)
    r.lifecycle = None
    r.versions, r.jobs = None, None
    if lifecycle:
        r.versions = [Blocks(r.vlm_sms, host_ms), Blocks(r.vlm_sms, host_ms)]
        r.jobs = []
        for _ in r.versions:
            job_seen = Seen()
            r.jobs.append({"graph": Graph(expert_ms, r.expert_sms, job_seen), "seen": job_seen})
        r.job = r.jobs[0]
        r.vlm = r.versions[1]
        r.lifecycle = {"published": 0, "building": 1, "free": [], "inputs": False,
                       "version_input": {0: "A", 1: "A"}, "references": {"A": "ref"}, "observations": {},
                       "reader_done": {}}
    return r


failed = 0


def check(condition, message):
    global failed
    print(("  ok   " if condition else "  FAIL ") + message)
    failed += not condition


FAST, SLOW = 0.0, 60.0  # ms between two launches: the Expert job of 150 ms is over before the third sub-block
print("the witness period of corun_proof (force_fixed): every graph under the partition")
for mode in ("fixed", "return"):
    for host, name in ((FAST, "a fast host"), (SLOW, "the host 60 ms between two launches, the Expert job over at 150 ms")):
        r = make(mode, host)
        proof = ns["corun_proof"](r)
        limited = [key == (block, QUOTA) for block, key in r.vlm.calls]
        if proof["wrong"]:
            print(f"       ({mode}, {name}: the proof names {sorted(proof['wrong'])} as wrong — "
                  f"{[sorted(proof['sms'][b]) for b in sorted(proof['wrong'])][:2]} … are the SMs it read)")
        check(not proof["wrong"] and all(proof["sms"][g] == (r.expert_sms if g == "expert" else r.vlm_sms) for g in proof["sms"]),
              f"{mode}, {name}: no graph is wrong; the job on the Expert's {len(r.expert_sms)} SMs, every sub-block on the VLM's {len(r.vlm_sms)}")
        check(len(r.vlm.calls) == len(BLOCK) and all(limited), f"{mode}, {name}: every sub-block was replayed as the graph of the partition")

print("the timed periods (no force_fixed): as before. In return the host waits for a sub-block at each boundary, and a")
print("sub-block under the partition takes 2.88 times its time: so with the job at 150 ms the third sub-block is launched")
print("after the Expert's completion")
r = make("return", FAST, expert_ms=700.0)
m = r.period(list(r.blocks))
check(m["restricted"] == "1" * len(BLOCK) and m["returns"] == 0,
      "return, a job of 700 ms, longer than all eight sub-blocks under the partition: still running at every launch, no return")
r = make("return", FAST)
m = r.period(list(r.blocks))
check(m["restricted"] == "11000000" and m["returns"] == 6
      and [key for _, key in r.vlm.calls] == [(b, QUOTA) for b in ("siglip", "pg0")] + [None] * 6,
      "return, a job of 150 ms: the sub-blocks launched after the Expert's completion (the third one on) run on all TPCs, six returns")
check(m["vlm_done"] is not None and m["expert_done"].at == 150_000_000 and m["vlm_done"].at > m["expert_done"].at
      and m["end"].at == max(m["expert_done"].at, m["vlm_done"].at), "the co-run's events: the job at 150 ms, the period's end behind the later side")
r = make("fixed", SLOW)
m = r.period(list(r.blocks))
check(m["restricted"] == "1" * len(BLOCK) and m["returns"] == 0, "fixed, the host 60 ms between two launches: every sub-block limited all the same, no return")
r = make("dual", SLOW)
m = r.period(list(r.blocks))
proof = ns["corun_proof"](r)
check(m["restricted"] == "0" * len(BLOCK) and all(key is None for _, key in r.vlm.calls) and not proof["wrong"],
      "dual: every sub-block on all TPCs, no return, and the proof has nothing to find wrong")
r = make("serial")
m = r.period(list(r.blocks))
times = [m["start"].at, m["expert_done"].at] + [e.at for _, began, done in m["marks"] for e in (began, done)] + [m["end"].at]
check(r.expert.calls == 0 and m["job_graph"] is True and m["expert_done"].at == 150_000_000
      and times == sorted(times) and m["returns"] == 0 and m["restricted"] == "" and m["vlm_done"] is None,
      "serial, a timed period: the job as one graph (not ten step launches), then the sub-blocks, on one stream; no return, nothing restricted")
r = make("serial")
r.mark_steps = True
m = r.period(list(r.blocks))
times = [m["start"].at, m["expert_done"].at] + [e.at for _, began, done in m["marks"] for e in (began, done)] + [m["end"].at]
check(r.expert.calls == r.steps and m["job_graph"] is False and len(m["step_ends"]) == r.steps
      and all(e.at is not None for e in m["step_ends"]) and times == sorted(times),
      "serial with --mark-steps (an untimed smoke): the ten step graphs, an event behind each, as before")

print("the life cycle (--lifecycle): the reader binds to the published version at its launch, the sub-blocks build")
print("another one, and the publish is stamped when the host observes the build's last event — before the join, so")
print("an Expert job that outlasts the build cannot hold the publish back")
r = make("fixed", FAST, lifecycle=True)
m = r.period(["siglip", "pg0"])
check(m["reader_version"] == 0 and m["build_version"] == 1 and m["xt_ok"] is True
      and [key for _, key in r.versions[1].calls] == [("siglip", QUOTA), ("pg0", QUOTA)]
      and r.versions[0].calls == [],
      "lifecycle fixed: the job is version 0's and the sub-blocks are version 1's graphs under the partition; the "
      "published version's buffers are not written")
check(m["publish_ns"] == m["marks"][-1][2].at and m["publish_ns"] <= m["end"].at,
      "the publish is stamped at the build's last event (here the build is also the period's later side)")
r = make("fixed", FAST, expert_ms=700.0, lifecycle=True)
m = r.period(["siglip", "pg0"])
check(m["publish_ns"] < m["expert_done"].at and m["publish_ns"] == m["marks"][-1][2].at,
      "the Expert job outlasts the build by half a millisecond budget: the publish is still stamped at the build's "
      "last event, not held back by the job or the join")
r = make("serial", FAST, lifecycle=True)
m = r.period(["siglip"])
check(m["reader_version"] == 0 and m["build_version"] == 1 and m["restricted"] == "" and m["publish_ns"] is not None,
      "lifecycle serial: the same binding on the one stream, with the publish stamped")
proof = ns["corun_proof"](r)
check(proof is not None and not proof["wrong"],
      "the proof runs in the serial lifecycle mode too (nothing masked to find; a serial window never calls it)")
r = make("fixed", FAST, lifecycle=True)
proof = ns["corun_proof"](r)
check(not proof["wrong"] and not proof["versions"][1]["wrong"]
      and proof["sms"]["expert"] == r.expert_sms and proof["versions"][1]["sms"]["expert"] == r.expert_sms
      and all(proof["sms"][b] == r.vlm_sms for b in r.blocks)
      and all(proof["versions"][1]["sms"][b] == r.vlm_sms for b in r.blocks),
      "the witness period runs once per version as the builder: both versions' job graphs and quota graphs on their "
      "quota's SMs, nothing wrong")
r = make("dual", FAST, lifecycle=True)
m = r.period(["siglip", "pg0"])
check(m["reader_version"] == 0 and m["build_version"] == 1 and m["xt_ok"] is True and m["restricted"] == "00"
      and [key for _, key in r.versions[1].calls] == [None, None] and m["publish_ns"] == m["marks"][-1][2].at,
      "lifecycle dual: the job of the published version beside the building version's graphs on all TPCs")
r = make("return", FAST, lifecycle=True)
m = r.period(list(r.blocks))
check(m["reader_version"] == 0 and m["xt_ok"] is True and m["restricted"] == "11000000" and m["returns"] == 6
      and [key for _, key in r.versions[1].calls] == [(b, QUOTA) for b in ("siglip", "pg0")] + [None] * 6,
      "lifecycle return: the sub-blocks after the Expert's completion run on all TPCs, six returns, the reader on its version")
print("all checks passed" if not failed else f"{failed} check(s) failed")
sys.exit(1 if failed else 0)
