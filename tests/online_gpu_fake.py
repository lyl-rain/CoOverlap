#!/usr/bin/env python3
"""A fake GPU for tests of replay_run.py's executor classes — the harness of test_online_corun.py as a module, so that
another test (test_online_append_e2e.py: the loop and the executor end to end) runs on the same fake: streams whose work
runs side by side on a virtual clock, events the host sees completed once the clock has passed them, and graph replays
that write the SMs they ran on into their witness buffers. `now[0]` is the host's clock (ns); the GPU's work is placed on
the same clock.

    classes_from(source)            -> (Replay, OnlineReplay): the classes out of replay_run.py's text, as written, over
                                        the fake torch — their period, period_as, _append and proof run unmodified
    make(quotas, lifecycle, home)   -> an OnlineReplay of the real class on the fake GPU, its attributes as __init__
                                        leaves them: the split's 19 sub-blocks, the graphs of every quota beside the
                                        unmasked ones, with the life cycle two versions behind the state the period
                                        code reads (version 0 published, version 1 building)
The times are invented: SOLO a sub-block on all TPCs, FACTOR what a quota makes of it, EXPERT the job beside a busy VLM.
"""
import ast
import collections
import contextlib
import textwrap
import types

Replay = OnlineReplay = None


def classes_from(source):
    """The real Replay / OnlineReplay classes out of `source` (replay_run.py), their period code unmodified, on the fake."""
    global Replay, OnlineReplay
    tree = ast.parse(source)

    def methods_of(class_name):
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
        return {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

    replay_cls, select_cls, online_cls = methods_of("Replay"), methods_of("SelectReplay"), methods_of("OnlineReplay")
    assert "def period(self, names, force_fixed=False):" in source, "Replay.period(self, names, force_fixed=False)"
    base = {**{k: replay_cls[k] for k in ("period", "_co_run")}, **{k: select_cls[k] for k in ("_under", "_restore")}}
    online = {k: online_cls[k] for k in ("period", "period_as", "_append", "proof")}   # as OnlineReplay(SelectReplay) has them
    exec(textwrap.dedent("class Replay:\n"
                         + textwrap.indent("\n\n".join(ast.get_source_segment(source, part) for part in base.values()), "    ")
                         + "\n\n\nclass OnlineReplay(Replay):\n"
                         + textwrap.indent("\n\n".join(ast.get_source_segment(source, part) for part in online.values()), "    ")), globals())
    return Replay, OnlineReplay


now = [0]  # the host's virtual clock, ns; the GPU's work is placed on the same clock
streams = []


class Stream:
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
        self.at = max(self.stream.free_at, now[0])  # reached when the stream is done with what precedes it, never before now

    def query(self):
        return self.at is not None and self.at <= now[0]

    def synchronize(self):
        now[0] = max(now[0], self.at)

    def elapsed_time(self, other):
        return (other.at - self.at) / 1e6


class Seen:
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
    def seen_sms(self, seen):
        return sorted(seen.sms)


NAMES = ["siglip"] + [f"pg{i}" for i in range(18)]
SOLO = {name: (40.0 if name == "siglip" else 9.8) for name in NAMES}       # ms on all TPCs
FACTOR = {1: 5.5, 2: 2.88, 3: 2.05}                                                # a sub-block under the quota takes this times its time
EXPERT = {1: 156.0, 2: 170.0, 3: 161.0}                                             # the job beside a busy VLM, by the Expert's TPCs
SOLO_EXPERT = 139.0


def sms_of(tpcs):
    return sorted(2 * tpc + i for tpc in tpcs for i in (0, 1))


VLM_SMS = {q: sms_of(range(q)) for q in FACTOR}
EXPERT_SMS = {q: sms_of(range(q, 8)) for q in FACTOR}


class Blocks:
    """One side's graph sets: {None: every sub-block on all TPCs}, {(sub-block, quota): that sub-block under the
    quota}; replay_block notes each call."""

    def __init__(self, quotas):
        self.x_t = types.SimpleNamespace(copy_=lambda noise: None)
        self.calls = []
        self.sets = {None: {}}
        for name in NAMES:      # the unmasked graphs: all 16 SMs, each into the buffer beside it (as the quota graphs below)
            seen = Seen()
            self.sets[None][name] = {"graph": Graph(SOLO[name], range(16), seen), "seen": seen}
        for q in quotas:
            for name in NAMES:
                seen = Seen()
                self.sets[(name, q)] = {name: {"graph": Graph(SOLO[name] * FACTOR[q], VLM_SMS[q], seen), "seen": seen}}

    def replay_block(self, name, key=None):
        self.calls.append((name, key))
        self.sets[key][name]["graph"].replay()


def job(ms, sms):
    seen = Seen()
    return {"graph": Graph(ms, sms, seen), "seen": seen}


torch = types.SimpleNamespace(cuda=types.SimpleNamespace(stream=InStream, synchronize=lambda: None),
                              no_grad=contextlib.nullcontext, equal=lambda a, b: True)
timed = Event                                   # what the tool's timed() makes: a cuda Event with timing
time = types.SimpleNamespace(perf_counter_ns=lambda: now[0])   # the tool's time: the fake clock (e2e tests give it a sleep)
TPCS = 8


def make(quotas=(1, 2), lifecycle=True, home=2):
    """An OnlineReplay of the real class, its attributes as __init__ leaves them, on the fake GPU: the split's 19
    sub-blocks, the graphs of every quota beside the unmasked ones; with `lifecycle`, two versions behind the state
    the period source reads: version 0 published, version 1 building."""
    now[0] = 0
    streams.clear()
    r = OnlineReplay.__new__(OnlineReplay)
    r.mode, r.mark_steps, r.steps, r.noise, r.quota, r.expert_key = "online", False, 10, "noise", None, None
    r.blocks, r.layers = list(NAMES), {name: (0 if name == "siglip" else 1) for name in NAMES}
    r.witness = Witness()
    r.stream, r.expert_stream, r.vlm_stream, r.join_stream = (Stream() for _ in range(4))
    r.vlm_sms, r.expert_sms = [], []
    r.policy_quotas, r.home_quota = list(quotas), home
    r.vlm, r.expert = Blocks(quotas), Blocks(quotas)
    r.versions, r.lifecycle = None, None
    if lifecycle:
        r.versions = [Blocks(quotas), Blocks(quotas)]
        r.vlm = r.versions[1]
        r.lifecycle = {"published": 0, "building": 1, "free": [], "inputs": False,
                       "version_input": {0: "A", 1: "A"}, "references": {"A": "ref"}, "observations": {},
                       "reader_done": {}}
    builders = r.versions if lifecycle else [r.vlm]
    whole = [job(SOLO_EXPERT, range(16)) for _ in builders]
    r.jobs = whole if lifecycle else None
    r.job = whole[0]
    r.sides = {"serial": ("serial", None, None, whole[0], r.jobs, [], [])}
    r.partition = {}
    for q in quotas:
        mine = [job(EXPERT[q], EXPERT_SMS[q]) for _ in builders]
        r.partition[q] = {"names": list(NAMES), "vlm_sms": VLM_SMS[q], "expert_sms": EXPERT_SMS[q]}
        r.sides[str(q)] = ("fixed", q, ("expert", q), mine[0], mine if lifecycle else None, VLM_SMS[q], EXPERT_SMS[q])
    r.as_run = ("online", None, None, r.job, r.jobs, [], [])
    return r


