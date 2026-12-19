"""The online loop of pi05/replay_run.py as written, without torch or a board — on a virtual clock, under the real
policy (pi05/online_policy.py on a batch's table), with a fake replay whose period times are the table's own. Shared by
tests/test_online_replay.py (which compares the loop with the deterministic simulation) and by Step 6.2's stub
windows (results/20261216-step62-online/on_fixture.py: what the tool writes for a window, as files).

The fake charges the modelled release overhead of a period — 0.094 ms at each release, and the snapshot's own share
up to 0.283 ms in a refresh's first period — and nothing else, so that the loop's d is what the deterministic
simulation of on_tables.py assumes (X plus the backlog on a first period, the backlog on a later one). A period's
times come from its edge in the table (E, J, U less that overhead); the host sees the last VLM event 0.496 ms after
it happens and is notified at the edge's J; a pause is the Expert job alone; the append runs the rule's serial tails
behind everything else. `jitter` adds a deterministic variation to a period's E, J and U (the stub windows: the
distributions are not one value); `decision_us` is what a decision costs the clock (0: nothing)."""
import ast
import json
import pathlib
import statistics
import types
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
for CANDIDATE in (HERE.parent / "pi05", HERE / "pi05", HERE / "code" / "pi05", HERE.parent / "code" / "pi05"):
    # the live tree's tests/; a frozen copy's top; a frozen copy of a batch folder
    if (CANDIDATE / "online_policy.py").exists():
        import sys
        sys.path.insert(0, str(CANDIDATE))
        break
import online_policy as op  # noqa: E402

END = 19
TPCS = 8
FUNCTIONS = ("online_replay", "online_figures", "summarize", "slack", "chain_order", "distribution")
CONSTANTS = ("MAIN_MARK", "PERIOD_MARKS", "REFRESH_MARKS", "LC_REFRESH_MARKS", "ONLINE_PERIOD_KEYS", "ONLINE_REFRESH_KEYS")


class FakeTensor:
    def __init__(self, values, dtype=None):
        self.v = sorted(float(x) for x in values)


def quantile(data, q):
    """torch.quantile's linear interpolation, as numpy's default: what the tool's distribution() calls."""
    v = data.v
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


class Event:
    def __init__(self, t):
        self.t = t

    def elapsed_time(self, other):
        return (other.t - self.t) / 1e6


class World:
    """The real online_replay, online_figures, summarize, slack, chain_order and distribution, exec'd from
    replay_run.py's source, on a clock of this object's own. The clock's sleep takes exactly the time asked for. The host's wake-up at a period's release
    passes the modelled overhead of a later period between the release and the loop's reading of the time, whether
    the loop slept until the release or was late already: the loop's first read of a period is its wake test, and the
    overhead is charged at its release sleep, or else at its next read."""

    def __init__(self, source_path, decision_us=0.0):
        source = pathlib.Path(source_path).read_text()
        tree = ast.parse(source)
        parts = [ast.get_source_segment(source, n) for n in tree.body
                 if (isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS)
                 or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in CONSTANTS for t in n.targets))]
        assert len(parts) == len(FUNCTIONS) + len(CONSTANTS), \
            "replay_run.py's online_replay, online_figures, summarize, slack, chain_order, distribution and their constants are not all found"
        self.now, self.sleeps, self.state, self.decision_us = 0, 0, {"phase": "release", "read": False}, decision_us
        clock = types.SimpleNamespace(perf_counter_ns=self.perf_counter_ns, perf_counter=lambda: self.now / 1e9,
                                      sleep=self.sleep)
        self.ns = {"time": clock, "statistics": statistics, "Counter": Counter, "PAUSES": op.PAUSES, "TPCS": TPCS,
                   "torch": types.SimpleNamespace(tensor=FakeTensor, quantile=quantile, float64="f64")}
        exec("\n\n".join(parts), self.ns)
        self.online_replay, self.online_figures = self.ns["online_replay"], self.ns["online_figures"]
        self.distribution, self.summarize, self.MAIN = self.ns["distribution"], self.ns["summarize"], self.ns["MAIN_MARK"]
        self.period_keys = tuple(self.ns["ONLINE_PERIOD_KEYS"])       # what the tool adds to a period row
        self.refresh_keys = tuple(self.ns["ONLINE_REFRESH_KEYS"])     # and to a completed refresh's

    def reset(self):
        self.now, self.sleeps, self.fake = 0, 0, None
        self.state = {"phase": "release", "read": False}

    def sleep(self, seconds):
        self.sleeps += 1
        self.now += int(seconds * 1e9)
        fake = getattr(self, "fake", None)
        if fake is not None and self.state["phase"] == "release":
            self.now += round(fake.later * 1e6)
            self.state["phase"] = "tick"

    def perf_counter_ns(self):
        fake = getattr(self, "fake", None)
        if fake is not None and self.state["phase"] == "release":
            if self.state["read"]:  # the period began without a sleep: the loop reads the time for its decision
                self.now += round(fake.later * 1e6)
                self.state["phase"] = "tick"
            else:
                self.state["read"] = True
        return self.now

    def run(self, policy, name, loss, refreshes=3, lead_in=8, jitter=0.0, note=None, **more):
        """One replay of `refreshes` counted refreshes under policy `name` at the first period's loss `loss` ms ->
        (the fake replay, the counted rows, the lead-in's rows, the completed refreshes, the incomplete ones, the
        figures). `more`: append, append_overhead, release_every, refresh_release, tick_losses, loss_sequence — as the
        tool's options (loss_sequence: what --loss-sequence's file parses to, {"values": [...], ...}; Step 6.5)."""
        self.reset()
        fake = self.fake = FakeReplay(self, policy, more.get("append", "none"), jitter, note)
        args = {"refreshes": refreshes, "lead_in": lead_in, "first_tick_loss": float(loss), "append": "none",
                "append_overhead": 1.0, "release_every": None, "refresh_release": "after", "policy": name,
                "period_ms": [policy.period], "co_run": "online", "tick_losses": more.get("tick_losses", {}),
                "loss_sequence": more.get("loss_sequence")}
        args.update(more)
        args = types.SimpleNamespace(**args)
        self.args = args                      # for a caller that changes rows and recomputes the figures
        world = self

        class Timed:  # the policy as the loop sees it: its decision costs the clock decision_us
            def __init__(self, inner):
                self.inner = inner

            def decide(self, policy_name, prefix, d):
                world.now += round(world.decision_us * 1000)
                return self.inner.decide(policy_name, prefix, d)

            def __getattr__(self, item):
                return getattr(self.inner, item)

        rows, lead, refreshes_, incomplete = self.online_replay(fake, args, policy.period, Timed(policy))
        figures = self.online_figures(rows, refreshes_, incomplete, args, len(policy.plan))
        return fake, rows, lead, refreshes_, incomplete, figures


class FakeReplay:
    """The replay object the loop drives: blocks = SigLIP + 18 single-layer sub-blocks, the versions = the life
    cycle's state (two), the snapshot (acquire_build_version) costs the first period's overhead over the release's."""

    def __init__(self, world, policy, append_mode="R2", jitter=0.0, note=None):
        self.world, self.policy, self.append_mode, self.jitter = world, policy, append_mode, jitter
        self.note = note or (lambda cond, what: None)
        overheads = policy.table.get("overheads", {})
        self.first, self.later = float(overheads.get("first_tick_ms", 0.283283)), float(overheads.get("later_tick_ms", 0.0935835))
        self.obs, self.join_ms = 0.496, float(overheads.get("join_ms", 0.688))
        self.blocks = ["siglip"] + [f"pg{i}" for i in range(END - 1)]
        self.steps = 10
        self.lifecycle = {"published": 0, "building": None, "free": [1], "inputs": False,
                          "version_input": {0: "A", 1: "A"}, "references": {"A": "ref"}, "observations": {"A": "obsA"},
                          "reader_done": {}}
        self.discards, self.publishes, self.calls, self.periods = [], [], [], []
        self.last_build = None

    def jit(self, salt, spread):
        """A deterministic variation in [-spread, spread], a period's index and a salt deciding it."""
        return spread * (2.0 * (((len(self.periods) + salt) * 1103515245 + 12345) % 1000) / 999.0 - 1.0) if spread else 0.0

    def edge(self, i, j, q):
        return next(e for e in self.policy.edges.values() if (e.i, e.j, e.q) == (i, j, q))

    def acquire_build_version(self):
        self.note(len(self.lifecycle["free"]) == 1 and self.lifecycle["building"] is None, "one version free when a refresh starts")
        version = self.lifecycle["free"].pop(0)
        self.lifecycle["building"] = version
        if self.world.state["phase"] == "release":  # the loop was late: no release sleep brought the overhead
            self.world.now += round(self.later * 1e6)
            self.world.state["phase"] = "tick"
        self.world.now += round((self.first - self.later) * 1e6)   # the snapshot: the gate and the input
        return version, self.jit(17, 0.01)

    def set_version_input(self, version, observation, name):
        self.lifecycle["version_input"][version] = name

    def publish(self, version):
        lc = self.lifecycle
        lc["free"].append(lc["published"])
        lc["published"], lc["building"] = version, None
        self.publishes.append(version)

    def discard_build(self):
        lc = self.lifecycle
        if lc["building"] is not None:
            lc["free"].append(lc["building"])
            lc["building"] = None
            self.discards.append(len(self.periods))

    def period_as(self, names, execution, quota, append=None, release_ns=None, prefix_after=None):
        lc, world = self.lifecycle, self.world
        first = lc["building"] != self.last_build or self.last_build is None
        self.last_build = lc["building"]
        typical = self.first if first else self.later
        launch = world.now
        prefix = (0 if names[0] == "siglip" else int(names[0][2:]) + 1) if names else None
        self.calls.append((tuple(names), execution, quota))
        if names:
            edge = self.edge(prefix, prefix + len(names), quota)
            expert, joint, publish = edge.expert + self.jit(1, self.jitter), edge.joint + self.jit(2, self.jitter), edge.publish + self.jit(3, self.jitter)
            if execution == "serial":  # the Expert job first, then the sub-blocks on all TPCs
                vlm_events = [launch + round((expert - typical + sum(self.edge(prefix, prefix + k + 1, 8).tail
                                                                      for k in range(n + 1))) * 1e6) for n in range(len(names))]
            else:  # beside the job, from the launch: each sub-block's end by its share of the edge's VLM time
                weights = [self.edge(prefix + k, prefix + k + 1, quota).publish for k in range(len(names))]   # the single layers' times
                ends, at = [], launch
                for weight in weights:
                    at += round((publish - self.obs - typical) * weight / sum(weights) * 1e6)
                    ends.append(at)
                vlm_events = ends
            marks = [(name, Event(at_ - 1000), Event(at_)) for name, at_ in zip(names, vlm_events)]   # each graph began 1 us before its end
            publish_ns = marks[-1][2].t + round(self.obs * 1e6)   # the host's observation of the last event
        else:
            solo = self.policy.solo(prefix if prefix is not None else 0) or self.policy.solo(0)
            expert, joint, publish, marks, publish_ns = solo + self.jit(1, self.jitter), solo + self.join_ms + self.jit(2, self.jitter), None, [], None
        world.now = launch + round((joint - typical) * 1e6)  # the host's notification after the join
        both, appended, appended_marks, asked = world.now, [], [], False
        if append is not None and prefix_after is not None and prefix_after < len(self.blocks):
            asked = True
            count = append(prefix_after, (world.now - release_ns) / 1e6)
            if count:
                extra = self.blocks[prefix_after:prefix_after + count]
                tail = next(float(t) for n, t in self.policy.append_rules[self.append_mode][str(prefix_after)] if int(n) == count)
                at = world.now
                for name in extra:
                    began = at
                    at += round(tail / count * 1e6)
                    appended_marks.append((name, Event(began), Event(at)))
                world.now = at
                appended = extra
                publish_ns = world.now
        self.periods.append((prefix, tuple(names), quota, execution))
        world.state["phase"], world.state["read"] = "release", False
        return {"launch": launch, "done": world.now, "start": Event(launch), "expert_done": Event(launch + round((expert - typical) * 1e6)),
                "end": Event(world.now), "marks": marks + appended_marks, "step_ends": [],
                "vlm_done": Event(marks[-1][2].t if not appended else world.now) if names else None,
                "returns": 0, "restricted": ("0" if execution == "serial" else "1") * len(names) + "0" * len(appended),
                "layers": sum(0 if n == "siglip" else 1 for n in names) + len(appended),
                "reader_version": lc["published"], "build_version": lc["building"], "publish_ns": publish_ns,
                "xt_ok": True,
                "plan_entry": (execution, TPCS if execution == "serial" else quota, TPCS if execution == "serial" else TPCS - quota),
                "appended": appended, "appended_marks": appended_marks, "both_done_ms": None if not asked else (both - release_ns) / 1e6,
                "append_host_ms": None if not appended else 0.0, "append_gap_ms": None if not appended else 0.0}   # the fake has no launch cost


def load_policy(path):
    """The policy over a table file (json) — or over the table as a dict."""
    return op.Policy(json.loads(pathlib.Path(path).read_text()) if not isinstance(path, dict) else path)
