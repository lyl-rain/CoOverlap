#!/usr/bin/env python3
"""main() of pi05/replay_run.py end to end for --co-run online, on a fake — the entry point's own code, which no other
test reaches (on 2026-12-16 Step 6.2's first board smoke died at a line of main() that no test had run: the tests load
functions out of the source, and the dry run runs a stub in place of the tool). The whole module is exec'd with fakes
for torch, the model, the witness library and the clocks, and its replay classes replaced by a fake over
tests/online_fake.py's FakeReplay — the table's own times on a virtual clock, as the batch's stub windows are made.
Then main() runs on a real window's options (on.py arguments), from parse_args to report(): the startup checks, the
Expert warm-up and its gate, the online loop, the CSV files, summary_replay.json and the printed figures.

What is checked, per window:
  - main() ends, and the CSV rows are, one for one, what the real loop writes on the same fake (tests/online_fake.py's
    World.run, after the warm-up's version-pool moves) — so what replay_budget writes is what the batch's stub windows
    and their check are made of;
  - summary_replay.json has the keys a stub window's has — its environment, its run and the run's online figures: no
    more, no fewer — and the same online figures;
  - the lines the driver and the checks read are printed (the proof's coverage, the online figures);
  - the gate: --expect-expert-ms refuses a range the warm-up's Expert job is not in, with nothing timed; --append
    with a policy that cannot take it is refused before anything runs.
The five windows are taken from the batch folder's own list (pick, below): the cells round 1 measured where the list has
them, else the nearest cell of the same policy — the test runs unchanged on round 1's folder and on round 2's. A folder
without a policy (Step 6.3's has no quota or layers window) runs its roles only; there each window has its own table and
period (on.policy(name)), as its arguments say. Step 6.4's folder (the policies fixedq and dynq, the losses of a refresh's
later periods) runs its two policies as two more roles, with --tick-loss on the command line and its refusals. Step 6.5's
folder (every period's loss read from a sequence file, --loss-sequence) takes its six roles from the batch's smoke
windows — a policy each, each on the environment where its own paths come earliest — and reads the sequence's refusals
and the one main() makes itself: a file too short for the refreshes asked. Step 6.5.2's folder (the two of them that
decide the paper's claim, fixedq and full, over four sequences of one rule) runs those two roles.
Usage: test_online_glue.py [path to replay_run.py] [the batch folder]"""
import argparse
import ast
import contextlib
import csv
import io
import json
import pathlib
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
REPLAY = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "pi05" / "replay_run.py"
BATCH = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parent / "results" / "20261216-step62-online"
sys.path.insert(0, str(BATCH))
sys.path.insert(0, str(HERE))
import on  # noqa: E402
import on_fixture  # noqa: E402
import online_fake as of  # noqa: E402

checks = 0


def ok(cond, what):
    global checks
    checks += 1
    if not cond:
        raise SystemExit(f"FAIL after {checks} checks: {what}")


POLICY = of.load_policy(BATCH / "online_table.json") if (BATCH / "online_table.json").exists() else None     # Step 6.2's folders: one table
PI05 = REPLAY.parent
REFRESHES = 12


def policy_of(window):
    """The window's policy: the folder's one table, or — where the folder has one per period — the window's own."""
    return POLICY if POLICY is not None else on.policy(window)


def period_of(window):
    return f"{float(on.window(window)['budget_ms']):g}"


def quotas_of(window):
    return on.quotas() if POLICY is not None else on.quotas(window)


def table_sha(window):
    return on.hashlib.sha256((on.table("online_table.json") if POLICY is not None else on.table(on.window(window)["table"])).read_bytes()).hexdigest()


# ---- fakes for what needs a GPU, the model, the witness library and the board ----------------------------------

class NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def read_out(path, names):
    """Functions and constants of a module, read out of its source (the module imports torch)."""
    source, namespace = path.read_text(), {"argparse": argparse}
    parts = [ast.get_source_segment(source, n) for n in ast.parse(source).body
             if (isinstance(n, ast.FunctionDef) and n.name in names)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    ok(len(parts) == len(names), f"{path.name}: the functions and constants {sorted(names)} are all found")
    exec("\n\n".join(parts), namespace)
    return namespace


class Masks:
    tpcs = 8


class Witness:
    def __init__(self, *args):
        pass


CTX = {"commit": "fake", "cfg": types.SimpleNamespace(layout="vlash", action_horizon=50), "model": "the model",
       "observation": "the observation", "n_tokens": 49, "noise": "the noise", "load_seconds": {"model": 1.0}}
PROOF = {"sides": {"serial": {"names": ["siglip", "pg0"], "sms": {"expert": list(range(16)), "siglip": list(range(16))},
                               "vlm_sms": [], "expert_sms": [], "wrong": {}, "expert_done_ms": 1.0, "vlm_block_end_ms": [1.0, 2.0]},
                   "2": {"names": ["siglip", "pg0"], "sms": {"expert": [4, 5], "siglip": [0, 1]}, "vlm_sms": [0, 1],
                         "expert_sms": [4, 5], "wrong": {}, "expert_done_ms": 1.0, "vlm_block_end_ms": [1.0, 2.0]}},
        "coverage": {"quotas": [1, 2], "sub_blocks": 19, "versions": 2}, "wrong": {}}


class GlueReplay:
    """The replay object main() drives: the loop's fake, with what the entry point reads of the real one. The warm-up's
    scratch refresh (replay_budget's acquire, input and publish around the warm periods) is a second fake's, as a
    scratch build is the real object's own; its version-pool moves are handed to the loop's fake when the loop begins."""

    def __init__(self, ctx, args, masks, witness):
        world.reset()
        self.args = args
        self.policy_quotas = sorted(set(args.online_quotas))
        self.home_quota = min(self.policy_quotas)
        policy = of.load_policy(args.online_table)      # the table main() was given: the folder's one, or the window's own
        self.scratch = of.FakeReplay(world, policy, args.append, 0.0)
        self.inner = of.FakeReplay(world, policy, args.append, 0.0, ok)
        self.warming = True
        self.prefix_positions = {"vlm": 561, "expert": 561}
        self.blocks = self.inner.blocks
        self.layers = {name: (0 if name == "siglip" else 1) for name in self.blocks}
        self.job, self.jobs, self.mode = object(), [object(), object()], "online"
        self.partition = {quota: {} for quota in self.policy_quotas}   # the real object: one entry a captured quota

    @property
    def lifecycle(self):
        return (self.scratch if self.warming else self.inner).lifecycle

    def acquire_build_version(self):
        return (self.scratch if self.warming else self.inner).acquire_build_version()

    def set_version_input(self, version, observation, name):
        return (self.scratch if self.warming else self.inner).set_version_input(version, observation, name)

    def publish(self, version):
        target = self.scratch if self.warming else self.inner
        target.publish(version)
        if self.warming:  # the warm-up is over: the loop begins a period without a release sleep, on the pool as the
            self.warming = False  # warm-up left it (one version published, the other free)
            self.inner.lifecycle = self.scratch.lifecycle
            world.state.update(phase="release", read=False)
            world.fake = self.inner   # the clock charges the release overhead of the loop's periods, as World.run's does

    def period(self, names, force_fixed=False):
        """The warm-up's period: a sub-block beside the Expert job under the plan's quota, or the Expert job alone."""
        return self.scratch.period_as(list(names), "co-run" if names else "serial", self.home_quota if names else of.TPCS)

    def check_frozen(self, computed):
        ok(computed == 561, "the graphs froze the 561 positions the summary names")

    def frozen_input(self):
        return [{"object": 0}]

    def job_check(self):
        return True

    def proof(self):
        return PROOF

    def __getattr__(self, item):  # period_as, discard_build, steps: the loop's fake
        return getattr(self.inner, item)


def load():
    """replay_run.py exec'd whole with the fakes in place of its imports -> its namespace, the entry point's fakes set."""
    clock = types.SimpleNamespace(perf_counter_ns=world.perf_counter_ns, perf_counter=lambda: world.now / 1e9, sleep=world.sleep)
    cuda = types.SimpleNamespace(
        get_device_properties=lambda index: types.SimpleNamespace(name="NVIDIA Jetson AGX Orin Developer Kit",
                                                                 multi_processor_count=16, total_memory=34 * 2**30),
        get_device_name=lambda index: "NVIDIA Jetson AGX Orin Developer Kit",
        max_memory_allocated=lambda: 8 * 2**30, max_memory_reserved=lambda: 9 * 2**30)
    fakes = {"torch": module("torch", __version__="0.0+fake", no_grad=NoGrad, cuda=cuda,
                             tensor=of.FakeTensor, quantile=of.quantile, float64="f64"),
             "pi05_ref": module("pi05_ref"),
             "blocks": module("blocks", Blocks=object),
             "blocks_run": module("blocks_run", compare=None, setup=None,
                                  **read_out(PI05 / "blocks_run.py", {"add_split_options", "split_of"})),
             "layout": module("layout", handed_model=None, positions=None, **read_out(PI05 / "layout.py", {"LAYOUTS"})),
             "partition": module("partition", SmidWitness=Witness, StreamMasks=lambda path: Masks())}
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    ns = {"__name__": "replay_run_glue", "__file__": str(REPLAY)}
    try:
        exec(compile(REPLAY.read_text(), str(REPLAY), "exec"), ns)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    ns.update({"time": clock, "setup": lambda args: CTX, "handed_model": lambda model, observation, layout: model,
               "positions": lambda raw, observation, layout: (561, 561), "model_dtypes": lambda model: {"fake": "bf16"},
               "clock_state": lambda: {"cpu_khz": [2201600, 2201600, 2201600], "gpu_hz": 1300500000, "emc_hz": 3199000000},
               "check_clocks": lambda state, expected: True,
               "lifecycle_init": lambda replay, ctx, args: {"versions": 2, "alternating_inputs": args.alternating_inputs,
                                                            "refresh_restart": args.refresh_restart, "inputs": {"A": "the run's observation"},
                                                            "init_proof": {"A": {"versions_bitwise_equal": True, "graphs_bitwise_equal": True}}},
               "Replay": GlueReplay, "SelectReplay": GlueReplay, "OnlineReplay": GlueReplay})
    return ns


def tick_losses_of(window):
    """The window's losses in the later periods of a refresh ({period: ms}); none where the batch has none (before Step 6.4)."""
    return on.tick_losses(window) if hasattr(on, "tick_losses") else {}


def sequence_of(window):
    """The window's loss sequence as the loop takes it ({values, sha256, name}); None where the batch has none (before Step 6.5)."""
    if not hasattr(on, "sequence_values") or not on.window(window).get("sequence"):
        return None
    return {"values": on.sequence_values(window), "sha256": on.sequence_meta(window)["sha256"], "name": on.window(window)["sequence"]}


def expected(window, name, loss, append):
    """The loop's own rows for the window on a fresh world, the fake's version pool as the warm-up leaves it."""
    one, policy = of.World(REPLAY), policy_of(window)
    base = of.FakeReplay.__init__

    def moved(self, *args, **more):
        base(self, *args, **more)
        self.lifecycle["free"], self.lifecycle["published"] = [0], 1
    of.FakeReplay.__init__ = moved
    try:
        return one.run(policy, name, loss, refreshes=REFRESHES, lead_in=8, jitter=0.0, append=append,
                       release_every=None, refresh_release="after", tick_losses=tick_losses_of(window), loss_sequence=sequence_of(window))
    finally:
        of.FakeReplay.__init__ = base


def as_written(rows):
    return [[str(row[key]) for key in rows[0]] for row in rows]


def main_once(window, extra=(), replace=()):
    """main() on the window's options -> (its CSV files as lists of rows, None where there is no file; the summary; what
    it printed)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for f in ("witness.so", "smctrl.so"):
            (tmp / f).write_text("fake\n")
        argv = (["replay_run.py", "--checkpoint", str(tmp / "ckpt"), "--tokenizer", str(tmp / "tok"),
                 "--openpi-src", str(tmp / "openpi"), "--smctrl", str(tmp / "smctrl.so"), "--witness", str(tmp / "witness.so"),
                 "--out", str(tmp / "out")] + on.arguments(window) + ["--refreshes", str(REFRESHES), "--lead-in", "8"]
                + list(extra))
        for option, value in replace:
            ok(argv.count(option) == 1, f"{option} is once in the window's options")
            argv[argv.index(option) + 1] = value
        out = io.StringIO()
        old_argv, sys.argv = sys.argv, argv
        try:
            with contextlib.redirect_stdout(out):
                NS["main"]()
        finally:
            sys.argv = old_argv
        tag = "P" + period_of(window)
        files = {name: (list(csv.reader(open(tmp / "out" / f"{name}_{tag}.csv", newline=""))) if (tmp / "out" / f"{name}_{tag}.csv").exists() else None)
                 for name in ("periods", "leadin", "refreshes", "incomplete")}
        return files, json.loads((tmp / "out" / "summary_replay.json").read_text()), out.getvalue()


world = of.World(REPLAY)
NS = load()


def pick(*cells):
    """A window of the batch folder's own list (on.windows): the first of the (policy, X) cells the list has a window of,
    else the first window of the first cell's policy — so the test runs on whichever batch folder it is given (round 1's
    cells, round 2's repeats) with the same five roles: the fixed plan, quota, layers, full, and full with an append.
    None where the folder has no window of the policy (the role is then not run)."""
    for policy, loss in cells:
        found = [w["window"] for w in on.windows() if (w["policy"], w["loss_ms"]) == (policy, loss)]
        if found:
            return found[0]
    found = [w["window"] for w in on.windows() if w["policy"] == cells[0][0]]
    return found[0] if found else None


if hasattr(on, "SMOKES") and hasattr(on, "sequence_values"):   # Step 6.5's folder: a role a policy, on the batch's smoke windows
    smoke = {on.window(n)["policy"] + "/" + on.window(n)["append"]: n for n in on.SMOKES}
    FIXED, QUOTA, LAYERS, FULL, FULL_APPEND, FIXEDQ = (smoke.get(k) for k in ("fixed/none", "quota/none", "layers/none", "full/none", "full/R2", "fixedq/none"))
    DYNQ = None                            # Step 6.5's table does not carry it: main()'s refusal of it is read on Full's window
else:
    FIXED = pick(("fixed", "0"), ("fixed", "5"))
    QUOTA = pick(("quota", "10"), ("quota", "20"))
    LAYERS = pick(("layers", "10"))
    FULL = pick(("full", "20"), ("full", "15"), ("full", "10"))
    FULL_APPEND = pick(("full", "15"), ("full", "10"))
    FIXEDQ = pick(("fixedq", "0"))        # Step 6.4's folder: the fixed co-run quota (the user's B) ...
    DYNQ = pick(("dynq", "0"))            # ... and the dynamic one (the user's Full), with --tick-loss
ok(FIXED and FULL or (FIXEDQ and DYNQ) or (FIXEDQ and FULL),
   "the batch folder's list has the roles it runs (Step 6.2's: a fixed-plan window and a full-policy one; Step 6.4's: fixedq and dynq; Step 6.5.2's: fixedq and full)")
REFUSE = FIXED or FIXEDQ                  # the window the startup refusals are read on
LATER = DYNQ and tick_losses_of(DYNQ)     # Step 6.4's folder: the later periods' losses on the command line
SEQUENCE = sequence_of(FULL)              # Step 6.5's folder: the losses of every period from a file

print("the startup refusals, before anything runs")
argv_cases = [(REFUSE, ("--append", "none"), ("--append", "R2"), "--append R2|R3 takes --policy")]
if LATER:
    first = min(LATER)
    tick = on.arguments(REFUSE)[on.arguments(REFUSE).index("--tick-loss") + 1]
    for value in (f"{first - 1}:{LATER[first]:g}", f"{first}:-1", f"{first}:{LATER[first]:g},{first}:{LATER[first]:g}", f"{first}"):   # the first period; negative; twice; no loss
        argv_cases.append((REFUSE, ("--tick-loss", tick), ("--tick-loss", value), "--tick-loss takes t:X"))
if SEQUENCE:   # Step 6.5's folder: the sequence file's own refusals (loss_sequence, read at parse_args)
    seq = on.arguments(REFUSE)[on.arguments(REFUSE).index("--loss-sequence") + 1]
    argv_cases += [(REFUSE, ("--loss-sequence", seq), ("--loss-sequence", seq + "#x"), "--loss-sequence cannot be read"),
                   (REFUSE, ("--loss-sequence", seq), ("--loss-sequence", str(HERE / "online_fake.py")), "one non-negative number of ms a line")]
for window, old, new, phrase in argv_cases:
    argv = (["replay_run.py", "--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--out", "x"]
            + on.arguments(window) + ["--refreshes", str(REFRESHES), "--lead-in", "8"])
    argv[argv.index(old[0]) + 1] = new[1]
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            NS["parse_args"]()
        ok(False, f"{phrase} was not refused")
    except SystemExit as why:
        ok(phrase in str(why), f"refused as expected: {str(why)[:120]}")
finally_none = None

print("the Expert gate: a range the warm-up's job is not in stops the run with nothing timed")
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    (tmp / "w.so").write_text(""), (tmp / "s.so").write_text("")
    sys.argv = (["replay_run.py", "--checkpoint", "c", "--tokenizer", "t", "--openpi-src", "o", "--smctrl", str(tmp / "s.so"),
                 "--witness", str(tmp / "w.so"), "--out", str(tmp / "out")] + on.arguments(FULL or DYNQ)
                + ["--refreshes", str(REFRESHES), "--lead-in", "8", "--expect-expert-ms", "300,400"])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            NS["main"]()
        ok(False, "the gate did not refuse 300-400 ms")
    except SystemExit as why:
        ok("the Expert job took" in str(why) and "outside 300-400" in str(why), f"the gate refused: {str(why)[:140]}")
    ok(not (tmp / "out" / "summary_replay.json").exists() and not list((tmp / "out").glob("*.csv")),
      "nothing was timed or written behind the gate")

if LATER or SEQUENCE:   # a policy the table does not carry (6.4's has no menu table, 6.5's no dynq table): refused by main() at its startup checks, before anything is timed
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            files, doc, printed = main_once(DYNQ or FULL, replace=[("--policy", "full" if DYNQ else "dynq")])
        ok(False, "a policy the table does not carry: not refused")
    except SystemExit as why:
        ok("does not run on the tables" in str(why), f"a policy the table does not carry is refused before anything runs: {str(why)[:120]}")
if SEQUENCE:   # a file too short for the refreshes asked: main()'s own check, after the policy is loaded and before anything is timed
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            main_once(REFUSE, replace=[("--refreshes", "2000")])
        ok(False, "a sequence too short for the refreshes asked: not refused")
    except SystemExit as why:
        ok("has" in str(why) and "need at least" in str(why), f"a sequence too short for the refreshes asked is refused before anything is timed: {str(why)[:150]}")

print("main() end to end on real windows' options: the rows, the summary's keys and figures, the printed lines")
WINDOWS = tuple((w, a) for w, a in ((FIXED, "none"), (QUOTA, "none"), (LAYERS, "none"), (FULL, "none"), (FULL_APPEND, "R2"),
                                    (FIXEDQ, "none"), (DYNQ, "none")) if w)
if len(WINDOWS) < 5:
    print(f"  (this folder has {len(WINDOWS)} of the five roles)")
for window, append in WINDOWS:
    w, policy = on.window(window), policy_of(window)
    tag, key = "P" + period_of(window), "P=" + period_of(window)
    files, doc, printed = main_once(window, extra=("--expect-expert-ms", "150,160"), replace=[("--append", append)])
    _, rows, lead, refresh, incomplete, figures = expected(window, w["policy"], float(w["loss_ms"]), append)
    run = doc["runs"][key]
    for name, theirs in (("periods", rows), ("leadin", lead), ("refreshes", refresh)):
        written = files[name]
        ok(written is not None and written[1:] == as_written(theirs), f"{window}: {name}_{tag}.csv is the loop's rows, one for one ({len(theirs)} rows)")
        ok(written is not None and written[0] == list(theirs[0]), f"{window}: {name}_{tag}.csv's columns are the loop's keys")
    ok((files["incomplete"] is not None) == bool(incomplete), f"{window}: incomplete_{tag}.csv is written when and only when there are incomplete refreshes")
    if incomplete:
        ok(files["incomplete"][1:] == as_written(incomplete), f"{window}: incomplete_{tag}.csv is the loop's rows")
    ok(run["online"] == json.loads(json.dumps(figures)), f"{window}: the summary's online figures are the loop's, as JSON writes them")
    ok(run["lead_in_periods"] == len(lead) and run["periods"] == len(rows), f"{window}: the summary counts the rows")
    home = min(policy.plan_quotas)
    layer = next(e for e in policy.edges.values() if (e.i, e.j, e.q) == (1, 2, home))
    # the fake's period times are net of a period's modelled release overhead (at most 0.283 ms): the warm-up's median is the
    # table's time of a layer's period beside the job within that
    ok(abs(run["warm_up"]["expert_ms"]["median"] - layer.expert) < 0.3 and run["warm_up"]["by_execution"] == {f"co-run {home}/{8 - home}": run["warm_up"]["expert_ms"]},
      f"{window}: the warm-up's Expert job is the table's time of a layer's period under the plan's quota, beside it (by execution)")
    env = doc["environment"]
    ok(env["online"]["policy"] == w["policy"] and env["online"]["first_tick_loss_ms"] == float(w["loss_ms"])
       and env["online"].get("tick_losses_ms", {}) == {str(t): x for t, x in tick_losses_of(window).items()}
       and env["online"]["append"] == append and env["online"]["table_sha256"] == table_sha(window)
       and env["online"]["quotas_captured"] == quotas_of(window) and env["co_run"]["mode"] == "online" and env["plan"] == [1]
       and (SEQUENCE is None or (env["online"]["loss_sequence"]["name"] == sequence_of(window)["name"]
                                 and env["online"]["loss_sequence"]["sha256"] == sequence_of(window)["sha256"]
                                 and env["online"]["loss_sequence"]["periods"] == len(sequence_of(window)["values"]))),
       f"{window}: the environment names the policy, the loss, the append, the table's sha256, the quotas, the mode, the sequence")
    ok("the proof's coverage" in printed and "online: policy" in printed and "KV ready" in printed and "co-run online: policy" in printed
       and (SEQUENCE is None or "the loss sequence" in printed),
      f"{window}: the lines the driver and the checks read are printed")
    ok(doc["blocks"] == on.BLOCKS, f"{window}: the summary names the split's sub-blocks")
    if window == WINDOWS[0][0]:  # once: the keys against a stub window's (what the batch's check was validated on)
        with tempfile.TemporaryDirectory() as tmp:
            on_fixture.write(pathlib.Path(tmp) / window, window, refreshes=REFRESHES, log=False)
            stub = json.loads((pathlib.Path(tmp) / window / "summary_replay.json").read_text())
        stub_run = stub["runs"]["P=" + period_of(window)]
        ok(set(env) == set(stub["environment"]), f"the environment's keys are a stub window's: only main's {sorted(set(env) - set(stub['environment']))}, "
                                                 f"only the stub's {sorted(set(stub['environment']) - set(env))}")
        ok(set(run) == set(stub_run), f"the run's keys are a stub window's: only main's {sorted(set(run) - set(stub_run))}, "
                                      f"only the stub's {sorted(set(stub_run) - set(run))}")
        ok(set(run["online"]) == set(stub_run["online"]), "the online figures' keys are a stub window's")
        for key in ("online", "memory", "capture_seconds"):
            ok(key in env, f"the environment carries {key}")
        ok(set(env["online"]) == set(stub["environment"]["online"]), f"the environment's online block's keys are a stub window's: "
                                                                       f"only main's {sorted(set(env['online']) - set(stub['environment']['online']))}, "
                                                                       f"only the stub's {sorted(set(stub['environment']['online']) - set(env['online']))}")
        ok(set(env["co_run"]) == set(stub["environment"]["co_run"]), f"the environment's co_run keys are a stub window's: only main's "
                                                                        f"{sorted(set(env['co_run']) - set(stub['environment']['co_run']))}, "
                                                                        f"only the stub's {sorted(set(stub['environment']['co_run']) - set(env['co_run']))}")
print(f"test_online_glue.py: {checks} checks, pass")
