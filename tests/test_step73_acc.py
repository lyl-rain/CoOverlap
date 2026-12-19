"""Step 7.3 end to end on a fake GPU — the acceptance's wrapper and check over the REAL executor: replay_run.py's main(),
its loop and its executor (OnlineReplay's period, period_as and proof, the life cycle's methods as written — the whole
module exec'd once with fakes for what needs a model, the witness library and the board, as tests/test_step653_e2e.py
has them) on tests/online_gpu_fake.py's fake GPU with the graphs of all seven quotas; around it acc_run.py — the batch's
wrapper that logs every capture and, after the timed replays, sets every quota's graphs beside the unmasked ones — and
the batch's own acc.py reading the window back: its own rows must hold for both smoke windows (m3's rows need a real
board), and a fault put into the summary's acceptance block, into the proof or into the rows must be refused by its row.

What is faked beyond Step 6.5.3's harness: the seven quotas' times (invented), the device memory (a counter the fake
capture methods raise), and the three comparisons of blocks_run.py — their real source is checked apart (their names,
what they return), the fakes report what the test tells them to.

Before the windows: the capture log — the wrapper's hooks around blocks.Blocks's capture methods and Replay._capture_job,
driven in the order OnlineReplay.__init__ calls them, counted as acc_run.capture_summary counts them (266 VLM graphs, 14
Expert step graphs, 14 job graphs of the quotas; 40 graphs and 2 job graphs unmasked).

Usage: test_step73_acc.py [path to replay_run.py] [the batch folder]"""
import argparse
import ast
import contextlib
import csv
import io
import json
import os
import pathlib
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
REPLAY = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "pi05" / "replay_run.py"
BATCH = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parent / "results" / "20261218-step73-acceptance"
sys.path.insert(0, str(BATCH))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPLAY.parent))
import acc  # noqa: E402
import acc_run  # noqa: E402
import online_fake as of  # noqa: E402
import online_gpu_fake as gpu  # noqa: E402

checks = 0
TRACE = bool(os.environ.get("E2E_TRACE"))       # every check printed
PI05 = REPLAY.parent
MIB = 2 ** 20


def ok(cond, what):
    global checks
    checks += 1
    if TRACE:
        print(f"  [{checks}] {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        raise SystemExit(f"FAIL after {checks} checks: {what}")


# ---- the fake GPU's seven quotas: invented times -----------------------------------------------------------------

gpu.FACTOR.update({4: 1.6, 5: 1.35, 6: 1.2, 7: 1.1})
gpu.EXPERT.update({1: 150.0, 2: 155.0, 4: 165.0, 5: 160.0, 6: 157.0, 7: 154.0})   # 2/6: 155 and 3/5: 161 — inside the windows' own gates
gpu.VLM_SMS = {q: gpu.sms_of(range(q)) for q in range(1, 8)}
gpu.EXPERT_SMS = {q: gpu.sms_of(range(q, 8)) for q in range(1, 8)}
gpu.reserved = [0]            # the device memory torch's allocator holds: every fake capture takes its graph's pool
POOL = {"siglip": 30 * MIB, "expert": 12 * MIB, "job": 8 * MIB, "layer": 20 * MIB}
UNEQUAL = set()               # what the fakes report not bitwise equal: ("layer", name, quota), ("chain", quota), ("xt", version, build, read)


# ---- the fake torch: the fake GPU's streams and events, the glue test's device and fakes -----------------------------

class NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeTensor:
    """What the tool reads of a tensor on this path: its shape."""

    def __init__(self, *shape):
        self.shape = list(shape)

    def copy_(self, other):
        return self

    def clone(self):
        return FakeTensor(*self.shape)

    def dim(self):
        return len(self.shape)


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def read_out(path, names, extra=None):
    """Functions and constants of a module, read out of its source (the module imports torch)."""
    source, namespace = path.read_text(), {"argparse": argparse, **(extra or {})}
    parts = [ast.get_source_segment(source, n) for n in ast.parse(source).body
             if (isinstance(n, ast.FunctionDef) and n.name in names)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    ok(len(parts) == len(names), f"{path.name}: the functions and constants {sorted(names)} are all found")
    exec("\n\n".join(parts), namespace)
    return namespace


class CaptureBlocks:
    """blocks.Blocks's three capture methods with their real signatures, on the fake GPU: each captured graph takes a
    pool from the fake allocator (the Expert's step graph and the job graphs their own sizes)."""

    def __init__(self, names):
        self.names, self.sets = names, {}

    def capture(self, key=None, stream=None, witness=None, warmups=3):
        self.sets[key] = {name: self._capture(name, stream, witness) for name in self.names}
        return self.sets[key]

    def capture_block(self, name, key, stream, witness=None, warmups=3):
        self.sets[key] = {name: self._capture(name, stream, witness)}
        return self.sets[key][name]

    def _capture(self, name, stream, witness):
        gpu.reserved[0] += POOL["siglip" if name == "siglip" else "expert" if name == "expert" else "layer"]
        return {"graph": gpu.Graph(1.0, range(16), gpu.Seen()), "seen": gpu.Seen()}


def fake_compare(reference, got):
    return {"bitwise_equal": True, "max_abs_diff": 0.0}


def fake_compare_states(reference, got):
    """The unmasked build's state beside another build's: unequal when the test says so for the quota it was built under."""
    unequal = got.build is not None and ("chain", got.build[1]) in UNEQUAL
    return {"bitwise_equal": not unequal, "max_abs_diff": 0.25 if unequal else 0.0, "tensors_compared": len(reference),
            "differing": ["key_3"] if unequal else []}


def fake_same_output(blocks, name, key):
    """blocks_run.same_output's question on the fake GPU: the graph of set `key` beside the base graph, from one state."""
    before = blocks.snapshot()
    blocks.replay_block(name)
    base = blocks.snapshot()
    blocks.restore(before)
    blocks.replay_block(name, key)
    unequal = ("layer", name, key[1]) in UNEQUAL
    return {"bitwise_equal": not unequal, "max_abs_diff": 0.25 if unequal else 0.0, "tensors_compared": 57,
            "differing": ["hidden_1"] if unequal else []}


CTX = {"commit": "fake", "cfg": types.SimpleNamespace(layout="vlash", action_horizon=50), "model": "the model",
       "observation": "the observation", "n_tokens": 49, "noise": "the noise", "load_seconds": {"model": 1.0}}


class Masks:
    tpcs = 8


class Witness:
    def __init__(self, *args):
        pass


def sleep(seconds):
    gpu.now[0] += round(seconds * 1e9)


def load():
    """replay_run.py exec'd whole, with fakes for torch, the model, the witness library and the clocks — its own classes
    kept: the executor and the loop run as written -> its namespace."""
    clock = types.SimpleNamespace(perf_counter_ns=lambda: gpu.now[0], perf_counter=lambda: gpu.now[0] / 1e9, sleep=sleep)
    cuda = types.SimpleNamespace(get_device_properties=lambda index: types.SimpleNamespace(
                                     name="NVIDIA Jetson AGX Orin Developer Kit", multi_processor_count=16, total_memory=34 * 2**30),
                                 get_device_name=lambda index: "NVIDIA Jetson AGX Orin Developer Kit",
                                 max_memory_allocated=lambda: 8 * 2**30, max_memory_reserved=lambda: 9 * 2**30,
                                 memory_allocated=lambda: gpu.reserved[0], memory_reserved=lambda: gpu.reserved[0],
                                 memory_snapshot=lambda: [{"segment_pool_id": [0, 0], "total_size": 2 * 2 ** 30, "blocks": [{"size": 2 ** 30, "state": "active_allocated"}, {"size": 2 ** 30, "state": "inactive"}]},
                                                          {"segment_pool_id": [0, 7], "total_size": 512 * 2 ** 20, "blocks": [{"size": 64 * 2 ** 20, "state": "active_allocated"}]}],
                                 stream=gpu.InStream, Event=gpu.Event, synchronize=lambda: None, current_stream=lambda: gpu.streams[0])
    fakes = {"torch": module("torch", __version__="0.0+fake", no_grad=NoGrad, cuda=cuda, tensor=of.FakeTensor, quantile=of.quantile,
                             float64="f64", equal=lambda a, b: True),
             "pi05_ref": module("pi05_ref"),
             "blocks": module("blocks", Blocks=CaptureBlocks),
             "blocks_run": module("blocks_run", compare=fake_compare, compare_states=fake_compare_states, same_output=fake_same_output,
                                  setup=None, **read_out(PI05 / "blocks_run.py", {"add_split_options", "split_of"})),
             "layout": module("layout", handed_model=None, positions=None, **read_out(PI05 / "layout.py", {"LAYOUTS"})),
             "partition": module("partition", SmidWitness=lambda *a, **k: gpu.Witness(), StreamMasks=lambda path: Masks())}
    sys.modules.update(fakes)                      # they stay: the wrapper reaches blocks_run's comparisons through them
    ns = {"__name__": "replay_run_step73", "__file__": str(REPLAY)}
    exec(compile(REPLAY.read_text(), str(REPLAY), "exec"), ns)
    ns["_RealOnlineReplay"] = ns["OnlineReplay"]     # main() is given a prepared instance below; the class stays reachable
    ns.update(compare_states=fake_compare_states, same_output=fake_same_output)   # the fakes stand in for the comparisons
    ns.update({"time": clock, "setup": lambda args: CTX, "handed_model": lambda model, observation, layout: model,
               "positions": lambda raw, observation, layout: (561, 561), "model_dtypes": lambda model: {"fake": "bf16"},
               "clock_state": lambda: {"cpu_khz": [2201600, 2201600, 2201600], "gpu_hz": 1300500000, "emc_hz": 3199000000},
               "check_clocks": lambda state, expected: True,
               "lifecycle_init": lambda replay, ctx, args: {"versions": 2, "alternating_inputs": args.alternating_inputs,
                                                            "refresh_restart": args.refresh_restart, "inputs": {"A": "the run's observation"},
                                                            "init_proof": {"A": {"versions_bitwise_equal": True, "graphs_bitwise_equal": True}}}})
    # the job graphs on the fake GPU: the class's own method needs torch.cuda.CUDAGraph; the fake takes a pool and returns a graph
    def job(self, stream, witness, version_blocks=None):
        gpu.reserved[0] += POOL["job"]
        return {"graph": gpu.Graph(1.0, range(16), gpu.Seen()), "seen": gpu.Seen()}
    ns["Replay"]._capture_job = job
    return ns


class State(dict):
    """A state as blocks.Blocks.state() gives it, with the set key of the graphs last replayed into it."""

    build = None


class StateBlocks(gpu.Blocks):
    """The fake GPU's graph sets with what the comparisons and the chain build read of a Blocks object: the fixed
    buffers of blocks.Blocks.state() (hidden_0..18, cos, sin, x_t, v_t, key_i, value_i) and replay_plan."""

    def state(self):
        tensors = {f"hidden_{i}": FakeTensor() for i in range(19)}
        tensors.update(cos=FakeTensor(), sin=FakeTensor(), x_t=self.x_t, v_t=FakeTensor())
        for i in range(18):
            tensors[f"key_{i}"], tensors[f"value_{i}"] = FakeTensor(), FakeTensor()
        one = State(tensors)
        one.build = getattr(self, "build", None)
        return one

    def snapshot(self):
        return self.state()

    def restore(self, snapshot):
        return None

    def replay_plan(self, plan, noise=None):
        for name, key in plan:
            self.replay_block(name, key)
        self.build = plan[-1][1] if plan else None
        return self.x_t


def replay_of(ns, quotas, home):
    """The module's own OnlineReplay (uninitialised) with the harness's attributes on the fake GPU: the split's 19
    sub-blocks, every quota's graphs beside the unmasked ones, two life-cycle versions; and what the tool reads of the
    model's objects on this path (as tests/test_step653_e2e.py)."""
    real = gpu.Blocks
    gpu.Blocks = StateBlocks
    try:
        made = gpu.make(quotas=quotas, lifecycle=True, home=home)
    finally:
        gpu.Blocks = real
    r = ns["_RealOnlineReplay"].__new__(ns["_RealOnlineReplay"])
    r.__dict__.update(made.__dict__)
    r.lifecycle = {"published": 0, "building": None, "free": [1], "reader_done": {}, "version_input": {0: "A", 1: "A"}, "inputs": False,
                   "references": {"A": FakeTensor()}, "observations": {"A": CTX["observation"]}, "init_proof": {}}
    for side in list(r.versions) + [r.vlm, r.expert]:
        side.model = types.SimpleNamespace(_preprocess_observation=lambda observation, train=False: ([], None, FakeTensor(), None, None))
        side.images, side.lang_tokens = [], FakeTensor()
        side.x_t, side.timestep, side.times = FakeTensor(), FakeTensor(), [FakeTensor() for _ in range(r.steps)]
    r.expert_key = ("expert", home)
    r.prefix_positions = {"vlm": 561, "expert": 561}
    for q in quotas:     # the Expert's step graphs under each quota, as the job check and the sides name them
        r.expert.sets[("expert", q)] = {"expert": {"graph": gpu.Graph(14.0, gpu.EXPERT_SMS[q]), "seen": gpu.Seen()}}
        for version in r.versions:
            version.sets[("expert", q)] = {"expert": {"graph": gpu.Graph(14.0, gpu.EXPERT_SMS[q]), "seen": gpu.Seen()}}
    r.expert.sets[None]["expert"] = {"graph": gpu.Graph(14.0, range(16)), "seen": gpu.Seen()}
    r.job_check = lambda: True
    r.frozen_input = lambda: [{"object": 0}]
    r.check_frozen = lambda computed: ok(computed == 561, "the graphs froze the 561 positions the summary names")
    return r


def capture_like_the_constructor(ns, names):
    """The capture calls of Replay.__init__ (the serial mode's graphs and job graphs) and OnlineReplay.__init__ (every
    sub-block's graph and the Expert's step graph under each quota, a job graph a version), in their order."""
    Blocks, Replay, stream = ns["Blocks"], ns["Replay"], gpu.Stream()
    holder = types.SimpleNamespace(expert=None)
    versions = [Blocks(names + ["expert"]), Blocks(names + ["expert"])]     # Blocks.names: the prefix and the Expert's step graph
    holder.expert = versions[0]
    for version in versions:
        version.capture(witness=None)
    for version in versions:
        Replay._capture_job(holder, stream, None, version)
    for q in range(1, 8):
        for version in versions:
            for name in names:
                version.capture_block(name, (name, q), stream, witness=None)
            version.capture_block("expert", ("expert", q), stream, witness=None)
        for version in versions:
            Replay._capture_job(holder, stream, None, version)
    return versions


def reset():
    """Nothing logged, nothing kept: in place — the hooks hold these very objects."""
    acc_run.STATE["log"].clear()
    acc_run.STATE["seen"].clear()
    acc_run.STATE["memory"].clear()
    acc_run.STATE["replay"], acc_run.STATE["key"][0] = None, None
    gpu.reserved[0] = 0
    UNEQUAL.clear()


def run_window(ns, window, refreshes=8):
    """The wrapper's own run() on the window's options, main() on the fake GPU -> (the folder; what it printed)."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="step73-e2e-"))
    for f in ("witness.so", "smctrl.so"):
        (tmp / f).write_text("fake\n")
    options = acc.arguments(window)
    ok(options[:3] == ["--acc-tables", ",".join(str(acc.table(x["table"])) for x in acc.windows()), "--"],
       f"{window}: the options start with both tables and the separator")
    argv = (["--checkpoint", str(tmp / "ckpt"), "--tokenizer", str(tmp / "tok"),
             "--openpi-src", str(tmp / "openpi"), "--smctrl", str(tmp / "smctrl.so"), "--witness", str(tmp / "witness.so"),
             "--out", str(tmp / "out")] + options[3:] + ["--refreshes", str(refreshes), "--lead-in", "8", "--expect-expert-ms",
                                                         f"{acc.window(window)['gate_lo']},{acc.window(window)['gate_hi']}"])
    one = acc.policy(window)
    gpu.now[0] = 0
    r = replay_of(ns, range(1, 8), min(one.plan_quotas))
    ns["OnlineReplay"] = lambda *args, **more: acc_run.remember(r) or r   # what main() builds: the one prepared on the fake GPU
    out = io.StringIO()
    old_argv, sys.argv = sys.argv, argv
    try:
        with contextlib.redirect_stdout(out):
            acc_run.run(["--acc-tables", ",".join(str(acc.table(x["table"])) for x in acc.windows()), "--"] + argv, ns, ns["main"])
    finally:
        sys.argv = old_argv
    return tmp / "out", out.getvalue()


def read_rows(folder, kind):
    return list(csv.DictReader(open(folder / f"{kind}_P188.csv")))


def write_rows(folder, kind, rows):
    with open(folder / f"{kind}_P188.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def own_failed(folder, window):
    """The batch's check on a window: the names of ITS OWN rows that do not hold (m3's rows need a real board)."""
    _, failed, _ = acc.check(folder, window)
    return [name for name in dict.fromkeys(r[1] for r in failed) if name in acc.OWN]


def main():
    gpu.classes_from(REPLAY.read_text())     # the harness's make() builds its instance of the executor class
    ns = load()
    ok([w["window"] for w in acc.windows()] == ["s73-Smoke1", "s73-Smoke2"], "the batch folder's list holds the two smoke windows")
    ok(all(acc.quotas(w["window"]) == [3] for w in acc.windows()[:1]) and acc.quotas("s73-Smoke2") == list(range(1, 8)),
       "Smoke-1's table launches quota 3 only, Smoke-2's every quota")
    # the comparisons the wrapper uses, as blocks_run.py has them (the e2e fakes stand in for their tensor work)
    real = read_out(PI05 / "blocks_run.py", {"compare", "compare_states", "same_output"}, {"torch": module("torch", equal=lambda a, b: True)})

    class Tensor:
        def detach(self):
            return self

        def float(self):
            return self

        def clone(self):
            return self

        def __sub__(self, other):
            return self

        def abs(self):
            return self

        def max(self):
            return 0.0

    class OneBlock:
        def snapshot(self):
            return {"a": Tensor()}

        def restore(self, snapshot):
            return None

        def state(self):
            return {"a": Tensor()}

        def replay_block(self, name, key=None):
            return None

    ok(set(real["compare"](Tensor(), Tensor())) == {"bitwise_equal", "max_abs_diff"} and set(
        real["compare_states"]({"a": Tensor()}, {"a": Tensor()})) == {"bitwise_equal", "max_abs_diff", "tensors_compared", "differing"}
       and set(real["same_output"](OneBlock(), "pg0", ("pg0", 3))) == {"bitwise_equal", "max_abs_diff", "tensors_compared", "differing"},
       "compare, compare_states and same_output are blocks_run.py's and return what acc_run.py reads")
    # ---- the capture log: counted as the check reads it
    print("the wrapper's capture log, driven as OnlineReplay.__init__ captures:")
    reset()
    acc_run.install(ns)
    versions = capture_like_the_constructor(ns, list(gpu.NAMES))
    log = acc_run.capture_summary(types.SimpleNamespace(versions=versions, vlm=versions[1], expert=versions[0], lifecycle={}),
                                  pathlib.Path(tempfile.mkdtemp(prefix="step73-log-")))
    ok(log["graphs"] == acc.COUNTS, f"the log counts {log['graphs']}")
    ok(log["quotas"] == list(range(1, 8)) and log["versions"] == 2, f"seven quotas, two versions: {log['quotas']}, {log['versions']}")
    ok(all(log["by_quota"][str(q)]["vlm"]["graphs"] == 38 and log["by_quota"][str(q)]["expert"]["graphs"] == 2
           and log["by_quota"][str(q)]["job"]["graphs"] == 2 and log["by_quota"][str(q)]["versions"] == [0, 1] for q in range(1, 8)),
       "each quota: 38 VLM graphs, 2 Expert step graphs, 2 job graphs, both versions")
    ok(log["by_quota"]["3"]["vlm"]["reserved_bytes"] == 2 * (30 + 18 * 20) * MIB and log["by_quota"]["3"]["expert"]["reserved_bytes"] == 2 * 12 * MIB
       and log["by_quota"]["3"]["job"]["reserved_bytes"] == 2 * 8 * MIB and log["by_quota"]["serial"]["job"]["graphs"] == 2
       and log["by_quota"]["serial"]["vlm"]["reserved_bytes"] == 2 * (30 + 18 * 20) * MIB,
       "each graph's pool is counted where it was taken (the job graphs of the side last captured)")
    want_gib = 8 * (2 * (30 + 18 * 20) + 2 * 12 + 2 * 8) * MIB / 2 ** 30       # seven quotas and the serial side alike
    ok(abs(log["memory_gib"]["reserved_of_the_graphs"] - want_gib) < 1e-9 and abs(log["memory_gib"]["reserved_at_first_capture"]) < 1e-12,
       f"the graphs hold {log['memory_gib']['reserved_of_the_graphs']:.4f} GiB of the fake allocator (wanted {want_gib:.4f})")
    ok(acc_run.capture_summary(None, pathlib.Path(".")) is None, "no replay, no capture summary")
    reset()
    ok(acc_run.capture_summary(types.SimpleNamespace(versions=[]), pathlib.Path(".")) is None, "nothing logged, no capture summary")
    # ---- the two windows on the fake GPU
    print("acc_run.py's run() and replay_run.py's main() with the real executor on the fake GPU, the graphs of quotas 1–7:")
    ran = {}
    for window in (w["window"] for w in acc.windows()):
        reset()
        acc_run.install(ns)
        capture_like_the_constructor(ns, list(gpu.NAMES))       # the constructor's captures, logged for this window
        folder, printed = run_window(ns, window)
        summary = json.load(open(folder / "summary_replay.json"))
        env, acc_block = summary["environment"], summary["environment"].get("acceptance") or {}
        ok(bool(acc_block) and set(acc_block) == {"capture", "outputs", "decision", "memory", "seconds"}, f"{window}: the summary's environment carries the acceptance block")
        end = acc_block["memory"]
        ok(abs(end["graph_pools_gib"] - 0.5) < 1e-9 and abs(end["graph_pools_live_gib"] - 64 / 1024) < 1e-9 and end["graph_pool_segments"] == 1
           and abs(end["other_segments_gib"] - 2) < 1e-9 and abs(end["other_live_gib"] - 1) < 1e-9 and abs(end["cache"] if "cache" in end else (end["other_segments_gib"] - end["other_live_gib"]) - 1) < 1e-9,
           f"{window}: the allocator's segments at the end, split into the graphs' pools (0.5 GiB in 1 segment) and the rest (2 GiB, 1 GiB live)")
        bad = own_failed(folder, window)
        ok(not bad, f"{window}: the batch's own rows hold on what the real executor and the wrapper wrote on the fake GPU (failed: {bad})")
        rows = read_rows(folder, "periods")
        ok(len(rows) > 0 and all(r["xt_ok"] == "True" for r in rows), f"{window}: {len(rows)} counted periods, every reader's x_t equal")
        quotas_run = sorted({int(r["vlm_tpcs"]) for r in rows if r["status"] == "RUN"})
        ok(set(quotas_run) <= {3, 8} if window == "s73-Smoke1" else set(quotas_run) <= set(range(1, 9)),
           f"{window}: the periods ran under VLM TPCs {quotas_run}, as its table allows")
        outputs = acc_block["outputs"]
        n_layers = sum(len(x["per_block"]) for per in outputs["layers"].values() for x in per.values())
        n_x = sum(len(reads) for per in outputs["x_t"].values() for reads in per.values())
        ok(n_layers == 266 and n_x == 128 and all(len(per) == 7 for per in outputs["layers"].values())
           and set(outputs["x_t"]["0"]) == {"unmasked", *[str(q) for q in range(1, 8)]} and set(outputs["x_t"]["0"]["3"]) == {"serial", *[str(q) for q in range(1, 8)]},
           f"{window}: the wrapper compared {n_layers} sub-block graphs and {n_x} reader x_t values, both versions")
        ok(acc_block["capture"]["graphs"] == acc.COUNTS and (folder / "acc_capture.csv").exists()
           and sum(1 for _ in open(folder / "acc_capture.csv")) == 1 + sum(acc.COUNTS.values()) + 2 + 7 * 2 * 20,   # the header, the graphs and job graphs, 2 unmasked sets, 280 capture_block calls
           f"{window}: the capture log and its CSV: {acc_block['capture']['graphs']}")
        ok(set(acc_block["decision"]["tables"]) == {w["table"] for w in acc.windows()} and all(
            t["n"] == 19 * len(acc_run.DELAYS) * acc_run.REPEATS for t in acc_block["decision"]["tables"].values()),
           f"{window}: one lookup's time in each of the two tables, from every prefix at every delay")
        ok(acc_block["decision"]["tables"][acc.window(window)["table"]]["along_the_plan"] == acc.nominal(acc.policy(window))["edges"],
           f"{window}: the lookups walk the table's own plan when nothing is lost")
        ok("witness of the 3 side" in printed and "the proof's coverage" in printed, f"{window}: the witness lines are printed")
        ran[window] = folder
        print(f"  {window} ({acc.window(window)['scheme']}): {len(rows)} counted periods, VLM TPCs {quotas_run}, the wrapper's checks {acc_block['seconds']} s on the fake clock")
    # ---- a fault the wrapper records is refused by the check
    print("a fault in what the wrapper records, and faults put into the window's records: each refused by its row")
    reset()
    acc_run.install(ns)
    capture_like_the_constructor(ns, list(gpu.NAMES))
    UNEQUAL.add(("layer", "pg7", 5))
    folder, _ = run_window(ns, "s73-Smoke2")
    bad = own_failed(folder, "s73-Smoke2")
    ok("验收 4" in bad, f"a sub-block's quota graph not bitwise equal to the base graph is refused by 验收 4 (failed: {bad})")
    reset()
    acc_run.install(ns)
    capture_like_the_constructor(ns, list(gpu.NAMES))
    UNEQUAL.add(("chain", 2))
    folder, _ = run_window(ns, "s73-Smoke2")
    bad = own_failed(folder, "s73-Smoke2")
    ok("验收 4" in bad, f"a refresh built under a quota not bitwise equal to the unmasked build is refused by 验收 4 (failed: {bad})")
    faults = [  # (what is altered, where) -> the row that must refuse it
        (("acceptance", "outputs", "x_t", "0", "3", "serial"), "bitwise_equal", False, "验收 4"),
        (("acceptance", "outputs", "x_t", "1", "unmasked", "6"), "bitwise_equal", False, "验收 4"),
        (("acceptance", "outputs", "layers", "1", "1", "bitwise_equal"), None, False, "验收 4"),
        (("acceptance", "capture", "graphs", "masked_vlm"), None, 260, "验收 1"),
        (("acceptance", "capture", "by_quota", "4", "job", "graphs"), None, 1, "验收 1"),
        (("co_run", "proof", "coverage", "masked_vlm_graphs"), None, 260, "验收 1"),
        (("co_run", "proof", "sides", "5", "sms", "pg3"), None, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20], "验收 2"),
        (("co_run", "proof", "sides", "2", "versions", "1", "sms", "siglip"), None, [0, 1, 2], "验收 2"),
        (("co_run", "proof", "sides", "6", "sms", "expert"), None, list(range(16)), "验收 3"),
        (("co_run", "proof", "sides", "4", "expert_sms"), None, list(range(16)), "验收 3"),
        (("online", "quotas_captured"), None, [1, 2], "验收 1"),
        (("online", "menu_quotas"), None, [1, 2], "执行方式"),
        (("online", "table_sha256"), None, "0" * 64, "执行方式"),
        (("lifecycle", "init_proof", "A", "graphs_bitwise_equal"), None, False, "验收 4"),
        (("expert_job_equal_to_steps",), None, False, "验收 1"),
        (("acceptance",), None, None, "执行方式"),
    ]
    folder = ran["s73-Smoke2"]
    path = folder / "summary_replay.json"
    text = path.read_text()
    doc = json.loads(text)
    for keys, leaf, value, want in faults:
        doc = json.loads(text)
        at = doc["environment"]
        for k in keys[:-1] if leaf is None else keys:
            at = at[k]
        if leaf is None:
            at[keys[-1]] = value
        else:
            at[leaf] = value
        path.write_text(json.dumps(doc))
        bad = own_failed(folder, "s73-Smoke2")
        ok(want in bad, f"the summary's {'.'.join(keys)}{'.' + leaf if leaf else ''} altered is refused by {want} (failed: {bad})")
    path.write_text(text)             # the summary as the wrapper wrote it
    periods, lead, refresh = read_rows(folder, "periods"), read_rows(folder, "leadin"), read_rows(folder, "refreshes")
    run_period = next(r for r in periods if r["status"] == "RUN")
    row_faults = [  # (the rows, what is altered) -> the row that must refuse it
        (("periods", "xt_ok", "False", run_period["period"]), "验收 4"),
        (("leadin", "xt_ok", "False", lead[0]["period"]), "验收 4"),
        (("periods", "decision_ms", "2.0", run_period["period"]), "验收 7"),
        (("periods", "edge", "0-19/SigLIP+18/7/Fixed", run_period["period"]), "每拍按表执行"),
        (("periods", "origin", "forced", run_period["period"]), "每拍按表执行"),
        (("periods", "expert_tpcs", "8", run_period["period"]), "每拍按表执行"),
        (("periods", "build_version", run_period["reader_version"], run_period["period"]), "验收 6"),
        (("refreshes", "build_version", refresh[1]["build_version"], refresh[0]["refresh"]), "验收 6"),
        (("refreshes", "layers", "17", refresh[0]["refresh"]), "原计划与刷新"),
    ]
    for (kind, column, value, which), want in row_faults:
        rows = {"periods": [dict(r) for r in periods], "leadin": [dict(r) for r in lead], "refreshes": [dict(r) for r in refresh]}
        victim = next(r for r in rows[kind] if r["refresh" if kind == "refreshes" else "period"] == which)
        victim[column] = value
        write_rows(folder, kind, rows[kind])
        bad = own_failed(folder, "s73-Smoke2")
        ok(want in bad, f"{kind}: {column} altered in row {which} is refused by {want} (failed: {bad})")
        write_rows(folder, kind, {"periods": periods, "leadin": lead, "refreshes": refresh}[kind])
    ok(not own_failed(folder, "s73-Smoke2"), "the records as the executor and the wrapper wrote them pass again")
    # the lookup's time is measured, not only recorded: two tables, the restricted one no slower to read than the full one
    lookups = json.loads(text)["environment"]["acceptance"]["decision"]["tables"]
    ok(all(t["median_us"] > 0 for t in lookups.values()), f"one lookup's own time: " + ", ".join(f"{k}: {v['median_us']:.1f} µs" for k, v in lookups.items()))
    print(f"test_step73_acc.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
