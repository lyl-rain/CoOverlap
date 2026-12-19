"""Step 6.5.2 end to end on a fake GPU — Step 6.5's test_step65_e2e.py over this batch's windows: main() of replay_run.py,
its loop and its REAL executor — the whole module exec'd
once, OnlineReplay's period, period_as and proof and the life-cycle methods as written — on tests/online_gpu_fake.py's
fake GPU (streams whose work runs side by side on a virtual clock, events the host sees completed once the clock has
passed them; the host's sleep moves that clock), with fakes only for what needs a model, the witness library and the
board (as tests/test_online_glue.py has them). Four windows, one a round's sequence (the batch's smoke windows), and
the batch's three TEST windows — sequences built so that the loop gives its first counted refresh up: after two layers,
after an appended layer, with nothing advanced (Step 6.5.1's tests; Step 6.5's batch had no such window, and its check
refused the windows in which a refresh was given up): the window main() writes is then read by the batch's own check (the
batch folder's on.py): its own rows must hold — among them the row of the loss sequence and the row of every refresh's
work with the layers conserved — and a fault put into the sequence's columns or into the layers must be refused by its row.

Why this test before the batch (as Steps 6.3's and 6.4's): the loop's own tests run a fake replay and the entry point's
test fakes the replay object, so nothing else runs the loop over the real executor with a loss in every period read
from a file — where the real executor runs, by the frozen table's decision at each period's delay, every path of the
policies: the plan's edge over the limit, fewer layers, another quota, a serial period, a pause, the append, and a
refresh given up as stuck. The fake GPU's times are invented, so the path is whatever the frozen table decides on them: the check reads
each period against the table at that period's own (prefix, d), and the sequence row against the file, period by period.

Usage: test_step652_e2e.py [path to replay_run.py] [the batch folder]"""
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
BATCH = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parent / "results" / "20261218-step652-l3"
sys.path.insert(0, str(BATCH))
sys.path.insert(0, str(HERE))
import on  # noqa: E402
import on_fixture  # noqa: E402
import online_fake as of  # noqa: E402
import online_gpu_fake as gpu  # noqa: E402

checks = 0
TRACE = bool(os.environ.get("E2E_TRACE"))       # every check printed


def ok(cond, what):
    global checks
    checks += 1
    if TRACE:
        print(f"  [{checks}] {'ok  ' if cond else 'FAIL'} {what}")
    if not cond:
        raise SystemExit(f"FAIL after {checks} checks: {what}")


PI05 = REPLAY.parent
REFRESHES = 12
# the fake GPU's warm-up Expert job beside a sub-block under the plan's quota is EXPERT[2] = 170 ms (invented): the gate
# is set around it; the board's is 154.6 (Step 6.2's gate 150-160)
GATE = "165,175"


# ---- the fake torch: the fake GPU's streams and events, the glue test's device and fakes ---------------------------------

class NoGrad:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeTensor:
    """What the tool reads of a tensor on this path: its shape (frozen_input is shimmed; the Expert's buffers take copies)."""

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


def sleep(seconds):
    """The host's sleep on the fake GPU's clock: the clock goes forward by exactly the time asked for."""
    gpu.now[0] += round(seconds * 1e9)


def load():
    """replay_run.py exec'd whole, with fakes for torch, the model, the witness library and the clocks — its own classes
    kept: the executor and the loop run as written -> its namespace."""
    clock = types.SimpleNamespace(perf_counter_ns=lambda: gpu.now[0], perf_counter=lambda: gpu.now[0] / 1e9, sleep=sleep)
    cuda = types.SimpleNamespace(get_device_properties=lambda index: types.SimpleNamespace(
                                     name="NVIDIA Jetson AGX Orin Developer Kit", multi_processor_count=16, total_memory=34 * 2**30),
                                 get_device_name=lambda index: "NVIDIA Jetson AGX Orin Developer Kit",
                                 max_memory_allocated=lambda: 8 * 2**30, max_memory_reserved=lambda: 9 * 2**30,
                                 stream=gpu.InStream, Event=gpu.Event, synchronize=lambda: None, current_stream=lambda: gpu.streams[0])
    fakes = {"torch": module("torch", __version__="0.0+fake", no_grad=NoGrad, cuda=cuda, tensor=of.FakeTensor, quantile=of.quantile,
                             float64="f64", equal=lambda a, b: True),
             "pi05_ref": module("pi05_ref"),
             "blocks": module("blocks", Blocks=object),
             "blocks_run": module("blocks_run", compare=None, setup=None,
                                  **read_out(PI05 / "blocks_run.py", {"add_split_options", "split_of"})),
             "layout": module("layout", handed_model=None, positions=None, **read_out(PI05 / "layout.py", {"LAYOUTS"})),
             "partition": module("partition", SmidWitness=lambda *a, **k: gpu.Witness(), StreamMasks=lambda path: Masks())}
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    ns = {"__name__": "replay_run_e2e", "__file__": str(REPLAY)}
    try:
        exec(compile(REPLAY.read_text(), str(REPLAY), "exec"), ns)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    ns["_RealOnlineReplay"] = ns["OnlineReplay"]     # main() is given a prepared instance below; the class stays reachable
    ns.update({"time": clock, "setup": lambda args: CTX, "handed_model": lambda model, observation, layout: model,
               "positions": lambda raw, observation, layout: (561, 561), "model_dtypes": lambda model: {"fake": "bf16"},
               "clock_state": lambda: {"cpu_khz": [2201600, 2201600, 2201600], "gpu_hz": 1300500000, "emc_hz": 3199000000},
               "check_clocks": lambda state, expected: True,
               "lifecycle_init": lambda replay, ctx, args: {"versions": 2, "alternating_inputs": args.alternating_inputs,
                                                            "refresh_restart": args.refresh_restart, "inputs": {"A": "the run's observation"},
                                                            "init_proof": {"A": {"versions_bitwise_equal": True, "graphs_bitwise_equal": True}}}})
    return ns


def replay_of(ns, quotas, home):
    """The module's own OnlineReplay (uninitialised) with the harness's attributes on the fake GPU: the split's 19
    sub-blocks, every quota's graphs beside the unmasked ones, two life-cycle versions; and what the tool reads of the
    model's objects on this path. Two methods are shimmed, neither on the periods' path: job_check (the job graph
    against the step graphs: a model computation) and the frozen-input reading (check_frozen asserts what main computed)."""
    r = ns["_RealOnlineReplay"].__new__(ns["_RealOnlineReplay"])
    r.__dict__.update(gpu.make(quotas=quotas, lifecycle=True, home=home).__dict__)
    # the pool as the tool's init leaves it (the harness's make() leaves it mid-refresh): version 0 published, none
    # building, version 1 free; input A's observation and its direct reference, as lifecycle_init stores them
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


def main_once(ns, window, refreshes, extra=(), replace=()):
    """main() on the window's options -> (its CSV files as lists of rows; the folder; what it printed)."""
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="step652-e2e-"))
    for f in ("witness.so", "smctrl.so"):
        (tmp / f).write_text("fake\n")
    argv = (["replay_run.py", "--checkpoint", str(tmp / "ckpt"), "--tokenizer", str(tmp / "tok"),
             "--openpi-src", str(tmp / "openpi"), "--smctrl", str(tmp / "smctrl.so"), "--witness", str(tmp / "witness.so"),
             "--out", str(tmp / "out")] + on.arguments(window) + ["--refreshes", str(refreshes), "--lead-in", "8", "--expect-expert-ms", GATE]
            + list(extra))
    for option, value in replace:
        ok(argv.count(option) == 1, f"{option} is once in the window's options")
        argv[argv.index(option) + 1] = value
    out = io.StringIO()
    old_argv, sys.argv = sys.argv, argv
    try:
        with contextlib.redirect_stdout(out):
            ns["main"]()
    finally:
        sys.argv = old_argv
    files = {name: (list(csv.reader(open(tmp / "out" / f"{name}_P{period_of(window)}.csv", newline="")))
                   if (tmp / "out" / f"{name}_P{period_of(window)}.csv").exists() else None)
             for name in ("periods", "leadin", "refreshes", "incomplete")}
    return files, tmp / "out", out.getvalue()


def period_of(window):
    return f"{float(on.window(window)['budget_ms']):g}"


def read_rows(folder, kind, window):
    return list(csv.DictReader(open(folder / f"{kind}_P{period_of(window)}.csv")))


def write_rows(folder, kind, window, rows):
    with open(folder / f"{kind}_P{period_of(window)}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def own_failed(folder, window):
    """The batch's check on a window: the names of ITS OWN rows that do not hold (m3's rows need a real board)."""
    _, failed, _ = on.check(folder, window)
    return [name for name in dict.fromkeys(r[1] for r in failed) if name in on.OWN]


def run_window(ns, window):
    """main() on the fake GPU, then the batch's check: -> (the period rows, the refresh rows, the folder, the policy)."""
    policy = on.policy(window)
    gpu.now[0] = 0
    r = replay_of(ns, tuple(on.quotas(window)), min(policy.plan_quotas))
    ns["OnlineReplay"] = lambda *args, **more: r          # what main() builds: the one prepared on the fake GPU
    files, folder, printed = main_once(ns, window, REFRESHES)
    rows = read_rows(folder, "periods", window)
    ok(files["periods"] is not None and len(rows) > 0, f"{window}: main() wrote the periods")
    bad = own_failed(folder, window)
    ok(not bad, f"{window}: the batch's own rows hold on what the real executor wrote on the fake GPU (failed: {bad})")
    ok("the loss sequence" in printed and "online: policy" in printed and "KV ready" in printed,
       f"{window}: the lines the driver and the checks read are printed")
    return rows, read_rows(folder, "refreshes", window), folder, policy


def main():
    gpu.classes_from(REPLAY.read_text())     # the harness's make() builds its instance of the executor class
    ns = load()
    ok(len(on.formal()) == 8 and set(on.SMOKES) <= {w["window"] for w in on.formal()} and len(on.SMOKES) == 4,
       "the batch folder's list has the 8 windows, and the smoke windows are four of them")
    print("main() with the real executor on the fake GPU, every period's loss read from the window's sequence file: the rows pass the batch's own check")
    ran, given_up = {}, {}
    for window in list(on.SMOKES) + [w["window"] for w in on.windows(on.TEST)]:
        w = on.window(window)
        rows, refresh, folder, policy = run_window(ns, window)
        seq, meta = on.sequence_values(window), on.sequence_meta(window)
        counted = [x for x in rows if x["refresh"] != ""]
        lead = [x for x in rows if x["refresh"] == "" and x["tick"] != ""]
        # the sequence: every period carries its release number's line — in its column, waited whole, and in that period's d
        ok(all(float(r["seq_ms"]) == seq[on.index_of(r, 8)] for r in counted + lead),
           f"{window}: every period's recorded value is its release number's line of {w['sequence']} ({len(counted)} counted, {len(lead)} lead-in periods)")
        ok(all(r["loss_ms"] != "" and abs(float(r["loss_ms"]) - float(r["seq_ms"])) <= 0.01 for r in counted + lead),
           f"{window}: every period waited its line's loss once (the fake clock moves by what was asked)")
        ok(all(float(r["d_ms"]) >= float(r["seq_ms"]) - 0.5 for r in counted + lead), f"{window}: every period's d holds its loss")
        ok(all(abs(float(f["seq_loss_ms"]) - sum(float(r["seq_ms"]) for r in counted if r["refresh"] == f["refresh"])) <= 1e-5 for f in refresh),
           f"{window}: each refresh records the sum of its periods' losses")
        summary = json.load(open(folder / "summary_replay.json"))
        got = summary["runs"][list(summary["runs"])[0]]["online"]["loss_sequence"]
        ok(got == {"name": w["sequence"], "sha256": meta["sha256"], "periods": meta["periods"]}, f"{window}: the summary names the sequence file, its sha256 and its length")
        env_seq = summary["environment"]["online"]["loss_sequence"]
        ok(env_seq["name"] == w["sequence"] and abs(env_seq["mean_ms"] - meta["mean_ms"]) <= 1e-3 and env_seq["max_ms"] == meta["max_ms"],
           f"{window}: the environment records the sequence's mean {env_seq['mean_ms']:.3f} ms and maximum {env_seq['max_ms']:g} ms")
        # what each policy may launch, whatever the fake GPU's times: the sides, the origins, the pauses
        name, append = w["policy"], w["append"]
        sides = sorted({int(r["vlm_tpcs"]) for r in counted if r["status"] == "RUN"})
        pauses = sum(int(r["pause"]) for r in counted)
        origins = sorted({r["origin"] for r in counted if r["origin"]})
        appended = sum(len(r["appended"].split("+")) for r in counted if r["appended"])
        ok(all(r["status"] == "RUN" and r["origin"] != "forced" and r["execution"] == "co-run" and r["vlm_tpcs"] == "2" and r["expert_tpcs"] == "6"
               for r in counted) if name == "fixed" else True, f"{window}: Fixed runs the plan's edge every period, 2/6 ({origins}, {pauses} pauses)")
        ok(pauses == 0 if name in ("quota", "layers") else True, f"{window}: a policy without a pause never pauses ({pauses})")
        ok("forced" not in origins if name in ("fixedq", "full") else True, f"{window}: a pausing policy never forces an edge ({origins})")
        ok(set(sides) <= ({2, 8} if name == "fixedq" else {1, 2, 8}), f"{window}: the sides the periods ran, VLM TPCs {sides}")
        ok(all(sum(int(x["layers"]) for x in counted if x["refresh"] == f["refresh"]) == 18 for f in refresh), f"{window}: every refresh 18 layers")
        ran[window] = (rows, refresh, folder)
        if window in on.TESTS.values():
            # the test windows: the loop gave a refresh up, and what it wrote passes the batch's check — the rows of the
            # sequence, of the decisions and of every refresh's work (the layers conserved: 18 × completed + the given-up ones')
            with open(folder / f"incomplete_P{period_of(window)}.csv") as f:
                unfin = list(csv.DictReader(f))
            mine = {}
            for x in counted:
                mine[x["refresh"]] = mine.get(x["refresh"], 0) + int(x["layers"])
            summary = json.load(open(folder / "summary_replay.json"))
            made = list(summary["runs"].values())[0]["layers_completed"]
            ok(len(unfin) >= 1 and all(u["status"] == "stuck" for u in unfin), f"{window}: the real executor's loop gave {len(unfin)} refresh(es) up as stuck")
            ok(sum(mine[u["refresh"]] for u in unfin) == sum(int(u["layers"]) for u in unfin) and made == sum(mine.values())
               and made == 18 * len(refresh) + sum(int(u["layers"]) for u in unfin),
               f"{window}: L_total {made} = 18 × {len(refresh)} + {[int(u['layers']) for u in unfin]} — the rows the loop wrote conserve the layers, as row 23 reads them")
            ok(made != 18 * len(refresh) or all(int(u["layers"]) == 0 for u in unfin),
               f"{window}: under Step 6.5's clause (18 × completed = {18 * len(refresh)}) this window would {'pass' if made == 18 * len(refresh) else 'have been refused'}")
            given_up[window] = ([int(u["layers"]) for u in unfin], appended)
    # the fake GPU's Expert job beside 2/6 is 170 ms (invented): no period leaves the ~11 ms an appended layer needs, so
    # the append case of a given-up refresh is on_fixture's (the real loop on the TABLE's times: test_on.py, t652-abandon-append),
    # not this harness's
    ok(all(0 <= x < 18 for layers, _n in given_up.values() for x in layers), f"every given-up refresh advanced fewer than 18 layers: {given_up}")
    if any(n for _layers, n in given_up.values()):
        print("  a layer was appended inside a given-up refresh on the fake GPU: " + str(given_up))
    else:
        print("  on the fake GPU's invented times no append fit before the give-up (the append case is on_fixture's, on the table's times: test_on.py)")
        ks = sorted({int(f["k"]) for f in refresh})
        print(f"  {window} ({name}, {append}, {w['sequence']}): {len(counted)} counted periods, k {ks}, VLM TPCs {sides}, origins {origins}, "
              f"{pauses} pauses, {appended} appended layers; the sequence over these periods {min(seq[on.index_of(r, 8)] for r in counted):g}–"
              f"{max(seq[on.index_of(r, 8)] for r in counted):g} ms; a period with a loss: " +
              "; ".join(f"{r['blocks']} {r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']} seq {float(r['seq_ms']):g} d {float(r['d_ms']):.2f} "
                        f"response {float(r['period_response_wall_ms']):.1f}" for r in [x for x in counted if float(x["seq_ms"]) > 0][:2]))
    print("  the test windows' given-up refreshes (the layers each had advanced, the layers appended inside the window): " + str(given_up))
    # the faults, put into copies of the rows main() wrote: each refused by its row
    print("the faults, put into copies of the rows main() wrote: each refused by its row")
    for fault, want in (("seq_value", "查: 扰动序列"), ("seq_missing", "查: 扰动序列"), ("seq_index", "查: 扰动序列"), ("seq_wait", "查: 扰动序列"),
                        ("seq_d", "查: 扰动序列"), ("seq_load", "查: 扰动序列"), ("decision", "查: 每拍按策略执行"), ("quota", "查: 每拍按策略执行"),
                        # Step 6.5.1's: the layers — on the rows of a window in which a refresh was given up
                        ("unfinished_layers", "每次刷新的工作量"), ("unfinished_full", "每次刷新的工作量"), ("unfinished_appended", "每次刷新的工作量"),
                        ("discarded", "每次刷新的工作量"), ("period_layers", "每次刷新的工作量"), ("work", "每次刷新的工作量"), ("k", "每次刷新的工作量")):
        for window in ("s652-R2-FullQ2", "s652-R3-Full", "s652-R4-FullQ2", "s652-R5-Full") + tuple(on.TESTS.values()):
            rows, refresh, folder = ran[window]
            period_rows, refresh_copy = [dict(x) for x in rows], [dict(x) for x in refresh]
            incomplete = []
            try:
                on_fixture.break_rows(window, period_rows, refresh_copy, incomplete, fault)
            except (StopIteration, SystemExit):
                continue              # the fault finds nothing to alter in this window (no two neighbouring periods differ; no refresh given up; none appended): the others carry it
            write_rows(folder, "periods", window, period_rows)
            write_rows(folder, "refreshes", window, refresh_copy)
            bad = own_failed(folder, window)
            ok(want in bad, f"{window}: fault {fault} is refused by {want} (failed: {bad})")
    for window, (rows, refresh, folder) in ran.items():     # the rows as main() wrote them, before the summary's record is tried
        write_rows(folder, "periods", window, rows)
        write_rows(folder, "refreshes", window, refresh)
    for window in ("s652-R3-Full", "s652-R4-FullQ2", "t652-abandon"):     # the summary's record of the sequence file, and of the layers
        folder = ran[window][2]
        path = folder / "summary_replay.json"
        text = path.read_text()
        for key, other, want in (("sha256", "0" * 64, "执行方式"), ("name", "seq_L9.txt", "执行方式"), ("layers_completed", None, "每次刷新的工作量")):
            doc = json.loads(text)
            if key == "layers_completed":
                doc["runs"][list(doc["runs"])[0]][key] += 1          # the summary's layer total one over its period rows
            else:
                doc["environment"]["online"]["loss_sequence"][key] = other
            path.write_text(json.dumps(doc))
            bad = own_failed(folder, window)
            path.write_text(text)             # the summary as main() wrote it
            ok(want in bad, f"{window}: the summary's {key} altered is refused by {want} (failed: {bad})")
    # the rows as main() wrote them again: the check passes
    for window, (rows, refresh, folder) in ran.items():
        write_rows(folder, "periods", window, rows)
        write_rows(folder, "refreshes", window, refresh)
        ok(not own_failed(folder, window), f"{window}: the rows as main() wrote them pass again")
    print(f"test_step652_e2e.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
