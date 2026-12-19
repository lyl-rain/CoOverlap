#!/usr/bin/env python3
"""The append path end to end on a fake GPU: main() of replay_run.py, its loop and its REAL executor — the whole module
exec'd once, OnlineReplay's period, period_as, _append and proof and the life-cycle methods (set_version_input,
acquire_build_version, publish, discard_build) as written — on tests/online_gpu_fake.py's fake GPU (streams whose work
runs side by side on a virtual clock, events the host sees completed once the clock has passed them), with fakes only for
what needs a model, the witness library and the board (as tests/test_online_glue.py has them). The window main() writes
is then read by the batch's own check (the batch folder's on.py): its own rows must hold — among them the append rows —
and a fault put into the appended layers must be refused by its row.

Why this test (the user's rule of 2026-12-16, before any append goes to the board): the loop's own tests run a fake
replay, the executor's own tests call its methods one by one, and the entry point's test fakes the replay object — so
nothing had run the loop over the real executor with an append, and Step 6.2's checker read the tool's `blocks` as
edge + appended where the tool writes the appended layers in `appended` (found 2026-12-17). The fake GPU's times are
invented (online_gpu_fake.py), so the path is whatever the frozen table decides on them: the check reads each period
against the table at that period's own (prefix, d), which is what must hold.

Usage: test_online_append_e2e.py [path to replay_run.py] [the batch folder] [a window; default: the batch's first with an append]"""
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
BATCH = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parent / "results" / "20261217-step63-return"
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
    model's objects on this path — the input buffers set_version_input writes, the Expert's. Two methods are shimmed,
    neither on the append's path: job_check (the job graph against the step graphs: a model computation) and the
    frozen-input reading (check_frozen asserts what main computed)."""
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
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="online-e2e-"))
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


def run_window(ns, window, label):
    """main() on the fake GPU, then the batch's check: -> (the period rows, the folder)."""
    w = on.window(window)
    policy = on.policy(window)
    gpu.now[0] = 0
    r = replay_of(ns, tuple(on.quotas(window)), min(policy.plan_quotas))
    ns["OnlineReplay"] = lambda *args, **more: r          # what main() builds: the one prepared on the fake GPU
    files, folder, printed = main_once(ns, window, REFRESHES)
    rows = read_rows(folder, "periods", window)
    ok(files["periods"] is not None and len(rows) > 0, f"{label}: main() wrote the periods")
    ok(not (folder / f"incomplete_P{period_of(window)}.csv").exists(), f"{label}: no refresh was left incomplete")
    bad = own_failed(folder, window)
    ok(not bad, f"{label}: the batch's own rows hold on what the real executor wrote on the fake GPU (failed: {bad})")
    appended = [x for x in rows if x["appended"]]
    ok(all(x["appended"] for x in appended) and all("append_gap_ms" in x for x in rows), f"{label}: the period rows carry the append's columns")
    return rows, folder, policy


def main():
    gpu.classes_from(REPLAY.read_text())     # the harness's make() builds its instance of the executor class
    ns = load()
    append_windows = [w["window"] for w in on.windows() if w["append"] != "none"]
    plain = [w["window"] for w in on.windows() if w["append"] == "none"]
    ok(append_windows, "the batch folder's list has a window with an append")
    print("main() with the real executor on the fake GPU, with an append: the rows pass the batch's own check")
    total_appended = 0
    for window in append_windows:
        w = on.window(window)
        rows, folder, policy = run_window(ns, window, window)
        asked = [x for x in rows if x["both_done_ms"] != "" and x["status"] == "RUN"]
        appended = [x for x in rows if x["appended"]]
        total_appended += len(appended)
        ok(asked and not any(x["appended"] for x in rows if x not in asked), f"{window}: {len(asked)} periods asked the rule; only those carry a both-done stamp")
        # what the rule gave on the fake GPU's own times: every asked period's count, recomputed from its both-done stamp
        for x in asked:
            edge = policy.edges[x["edge"]]
            got = len(x["appended"].split("+")) if x["appended"] else 0
            want = policy.append(w["append"], edge.j, float(x["both_done_ms"]), float(w["overhead"]))
            ok(want == got, f"{window}: period {x['period']} ({w['append']}, edge to {edge.j}) at both-done {float(x['both_done_ms']):.2f} ms "
                            f"appended {got}, the rule's {want}")
        for x in appended:
            at = int(x["prefix"]) + int(x["n_blocks"])
            ok(x["blocks"].split("+") + x["appended"].split("+") == on.BLOCKS[int(x["prefix"]):at + len(x["appended"].split("+"))],
               f"{window}: period {x['period']}: blocks are the edge's own sub-blocks, appended the refresh's next ones")
            ok(float(x["append_gap_ms"]) >= 0.0 and float(x["append_host_ms"]) >= 0.0 and float(x["both_done_ms"]) > 0.0,
               f"{window}: period {x['period']}: the append's own cost is measured")
            # the next period continues from behind the appended layers
            i = rows.index(x)
            if i + 1 < len(rows) and rows[i + 1]["refresh"] == x["refresh"]:
                ok(int(rows[i + 1]["prefix"]) == at + len(x["appended"].split("+")),
                   f"{window}: the period after an appended one starts behind the appended layers (prefix {rows[i + 1]['prefix']})")
        # a refresh with appended layers: 18 layers in all, its appended count = its periods'
        refreshes = read_rows(folder, "refreshes", window)
        for f in refreshes:
            mine = [x for x in rows if x["refresh"] == f["refresh"]]
            ok(sum(int(x["layers"]) for x in mine) == 18 and int(f["appended_layers"]) == sum(len(x["appended"].split("+")) for x in appended
                                                                                                            if x["refresh"] == f["refresh"]),
               f"{window}: refresh {f['refresh']} built 18 layers with {f['appended_layers']} appended")
        print(f"  {window} ({w['append']}): {len(rows)} periods, {len(asked)} asked the rule, {len(appended)} with appended layers"
              + (", e.g. " + "; ".join(f"#{x['period']} {x['blocks']} + {x['appended']} @ both {float(x['both_done_ms']):.1f}, gap {float(x['append_gap_ms']):.3f}" for x in appended[:2]) if appended else ""))
        # the faults, put into copies of the rows main() wrote: each refused by its row; then the rows as main() wrote them
        faults = [("append_unasked", "查: 追加的层")]
        if appended:
            faults = [("append_more", "查: 追加的层"), ("append_wrong", "查: 每拍按策略执行"), ("append_cost", "查: 追加的层"),
                      ("append_refresh", "查: 追加的层")] + faults
        else:
            faults.append(("append_r0", "查: 追加的层"))       # a layer appended where the rule gave none
        for fault, want in faults:
            period_rows, refresh_rows = [dict(x) for x in rows], [dict(x) for x in refreshes]
            on_fixture.break_rows(window, period_rows, refresh_rows, [], fault)
            write_rows(folder, "periods", window, period_rows)
            write_rows(folder, "refreshes", window, refresh_rows)
            bad = own_failed(folder, window)
            ok(want in bad, f"{window}: fault {fault} is refused by {want} (failed: {bad})")
        write_rows(folder, "periods", window, rows)
        write_rows(folder, "refreshes", window, refreshes)
    ok(total_appended > 0, "the fake GPU's runs appended layers (the rule fired on its times)")
    print("main() with the real executor on the fake GPU, without an append: nothing appended, the rows pass")
    for window in plain[:2]:
        rows, folder, policy = run_window(ns, window, window)
        ok(not any(x["appended"] for x in rows) and all(x["both_done_ms"] == "" for x in rows), f"{window}: no period asked the rule, nothing appended")
        period_rows = [dict(x) for x in rows]
        on_fixture.break_rows(window, period_rows, [dict(x) for x in read_rows(folder, "refreshes", window)], [], "append_r0")
        write_rows(folder, "periods", window, period_rows)
        bad = own_failed(folder, window)
        ok("查: 追加的层" in bad, f"{window}: a layer appended without the rule is refused (failed: {bad})")
        write_rows(folder, "periods", window, rows)
    print(f"test_online_append_e2e.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
