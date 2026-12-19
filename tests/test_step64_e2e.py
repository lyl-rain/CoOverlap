#!/usr/bin/env python3
"""Step 6.4 end to end on a fake GPU: main() of replay_run.py, its loop and its REAL executor — the whole module exec'd
once, OnlineReplay's period, period_as and proof and the life-cycle methods as written — on tests/online_gpu_fake.py's
fake GPU (streams whose work runs side by side on a virtual clock, events the host sees completed once the clock has
passed them), with fakes only for what needs a model, the witness library and the board (as tests/test_online_glue.py
has them). The window main() writes is then read by the batch's own check (the batch folder's on.py): its own rows must
hold — among them the row of the later periods' losses — and a fault put into those losses must be refused by its row.

Why this test before the batch (as Step 6.3's): the loop's own tests run a fake replay and the entry point's test fakes
the replay object, so nothing had run the loop over the real executor with a loss in a later period — where the real
executor runs paths new on the board: B's serial period with a layer (the job of all TPCs first, then the layer) and
Full's quota-1 side (the VLM on 1 TPC, the job on 7). The fake GPU's times are invented, so the path is whatever the
frozen table decides on them: the check reads each period against the table at that period's own (prefix, d).

Usage: test_step64_e2e.py [path to replay_run.py] [the batch folder]"""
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
BATCH = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE.parent / "results" / "20261217-step64-quota"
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
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="step64-e2e-"))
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
    """main() on the fake GPU, then the batch's check: -> (the period rows, the folder, the policy)."""
    policy = on.policy(window)
    gpu.now[0] = 0
    r = replay_of(ns, tuple(on.quotas(window)), min(policy.plan_quotas))
    ns["OnlineReplay"] = lambda *args, **more: r          # what main() builds: the one prepared on the fake GPU
    files, folder, printed = main_once(ns, window, REFRESHES)
    rows = read_rows(folder, "periods", window)
    ok(files["periods"] is not None and len(rows) > 0, f"{window}: main() wrote the periods")
    ok(not (folder / f"incomplete_P{period_of(window)}.csv").exists(), f"{window}: no refresh was left incomplete")
    bad = own_failed(folder, window)
    ok(not bad, f"{window}: the batch's own rows hold on what the real executor wrote on the fake GPU (failed: {bad})")
    ok("the losses of periods" in printed and "online: policy" in printed and "KV ready" in printed, f"{window}: the lines the driver and the checks read are printed")
    return rows, folder, policy


def main():
    gpu.classes_from(REPLAY.read_text())     # the harness's make() builds its instance of the executor class
    ns = load()
    windows = on.windows()
    ok(len(windows) == 6, "the batch folder's list has the six windows of the first batch")
    print("main() with the real executor on the fake GPU, the losses of the later periods on the command line: the rows pass the batch's own check")
    ran = {}
    for w in windows:
        window, policy_name = w["window"], w["policy"]
        rows, folder, policy = run_window(ns, window)
        losses = on.tick_losses(window)
        counted = [x for x in rows if x["refresh"] != ""]
        # the losses: each listed period of each refresh carries its loss once, in the column and in that period's d
        for t, x in sorted(losses.items()):
            took = [r for r in counted if r["tick"] == str(t)]
            ok(len(took) == REFRESHES and all(abs(float(r["loss_ms"]) - x) <= 0.01 for r in took),
               f"{window}: period {t} of each of the {REFRESHES} refreshes carries its loss ({len(took)} rows, {min(float(r['loss_ms']) for r in took):.3f}–{max(float(r['loss_ms']) for r in took):.3f} ms)")
            ok(all(float(r["d_ms"]) >= x - 0.5 and float(r["d_ms"]) <= x + 1.0 for r in took), f"{window}: that period's d carries the loss ({min(float(r['d_ms']) for r in took):.3f}–{max(float(r['d_ms']) for r in took):.3f})")
        ok(all(r["loss_ms"] == "" for r in counted if r["tick"] not in ("1", *[str(t) for t in losses])) and all(r["loss_ms"] != "" for r in counted if r["tick"] == "1"),
           f"{window}: no other period carries a loss")
        for f in read_rows(folder, "refreshes", window):
            ok(int(f["tick_losses"]) == len(losses) and abs(float(f["tick_loss_ms"]) - sum(losses.values())) <= 0.05, f"{window}: refresh {f['refresh']} records its {len(losses)} losses")
        # what the perturbed periods ran, by the real executor: B's serial period with a layer, Full's quota-1 side
        sides = {int(r["vlm_tpcs"]) for r in counted if r["execution"] == "co-run"} | {8 for r in counted if r["execution"] == "serial"}
        perturbed = [r for r in counted if r["tick"] in [str(t) for t in losses] and r["loss_ms"] != ""]
        if w["exp"] != "E3":
            if policy_name == "fixedq":
                ok(all(r["execution"] == "serial" and r["vlm_tpcs"] == "8" and r["expert_tpcs"] == "8" and int(r["n_blocks"]) == 1
                       and r["restricted"] == "0" and r["blocks"].startswith("pg") for r in perturbed),
                   f"{window}: B's perturbed periods are serial: the job of all TPCs first, then one layer on all TPCs, restricted 0 ({[(r['blocks'], r['execution'], r['restricted']) for r in perturbed[:3]]})")
            else:
                ok(all(r["execution"] == "co-run" and r["vlm_tpcs"] == "1" and r["expert_tpcs"] == "7" and int(r["n_blocks"]) == 2
                       and r["restricted"] == "11" and r["blocks"].startswith("pg") for r in perturbed),
                   f"{window}: Full's perturbed periods run two layers on 1 TPC beside the job on 7, restricted 11 ({[(r['blocks'], r['vlm_tpcs'], r['expert_tpcs']) for r in perturbed[:3]]})")
        else:
            ok(all(r["execution"] == "co-run" and r["vlm_tpcs"] == "2" for r in perturbed) and sides == {2},
               f"{window}: the light loss leaves both policies at 2/6 (the sides run: {sorted(sides)})")
        ok(sides == ({2, 8} if policy_name == "fixedq" and w["exp"] != "E3" else {1, 2} if policy_name == "dynq" and w["exp"] != "E3" else {2}),
           f"{window}: the sides the periods ran, {sorted(sides)}")
        ok(all(sum(int(x["layers"]) for x in counted if x["refresh"] == f["refresh"]) == 18 for f in read_rows(folder, "refreshes", window)),
           f"{window}: every refresh 18 layers")
        ran[window] = (rows, folder, [dict(x) for x in read_rows(folder, "refreshes", window)], policy)
        print(f"  {window} ({policy_name}, --tick-loss {w['tick_loss']}): {len(rows)} periods, k {sorted({f['k'] for f in read_rows(folder, 'refreshes', window)})}, sides {sorted(sides)}; "
              f"a perturbed period: " + "; ".join(f"{r['blocks']} {r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']} d {float(r['d_ms']):.2f} response {float(r['period_response_wall_ms']):.1f}"
                                                  for r in perturbed[:2]))
    # the headline on the fake GPU's times: whatever the frozen table decided on them, as the check read it period by period
    e2 = {w["window"]: ran[w["window"]] for w in windows if w["exp"] == "E2"}
    k_of = lambda rows: sorted({int(f["k"]) for f in rows})   # noqa: E731
    print("  E2 as the frozen table decided it on the fake GPU's times: " + "; ".join(f"{name} k {k_of(r[2])}" for name, r in e2.items()))
    print("the faults, put into copies of the rows main() wrote: each refused by its row")
    for fault, want in (("tick_over", "查: 各拍的延迟"), ("tick_unlisted", "查: 各拍的延迟"), ("tick_missing", "查: 各拍的延迟"),
                        ("tick_count", "查: 各拍的延迟"), ("tick_d", "查: 各拍的延迟"), ("quota", "查: 每拍按策略执行"), ("decision", "查: 每拍按策略执行")):
        for window in ("s64-E1-B-r1", "s64-E2-F-r1"):
            rows, folder, refresh_rows, _ = ran[window]
            period_rows, refresh_copy = [dict(x) for x in rows], [dict(x) for x in refresh_rows]
            on_fixture.break_rows(window, period_rows, refresh_copy, [], fault)
            write_rows(folder, "periods", window, period_rows)
            write_rows(folder, "refreshes", window, refresh_copy)
            bad = own_failed(folder, window)
            ok(want in bad, f"{window}: fault {fault} is refused by {want} (failed: {bad})")
    # the rows as main() wrote them again: the check passes
    for window, (rows, folder, refresh_rows, _) in ran.items():
        write_rows(folder, "periods", window, rows)
        write_rows(folder, "refreshes", window, refresh_rows)
        ok(not own_failed(folder, window), f"{window}: the rows as main() wrote them pass again")
    print(f"test_step64_e2e.py: {checks} checks, pass")


if __name__ == "__main__":
    main()
