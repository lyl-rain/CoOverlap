#!/usr/bin/env python3
"""Step 6.5.3's perturbation sequences — Step 6.5's L2 rule over three new rounds (results/20261218-step653-l2; the user's
L2 validation of 2026-12-18: "扰动类型 每拍独立均匀随机0–20 ms；随机种子 20261224、20261225、20261226；策略 Full-Q2、Full；…窗口数量 6").

    python3 -B make_sequences.py            (in the batch folder, on the Mac) -> seq_N1.txt … seq_N3.txt, seq_T1–T3.txt, on_sequences.json

A sequence is one non-negative number of ms a line: line n (from 0) is the constructed time loss of period n — the
n-th period release of a replay since its start, the lead-in's periods included. Every window of a round reads the same
file, so period n costs both policies the same whatever their refreshes' lengths and pauses (pi05/replay_run.py's
--loss-sequence).

  N1  seq_N1.txt  seed 20261224     every period a loss drawn uniformly from 0 to 20 ms, independently — the rule as Step 6.5's
  N2  seq_N2.txt  seed 20261225     make_sequences.py of 2026-12-17 wrote it for its L2 (the user's "每拍随机损失 0–20 ms —
  N3  seq_N3.txt  seed 20261226     中等波动"); the rule is checked here against that batch's own file (seed 20261219)
and the sequences of the test windows — never on the board; on_fixture.py's stubs of them are what test_on.py and
tests/test_step653_e2e.py read the check against (Step 6.5.1's tests, unchanged; L2 is the environment where refreshes are
given up, so the check's row of every refresh's work is tried on every outcome before the batch):
  T1  seq_T1.txt  periods 9–22 at 30 ms: the first counted refresh launches SigLIP+2, then pauses 14 periods and is
                  given up as stuck — abandoned after 2 of 18 layers
  T2  seq_T2.txt  period 9 at 12 ms, periods 10–23 at 30 ms (read with --append R2): the first counted refresh launches
                  SigLIP+2, then 3 layers at 1/7 with one appended, then pauses 13 periods — abandoned after 5 layers, one
                  of them appended
  T3  seq_T3.txt  periods 8–22 at 20 ms: the first counted refresh pauses 15 periods from its first — abandoned with
                  nothing advanced
Every file has LENGTH periods: the most a replay can run is the lead-in's 8 + 15 per refresh (the loop gives a refresh
up as stuck beyond 3 × the plan's 4 periods + 2), so 4096 cover 250 refreshes (the frozen times use under 2,010 at L2).
The values are rounded to a microsecond. on_sequences.json has the definitions as run and each file's sha256.
"""
import hashlib
import json
import pathlib
import random
import statistics
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
LENGTH = 4096
TOP_MS = 20.0               # L2: every period's loss is drawn uniformly from 0 to this, independently
S65 = HERE.parent / "20261217-step65-random"     # Step 6.5: read, never written (its seq_L2.txt checks the rule)
ORIGINAL, ORIGINAL_SEED = "seq_L2.txt", 20261219   # Step 6.5's L2 file and its seed: what the rule is checked against
ROUNDS = {"N1": ("seq_N1.txt", 20261224), "N2": ("seq_N2.txt", 20261225), "N3": ("seq_N3.txt", 20261226)}
RULE = f"every period independently uniformly 0–{TOP_MS:g} ms"
TESTS = {"T1": ("seq_T1.txt", "full", "9–22 拍各 30 ms：推进 2 层后放弃"),
         "T2": ("seq_T2.txt", "full + append R2", "第 9 拍 12 ms、10–23 拍各 30 ms：追加过一层后放弃"),
         "T3": ("seq_T3.txt", "full", "8–22 拍各 20 ms：没有推进就放弃")}
TEST_MS = 30.0             # a pause for every prefix the plan's first edge leaves (more than any edge's slack)


def uniform(seed):
    """Step 6.5's L2 from a seed: the rule as make_sequences.py of 2026-12-17 wrote it."""
    rng = random.Random(seed)
    return [round(rng.uniform(0.0, TOP_MS), 3) for _ in range(LENGTH)]


def make(name):
    """The sequence of a round or a test window: [LENGTH] losses in ms."""
    if name in ROUNDS:
        return uniform(ROUNDS[name][1])
    if name == "T1":
        return [TEST_MS if 9 <= i <= 22 else 0.0 for i in range(LENGTH)]
    if name == "T2":
        return [12.0 if i == 9 else TEST_MS if 10 <= i <= 23 else 0.0 for i in range(LENGTH)]
    if name == "T3":
        return [TOP_MS if 8 <= i <= 22 else 0.0 for i in range(LENGTH)]
    raise SystemExit(f"no sequence {name}")


def values_of(text):
    """A sequence file's values: its lines without their comments, empties skipped."""
    return [float(l.split("#", 1)[0]) for l in text.splitlines() if l.split("#", 1)[0].strip()]


def describe(values):
    """What a table shows of a sequence: its mean (whole, and of the first 1000 periods — where every window's refreshes
    start), its extremes, how many periods carry a loss at all, and the lengths of its runs of loss."""
    positive = [v for v in values if v > 0]
    runs, run = [], 0
    for v in values + [0.0]:
        if v > 0:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    return {"periods": len(values), "mean_ms": round(statistics.fmean(values), 3), "mean_first_1000_ms": round(statistics.fmean(values[:1000]), 3),
            "min_ms": min(values), "max_ms": max(values), "share_over_zero": round(len(positive) / len(values), 4),
            "runs_of_loss": len(runs), "run_lengths": dict(sorted(Counter(runs).items()))}


def text_of(name, what, values):
    """A sequence file's text: one comment line, then the loss of a period a line (on_freeze.py checks a file against it)."""
    whose = f"Step 6.5.3 {name}: {what}; read with policy {TESTS[name][1]}" if name in TESTS else f"Step 6.5.3 {name}: {what}"
    return "\n".join([f"# {whose}; line n (from 0) = the loss of period n in ms; "
                      + (f"seed {ROUNDS[name][1]}; " if name in ROUNDS else "no seed — fixed by the test's definition; ")
                      + "made by make_sequences.py — every window of the round reads this same file"] + [f"{v:.3f}" for v in values]) + "\n"


def record_of(name, what, values, digest):
    """A sequence file's record in on_sequences.json."""
    return {"round_or_test": name, "rule": what, "seed": ROUNDS[name][1] if name in ROUNDS else None, "sha256": digest, **describe(values)}


def main():
    meta = {"length": LENGTH, "top_ms": TOP_MS, "rule": RULE, "original_checked": {"file": ORIGINAL, "seed": ORIGINAL_SEED, "folder": "results/20261217-step65-random"},
            "rounds": {r: {"file": f, "seed": s} for r, (f, s) in ROUNDS.items()},
            "tests": {t: {"file": f, "policy": p, "what": w} for t, (f, p, w) in TESTS.items()}, "files": {}}
    # the rule is Step 6.5's: what it gives for that batch's L2 seed is that batch's own file, value for value
    if not (S65 / ORIGINAL).exists():
        raise SystemExit(f"{S65 / ORIGINAL} is not beside: the rule cannot be checked against Step 6.5's own file")
    mine = uniform(ORIGINAL_SEED)
    theirs = values_of((S65 / ORIGINAL).read_text())
    if mine != theirs:
        raise SystemExit("the rule does not reproduce Step 6.5's seq_L2.txt for its seed: not writing sequences of another rule")
    meta["original_checked"]["sha256"] = hashlib.sha256((S65 / ORIGINAL).read_bytes()).hexdigest()
    meta["original_checked"]["rule"] = json.loads((S65 / "on_sequences.json").read_text())["files"][ORIGINAL]["rule"]
    for name in list(ROUNDS) + list(TESTS):
        values = make(name)
        filename = ROUNDS[name][0] if name in ROUNDS else TESTS[name][0]
        path = HERE / filename
        what = (RULE + "；Step 6.5 的 L2 规则，新种子") if name in ROUNDS else f"构造的测试序列（不上板）：{TESTS[name][2]}"
        path.write_text(text_of(name, what, values))
        if values_of(path.read_text()) != values:
            raise SystemExit(f"{filename} is not what the rule gives for {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        meta["files"][filename] = record_of(name, what, values, digest)
        r = meta["files"][filename]
        print(f"{filename:11s} sha256 {digest[:16]}…  seed {r['seed'] or '—'}  mean {r['mean_ms']:.3f} ms (first 1000: {r['mean_first_1000_ms']:.3f}), "
              f"{r['min_ms']:.3f}–{r['max_ms']:.3f} ms, {100 * r['share_over_zero']:.1f} % of the periods at a loss, {r['runs_of_loss']} runs {r['run_lengths']}")
    for a, b in (("N1", "N2"), ("N1", "N3"), ("N2", "N3")):
        if make(a) == make(b):
            raise SystemExit(f"the sequences of {a} and {b} are the same")
    if any(make(r) == mine for r in ROUNDS):
        raise SystemExit("a round's sequence is Step 6.5's original L2 sequence")
    (HERE / "on_sequences.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote on_sequences.json; the rule reproduces Step 6.5's {ORIGINAL} (seed {ORIGINAL_SEED}, sha256 {meta['original_checked']['sha256'][:16]}…)")


if __name__ == "__main__":
    main()
