#!/usr/bin/env python3
"""Step 6.5.2's perturbation sequences — Step 6.5's L3 rule over four rounds (results/20261218-step652-l3; the user's
"Step 6.5.2：关键实验重复验证 … 第一优先级：L3 动态配额独立收益 … R2 原始序列；R3 新种子1；R4 新种子2；R5 新种子3 … 所有参数保持不变").

    python3 -B make_sequences.py            (in the batch folder, on the Mac) -> seq_L3.txt, seq_R3.txt … seq_R5.txt, seq_T1–T3.txt, on_sequences.json

A sequence is one non-negative number of ms a line: line n (from 0) is the constructed time loss of period n — the
n-th period release of a replay since its start, the lead-in's periods included. Every window of a round reads the same
file, so period n costs both policies the same whatever their refreshes' lengths and pauses (pi05/replay_run.py's
--loss-sequence).

  R2  seq_L3.txt  the original sequence of Step 6.5 — the file of results/20261217-step65-random, byte for byte (seed
                  20261220): copied from there and checked here against the rule and against the sha256 Step 6.5 froze.
                  The same sequence run again separates the board's drift from the sequence's effect.
  R3  seq_R3.txt  the same rule, seed 20261221                 bursts: 2, 3 or 4 consecutive periods at BURST_MS each (each
  R4  seq_R4.txt  the same rule, seed 20261222                 as likely) after a quiet gap of GAP_MIN … GAP_MAX periods (each
  R5  seq_R5.txt  the same rule, seed 20261223                 as likely), the first segment a gap — Step 6.5's L3, where the
                                                                  loss size and the gaps were the user's choice of 2026-12-17
and the sequences of the test windows — never on the board; on_fixture.py's stubs of them are what test_on.py and
tests/test_step652_e2e.py read the check against (Step 6.5.1's "增加部分执行后放弃、追加后放弃、错误层数等自动化测试"; no
stub of Step 6.5 had an abandoned refresh, and its check refused exactly the windows the batch existed to measure):
  T1  seq_T1.txt  periods 9–22 at 30 ms: the first counted refresh launches SigLIP+2, then pauses 14 periods and is
                  given up as stuck — abandoned after 2 of 18 layers
  T2  seq_T2.txt  period 9 at 12 ms, periods 10–23 at 30 ms (read with --append R2): the first counted refresh launches
                  SigLIP+2, then 3 layers at 1/7 with one appended, then pauses 13 periods — abandoned after 5 layers, one
                  of them appended
  T3  seq_T3.txt  periods 8–22 at 20 ms: the first counted refresh pauses 15 periods from its first — abandoned with
                  nothing advanced
Every file has LENGTH periods: the most a replay can run is the lead-in's 8 + 15 per refresh (the loop gives a refresh
up as stuck beyond 3 × the plan's 4 periods + 2), so 4096 cover 250 refreshes. The values are rounded to a
microsecond. on_sequences.json has the definitions as run and each file's sha256.
"""
import hashlib
import json
import pathlib
import random
import statistics
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
LENGTH = 4096
BURST_MS = 20.0            # L3: each perturbed period's loss (Step 6.4's E2 size: where the quota has a choice)
GAP_MIN, GAP_MAX = 2, 10   # L3: the quiet periods between two bursts
S65 = HERE.parent / "20261217-step65-random"     # Step 6.5: read, never written
ORIGINAL = "seq_L3.txt"    # R2's: Step 6.5's own file
ORIGINAL_SHA256 = "f8beb4d58ce83b0bf34970040dcaaa07ad53f63de13556c69959222baaef4cc5"     # as Step 6.5's on_sequences.json and on_frozen.sha256 froze it
ROUNDS = {"R2": ("seq_L3.txt", 20261220), "R3": ("seq_R3.txt", 20261221), "R4": ("seq_R4.txt", 20261222), "R5": ("seq_R5.txt", 20261223)}
RULE = f"bursts of 2–4 periods at {BURST_MS:g} ms, gaps of {GAP_MIN}–{GAP_MAX} quiet periods"
TESTS = {"T1": ("seq_T1.txt", "full", "9–22 拍各 30 ms：推进 2 层后放弃"),
         "T2": ("seq_T2.txt", "full + append R2", "第 9 拍 12 ms、10–23 拍各 30 ms：追加过一层后放弃"),
         "T3": ("seq_T3.txt", "full", "8–22 拍各 20 ms：没有推进就放弃")}
TEST_MS = 30.0             # a pause for every prefix the plan's first edge leaves (more than any edge's slack)


def bursts(seed):
    """Step 6.5's L3 from a seed: the rule as make_sequences.py of 2026-12-17 wrote it."""
    rng = random.Random(seed)
    out = []
    while len(out) < LENGTH:
        out += [0.0] * rng.randint(GAP_MIN, GAP_MAX)
        out += [BURST_MS] * rng.randint(2, 4)
    return out[:LENGTH]


def make(name):
    """The sequence of a round or a test window: [LENGTH] losses in ms."""
    if name in ROUNDS:
        return bursts(ROUNDS[name][1])
    if name == "T1":
        return [TEST_MS if 9 <= i <= 22 else 0.0 for i in range(LENGTH)]
    if name == "T2":
        return [12.0 if i == 9 else TEST_MS if 10 <= i <= 23 else 0.0 for i in range(LENGTH)]
    if name == "T3":
        return [BURST_MS if 8 <= i <= 22 else 0.0 for i in range(LENGTH)]
    raise SystemExit(f"no sequence {name}")


def describe(values):
    positive = [v for v in values if v > 0]
    runs, run = [], 0
    for v in values + [0.0]:
        if v > 0:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    return {"periods": len(values), "mean_ms": round(statistics.fmean(values), 3), "max_ms": max(values),
            "share_over_zero": round(len(positive) / len(values), 4), "runs_of_loss": len(runs),
            "run_lengths": dict(sorted(Counter(runs).items()))}


def text_of(name, what, values):
    """A sequence file's text: one comment line, then the loss of a period a line (on_freeze.py checks a file against it).
    The original is Step 6.5's file as it wrote it (its header names that batch)."""
    if name == "R2":
        return (S65 / ORIGINAL).read_text() if (S65 / ORIGINAL).exists() else (HERE / ORIGINAL).read_text()
    whose = f"Step 6.5.2 {name}: {what}; read with policy {TESTS[name][1]}" if name in TESTS else f"Step 6.5.2 {name}: {what}"
    return "\n".join([f"# {whose}; line n (from 0) = the loss of period n in ms; "
                      + (f"seed {ROUNDS[name][1]}; " if name in ROUNDS else "no seed — fixed by the test's definition; ")
                      + "made by make_sequences.py — every window of the round reads this same file"] + [f"{v:.3f}" for v in values]) + "\n"


def record_of(name, what, values, digest):
    """A sequence file's record in on_sequences.json."""
    return {"round_or_test": name, "rule": what, "seed": ROUNDS[name][1] if name in ROUNDS else None, "sha256": digest, **describe(values)}


def main():
    meta = {"length": LENGTH, "burst_ms": BURST_MS, "gap_min": GAP_MIN, "gap_max": GAP_MAX, "rule": RULE,
            "rounds": {r: {"file": f, "seed": s} for r, (f, s) in ROUNDS.items()},
            "tests": {t: {"file": f, "policy": p, "what": w} for t, (f, p, w) in TESTS.items()}, "files": {}}
    for name in list(ROUNDS) + list(TESTS):
        values = make(name)
        filename = ROUNDS[name][0] if name in ROUNDS else TESTS[name][0]
        path = HERE / filename
        if name == "R2" and not path.exists():
            path.write_bytes((S65 / ORIGINAL).read_bytes())     # the original: copied, then checked against the rule
        what = (RULE + ("；Step 6.5 的原序列，原样复制" if name == "R2" else "；同一规则，新种子")) if name in ROUNDS \
            else f"构造的测试序列（不上板）：{TESTS[name][2]}"
        text = text_of(name, what, values)
        if name != "R2" or not path.exists():
            path.write_text(text)
        body = path.read_text()
        if [float(l.split("#", 1)[0]) for l in body.splitlines() if l.split("#", 1)[0].strip()] != values:
            raise SystemExit(f"{filename} is not what the rule gives for {name}: not keeping an edited sequence")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name == "R2" and digest != ORIGINAL_SHA256:
            raise SystemExit(f"{filename} is sha256 {digest}, not Step 6.5's original {ORIGINAL_SHA256}")
        meta["files"][filename] = record_of(name, what, values, digest)
        runs = meta["files"][filename]
        print(f"{filename:11s} sha256 {digest[:16]}…  mean {runs['mean_ms']:.3f} ms, {runs['runs_of_loss']} runs {runs['run_lengths']}; "
              f"the first 1011 periods: {len([1 for v in values[:1011] if v > 0])} at a loss")
    (HERE / "on_sequences.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print("wrote on_sequences.json")


if __name__ == "__main__":
    main()
