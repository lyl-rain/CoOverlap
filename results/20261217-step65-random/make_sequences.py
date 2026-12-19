#!/usr/bin/env python3
"""Step 6.5's perturbation sequences — the user's four environments, each one file that every policy of the batch
reads (results/20261217-step65-random; the user's "所有调度策略使用相同的预生成扰动序列，按照实际周期释放编号注入").

    python3 -B make_sequences.py            (in the batch folder, on the Mac) -> seq_L0.txt … seq_L3.txt, on_sequences.json

A sequence is one non-negative number of ms a line: line n (from 0) is the constructed time loss of period n — the
n-th period release of a replay since its start, the lead-in's periods included. The same file under every policy,
so period n costs them all the same whatever their refreshes' lengths and pauses (pi05/replay_run.py's --loss-sequence).

  L0  no loss: every period 0                                              (the user's "无扰动 — 正常性能")
  L1  every period a loss drawn uniformly from 0 to 10 ms, independently   (the user's "每拍随机损失 0–10 ms — 轻度波动")
  L2  every period a loss drawn uniformly from 0 to 20 ms, independently   (the user's "每拍随机损失 0–20 ms — 中等波动")
  L3  bursts: 2, 3 or 4 consecutive periods at BURST_MS each (each as likely), after a quiet gap of GAP_MIN … GAP_MAX
      periods (each as likely) — the first segment a gap                 (the user's "随机出现连续2–4拍扰动 — 突发负载";
                                                                          its loss size and its gaps are this batch's choice)

Every file has LENGTH periods: the most a replay can run is the lead-in's 8 + 14 per refresh (the loop gives a refresh
up as stuck beyond 3 × the plan's 4 periods + 2), so 4096 cover 250 refreshes and, as a prefix, 50. The seed is fixed;
the values are rounded to a microsecond. on_sequences.json has the definitions as run and each file's sha256.
"""
import hashlib
import json
import pathlib
import random
import statistics

HERE = pathlib.Path(__file__).resolve().parent
LENGTH = 4096
SEED = 20261217
BURST_MS = 20.0            # L3: each perturbed period's loss (Step 6.4's E2 size: where the quota has a choice)
GAP_MIN, GAP_MAX = 2, 10   # L3: the quiet periods between two bursts
ENVIRONMENTS = {
    "L0": "no loss",
    "L1": "every period uniformly 0–10 ms",
    "L2": "every period uniformly 0–20 ms",
    "L3": f"bursts of 2–4 periods at {BURST_MS:g} ms, gaps of {GAP_MIN}–{GAP_MAX} quiet periods",
}


def make(name):
    """The sequence of an environment: [LENGTH] losses in ms."""
    rng = random.Random(SEED + int(name[1]))
    if name == "L0":
        return [0.0] * LENGTH
    if name in ("L1", "L2"):
        top = 10.0 if name == "L1" else 20.0
        return [round(rng.uniform(0.0, top), 3) for _ in range(LENGTH)]
    if name == "L3":
        out = []
        while len(out) < LENGTH:
            out += [0.0] * rng.randint(GAP_MIN, GAP_MAX)
            out += [BURST_MS] * rng.randint(2, 4)
        return out[:LENGTH]
    raise SystemExit(f"no environment {name}")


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
            "run_lengths": dict(sorted(__import__("collections").Counter(runs).items()))}


def text_of(name, what, values):
    """A sequence file's text: one comment line, then the loss of a period a line (on_freeze.py checks a file against it)."""
    return "\n".join([f"# Step 6.5 {name}: {what}; line n (from 0) = the loss of period n in ms; seed {SEED + int(name[1])}; "
                      f"made by make_sequences.py — every policy of the batch reads this same file"] + [f"{v:.3f}" for v in values]) + "\n"


def record_of(name, what, values, digest):
    """A sequence file's record in on_sequences.json."""
    return {"environment": name, "rule": what, "seed": SEED + int(name[1]), "sha256": digest, **describe(values)}


def main():
    meta = {"length": LENGTH, "seed": SEED, "burst_ms": BURST_MS, "gap_min": GAP_MIN, "gap_max": GAP_MAX, "files": {}}
    for name, what in ENVIRONMENTS.items():
        values = make(name)
        path = HERE / f"seq_{name}.txt"
        path.write_text(text_of(name, what, values))
        meta["files"][f"seq_{name}.txt"] = record_of(name, what, values, hashlib.sha256(path.read_bytes()).hexdigest())
        print(f"seq_{name}.txt  sha256 {meta['files'][f'seq_{name}.txt']['sha256'][:16]}…  {describe(values)}")
    (HERE / "on_sequences.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print("wrote on_sequences.json")


if __name__ == "__main__":
    main()
