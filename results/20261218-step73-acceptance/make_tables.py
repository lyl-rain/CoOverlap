#!/usr/bin/env python3
"""Step 7.3's two decision tables, the window list and the frozen list (results/20261218-step73-acceptance) — made on the
Mac before the run, from the frozen timing table through Step 7.2's entry, never typed:

    table_P188_publish_adaptive.json   Smoke-2: Codex's compiler's table over quotas 1–7 at 188 ms (pi05.schedulers.online_table
                                       with every quota — byte for byte tools/pi05_full_tpc.py's output), the Step 7.2 adaptive
                                       scheduler's plan SigLIP+2@2 | 6@2 | 6@2 | 4@3
    table_P188_publish_q3.json         Smoke-1: the same compiler over the edges of quota 3 and the serial ones — the best single
                                       quota at 188 ms (Step 7.2's best-fixed: SigLIP+1@3 | 6@3 | 6@3 | 5@3), menu_quotas [3]

and what the run is read against afterwards: acc_windows.csv (the two windows), acc_expectations.txt (acc.py's table and
expect for both), online_policy.py (the carried module the frozen copy is made of: pi05/online_policy.py of the Mac's tree,
with the best_publish_suffix rule the tables carry — the AGX's live tree still has Step 6.4's, which this batch does not
touch), acc_frozen.sha256 (all of these and the batch's two scripts).

Usage: python3 -B make_tables.py   (in the batch folder; reads ../../pi05 and ../../results/20261218-step72-schedulers/codex/timing.csv)"""
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import pi05.schedulers as S  # noqa: E402

BUDGET = 188.0
FULL, ONE = "table_P188_publish_adaptive.json", "table_P188_publish_q3.json"
WINDOWS = [("s73-Smoke1", "最优单一配额", ONE), ("s73-Smoke2", "全配额调度", FULL)]
FROZEN = (FULL, ONE, "acc_windows.csv", "acc_expectations.txt", "online_policy.py", "acc_run.py", "acc.py")
# the warm-up's Expert job, as acc_run.py's --expect-expert-ms takes it (a single PaliGemma layer beside the whole Expert
# job under the original plan's quota). 2/6: Step 6.2's gate (150–160; the board measured 154.4 with single-layer graphs,
# results/20261214-budget-sweep). 3/5: never measured with single-layer graphs — the block-graph windows at 3/5 measured
# 172.9–185.1 (results/20261216-step61-static-plans), so a wide gate that only catches another job on the board or unlocked clocks
GATE = {ONE: (160, 190), FULL: (150, 160)}


def main():
    edges, timing = S.load_timing()
    res = S.solve_budget(edges, BUDGET)
    full, full_text = S.online_table(edges, BUDGET)
    one_quota = sorted({e.q for e in res["plans"]["best-fixed"] if e.q != S.TPCS})
    assert len(one_quota) == 1, one_quota
    one, one_text = S.online_table(edges, BUDGET, quotas=one_quota)
    # the tables carry the plans Step 7.2's schedulers give, and each table's lookups walk its own plan when nothing is lost
    plan = lambda table: tuple(table["plan"][str(i)] for i in sorted(table["plan"], key=int))  # noqa: E731
    assert plan(full) == tuple(e.id for e in res["plans"]["dp"]) and S.nominal_trace(full, res["plans"]["dp"])[0]
    assert plan(one) == tuple(e.id for e in res["plans"]["best-fixed"]) and S.nominal_trace(one, res["plans"]["best-fixed"])[0]
    assert one["menu_quotas"] == one_quota and full["menu_quotas"] == list(range(1, 8))
    assert hashlib.sha256(timing.read_bytes()).hexdigest() == S.TIMING_SHA256
    (HERE / FULL).write_text(full_text)
    (HERE / ONE).write_text(one_text)
    (HERE / "acc_windows.csv").write_text(
        "window,scheme,table,budget_ms,refreshes,lead_in,gate_lo,gate_hi\n"
        + "".join(f"{name},{scheme},{table},{BUDGET:g},8,8,{GATE[table][0]},{GATE[table][1]}\n" for name, scheme, table in WINDOWS))
    shutil.copyfile(ROOT / "pi05" / "online_policy.py", HERE / "online_policy.py")
    text = []
    for command in (["table"], ["windows"], ["describe", "--window", WINDOWS[0][0]], ["describe", "--window", WINDOWS[1][0]],
                    ["expect", "--window", WINDOWS[0][0]], ["expect", "--window", WINDOWS[1][0]]):
        out = subprocess.run([sys.executable, "-B", str(HERE / "acc.py"), *command], capture_output=True, text=True, check=True).stdout
        text.append(f"$ acc.py {' '.join(command)}\n{out}")
    (HERE / "acc_expectations.txt").write_text(
        "Step 7.3 — the two smoke windows as frozen before the run (made by make_tables.py from the frozen timing table "
        f"sha256 {S.TIMING_SHA256} through pi05.schedulers.online_table; never edited on the board)\n\n" + "\n".join(text))
    (HERE / "acc_frozen.sha256").write_text("".join(f"{hashlib.sha256((HERE / f).read_bytes()).hexdigest()}  {f}\n" for f in FROZEN))
    for f in FROZEN:
        print(hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16], f)


if __name__ == "__main__":
    main()
