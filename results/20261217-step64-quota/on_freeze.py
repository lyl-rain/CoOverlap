#!/usr/bin/env python3
"""Freezes Step 6.4 for the board (results/20261217-step64-quota): the decision table, the window list and the
expectations — the user's "Step 6.4：验证动态 TPC 配额调整的独立价值" and "第一批建议只做六个窗口 … 每个窗口先做 50 次
刷新" of 2026-12-17.

    python3 -B on_freeze.py          (in the batch folder, on the Mac; after make_pins.sh)

1. Checks that this batch is made of what it says, and changes nothing it was told not to:
   - the table is what on_tables.py compiles from codex/'s frozen copies (Step 6.2's copies, byte for byte) with
     Step 6.2's compiler, objective, guard profile and margin — only the edge sets (two tables) are this step's;
   - the tree's pi05/replay_run.py and online_policy.py are the versions the tests ran on (md5), m3.py the version
     Step 6.2's drivers pinned, and driver.sh's pins are those (make_pins.sh wrote them);
   - on_windows_frozen.csv is what make_windows.py writes (nothing edited by hand);
   - Step 6.3's frozen files still carry the hashes of its on_frozen.sha256.
2. Writes on_expectations.txt — the checks on the tables, the pre-screening, the six windows with their deterministic
   expectations and margins on the frozen times, the stages on the board, how to read them — and on_frozen.sha256 over
   the three files; on_frozen.meta.json says how and when. Once: a frozen file is never re-frozen here.
"""
import csv
import hashlib
import json
import pathlib
import re
import sys
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "pi05"))
import on                                       # noqa: E402
import on_tables                                # noqa: E402
import online_policy                            # noqa: E402

ROOT = HERE.parent.parent
S63 = HERE.parent / "20261217-step63-return"    # Step 6.3: read, never written (it ran before this batch)
TABLE = "table_P180.json"
FROZEN = (TABLE, "on_windows_frozen.csv", "on_expectations.txt")
PINS = {"REPLAY_MD5": "replay_run.py", "POLICY_MD5": "online_policy.py", "M3_MD5": "m3.py"}
SMOKES = {"s64-E2-B-r1": "B 的 E2 路径：带一层的串行周期第一次在板上运行（Expert 任务独占 8 个 TPC，再在全 GPU 上跑 1 层）",
          "s64-E2-F-r1": "Full 的 E2 路径：1/7 这一侧第一次在板上发射（VLM 1 个 TPC、Expert 任务 7 个），每拍 2 层"}


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def as_made():
    """What this batch is made of, checked; -> (the table's sha256, the window rows, the code's md5s)."""
    import make_windows
    built = on_tables.build()
    table = json.loads((HERE / TABLE).read_text())
    if table != built:
        raise SystemExit(f"{TABLE} is not what on_tables.py compiles from the frozen copies: not freezing an edited table")
    for line in (S63 / "on_frozen.sha256").read_text().splitlines():
        want, name = line.split()
        if sha256(S63 / name) != want:
            raise SystemExit(f"Step 6.3's {name} no longer carries the hash of its on_frozen.sha256: that batch was edited")
    code = {name: md5(ROOT / "pi05" / name) for name in PINS.values()}
    driver = (HERE / "driver.sh").read_text()
    for pin, name in PINS.items():
        got = re.search(rf"^{pin}=(\S+)", driver, re.M).group(1)
        if got != code[name]:
            raise SystemExit(f"driver.sh's {pin} is {got}, the tree's pi05/{name} is {code[name]}: run make_pins.sh after the last edit")
    if code["m3.py"] != "395729d5b59725296b35a0b76dcf85e0":
        raise SystemExit("pi05/m3.py is not the version Step 6.2's drivers pinned: this batch reads its fixed conditions through it")
    rows = make_windows.windows()
    with open(HERE / "on_windows_frozen.csv") as f:
        listed = list(csv.DictReader(f))
    if [{k: str(v) for k, v in r.items()} for r in rows] != listed:
        raise SystemExit("on_windows_frozen.csv is not what make_windows.py writes: not freezing an edited list")
    return sha256(HERE / TABLE), rows, code


def expectations(digest, rows, checks, work, results, when, code):
    """The frozen expectations' text: on_tables' draft with the stage on the board and how to read it."""
    policy = on.policy()
    L = [f"Step 6.4 — 跑前预期（冻结 {when:%Y-%m-%d %H:%M}）：动态 TPC 配额调整的独立价值，B 固定配额对 Full 动态配额，6 窗", "=" * 100,
         "配置 = 你的第一批（2026-12-17）：P = 180 ms，X = 0，Expert 每周期 10 步，周期安全余量 3 ms，五模型 guard，机会式追加关闭；",
         "    E1 第二拍 20 ms；E2 第二、三拍各 20 ms；E3 第二、三拍各 8 ms；每组两种策略（B / Full），每窗 50 刷新，lead-in 8。",
         "两种策略：同一原计划（SigLIP+2 | 6 | 6 | 4，2/6）、同一组捕获的图（配额 1、2）、同一性能模型 / 配额菜单 / 目标函数 / 安全余量；",
         "    只差表里可发射的边 — B = 配额 2 的边 + 串行（可动态减层、串行、暂停）；Full 再加 1/7 的边。延迟在对应拍的调度决策前注入，",
         "    释放时钟不变，调度器不知道后续拍是否扰动，暂停后不重复注入同一次损失。",
         f"决策表 {TABLE} sha256 {digest}，由 Step 6.2 的编译器（Codex 的 decisions.compile_table）从 codex/ 的冻结副本编出（与 Step 6.2 同一组副本）。",
         "代码：pi05/replay_run.py " + code["replay_run.py"] + "（加 --tick-loss 与两种策略），pi05/online_policy.py " + code["online_policy.py"]
           + "（策略 fixedq / dynq），pi05/m3.py " + code["m3.py"] + "。", ""]
    text = on_tables.expect_text(policy.table, checks, work, results).splitlines()
    L += text[next(i for i, line in enumerate(text) if line.startswith("1. 策略检查")):]   # the draft's sections 1-3: the checks, the pre-screening, the paths
    L += ["",
          "   冻结时间上的门限（各拍延迟下两种策略各走哪条边）：纯 PG 周期在 d ≤ 11.72 ms 仍是 2/6 的边；11.72 < d ≤ 25.44 ms 时",
          "       Full 取 2 层 @1/7，25.44 < d ≤ 29.18 取 1 层 @1/7；B 在 11.72 < d ≤ 27.98 ms 取 1 层串行。注入 20 ms 后 d ≈ 20.1–20.5 ms，",
          "       离两边的门限都有 4 ms 以上；注入 8 ms 后 d ≈ 8.1–8.5 ms，仍是 2/6 的边（减层，不换配额）。",
          "   1/7 的边也在原计划之外的前缀上、d 很小时被表选中（Expert 任务在 7 个 TPC 上更快，余量更大）：SigLIP 所在的第 1 拍从不取 1/7。",
          "",
          "4. 上板分两级",
          "   冒烟级（锁频，各 3 个刷新，整份检查读回）— 两条路径在板上都是新的："]
    for window, what in SMOKES.items():
        L.append(f"     {window:14s} {what}")
    L += ["   正式级：第 3 节的六窗，各 50 刷新，lead-in 8，冻结顺序 E1-B、E1-F、E2-B、E2-F、E3-B、E3-F（同一实验的两窗相邻运行）。",
          "   若 E2 的短测成立（Full 5 拍、B 6 拍，按时五拍率与首个动作如预期），再按你的安排做三个独立锁频窗口的重复验证 — 另行冻结，不在本批。",
          "",
          "5. 读法",
          "  - 这是待检验的预期，不是结果。冻结时间与板上的差别，按 Step 6.3 两个 R0 窗（各 250 刷新，2/6 共执行）对它们自己的冻结表读出：",
          "    Expert 任务在板上比冻结时间慢 0.05–0.91 ms，联合响应快 0.63 ms 到慢 0.23 ms；1/7 与串行带层这两种周期板上没有实测过，",
          "    以实测为准 — 每一拍的决策由那一拍实测的 d 查冻结表做出，检查逐拍按实测重算。",
          "  - 每拍延迟是构造的（释放后 time.sleep）；该拍的 d 含它；一个刷新的每一拍各注入一次，没跑到的拍不注入（提前完成、被放弃）。",
          "  - 「按时五拍」把拍数与超期合在一起：6 拍的刷新即使零违约也不算；首个动作 = 新 KV 上第一个动作的 Expert 任务完成时刻，",
          "    由首个读者落在哪一次 Expert 周期释放上决定（k 拍完成的刷新在第 k·P 之后的那一拍读），所以 k 从 6 到 5 才会让动作早一个周期。",
          "  - E2 里 Full 的 1/7 拍在冻结时间上余量最小：Expert 9.13 ms、联合 5.44 ms；B 的串行拍 21.45 / 7.98 ms。板上的 1/7 若比模型慢 5 ms 以上，",
          "    联合响应会超期 — 按违约计，不掩盖。", "  （本文件由 on_freeze.py 生成；冻结后不再改动。）"]
    return "\n".join(L) + "\n"


def main():
    if (HERE / "on_frozen.sha256").exists():
        raise SystemExit("on_frozen.sha256 is already here: the table, the window list and the expectations are frozen")
    digest, rows, code = as_made()
    policy = on.policy()
    checks = on_tables.check(policy, {name: set(ids) for name, ids in policy.table["allowed"].items()})
    work = on_tables.prescreening(policy)
    results = on_tables.expectations(policy)
    when = datetime.now()
    print("the table is what on_tables.py compiles from the frozen copies; the window list is what make_windows.py writes; "
          "the tree's replay_run.py, online_policy.py and m3.py are driver.sh's pins")
    print(f"the window list: {len(rows)} windows")
    (HERE / "on_expectations.txt").write_text(expectations(digest, rows, checks, work, results, when, code))
    with open(HERE / "on_frozen.sha256", "w") as f:
        for name in FROZEN:
            f.write(f"{sha256(HERE / name)}  {name}\n")
    meta = {"when": when.strftime("%Y-%m-%d %H:%M:%S"), "step": "6.4", "table_sha256": digest, "windows": len(rows), "code": code,
            "policies": ["fixedq", "dynq"], "experiments": {k: {str(t): x for t, x in v.items()} for k, v in on_tables.EXPERIMENTS.items()},
            "period_ms": 180.0, "expert_gate_ms": list(on.EXPERT_GATE), "refreshes": on.REFRESHES, "lead_in": on.LEAD_IN, "margin_ms": 3.0,
            "capture_quotas": list(on_tables.MENU), "codex": on_tables.verified_copies(),
            "smokes": [{"window": w, "refreshes": 3} for w in SMOKES]}
    (HERE / "on_frozen.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    print((HERE / "on_frozen.sha256").read_text().rstrip())
    print(f"frozen at {when:%Y-%m-%d %H:%M:%S}: on_expectations.txt, on_frozen.sha256, on_frozen.meta.json")


if __name__ == "__main__":
    main()
