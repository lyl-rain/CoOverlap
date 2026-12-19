#!/usr/bin/env python3
"""The tables of the closing batch of 2026-12-12 (results/20261212-budget-cpu) beside the replay batches before it,
from the files on disk. Two tables, numbers only — what they mean is the student's.

  --budgets   every clean or loaded cell by period budget (180, 185, 200 ms), configuration (s1 the serial baseline,
              s2 the serial re-split, s4 the serial scheme re-split for the loose budget with one sub-block a period
              — SigLIP + 2,6,6,4, five sub-blocks, k = 5 —, s4b the same split with SigLIP and the 2-layer block in
              the first period, the plan 2,1,1,1, k = 4, of the follow-up results/20261213-serial-k4; c3 the fixed
              2/6 plan) and load, on the lock's CPU setting (the earlier batches' only setting): windows, violation
              rate, period response, the refresh's ready time under both readings, and c3's gain over s2, s4, s4b and
              s1. A window of a lower CPU frequency or of the pinned replay is not in it.
  --page      the same for the route page (results/20261211-route-page/draft.md), as markdown: the loose budget's
              block (the cells at P = 200 ms) and the CPU setting's block (the rows of --cpu), to be pasted there
  --cpu       at P = 180 ms, where the host's costs sit closest to the deadline: configuration x CPU setting (max,
              f1497, f1113, pin) x load — the host-side costs per period (the wake-up after the release, the VLM
              side's start after the period's start, the events-to-notification delay), the pieces' times, the
              response and the violations, the ready time; then each setting against max.
The setting is read from the window's name (results/20261212-budget-cpu names it); windows of the batches before
are on max. A window whose folder carries another account's process in its .foreign file shows how many samples
(the driver kept it: one or two). Plain python3, no torch.
Usage: closing_table.py --budgets|--cpu <batch folder>..."""
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import replay_table as rt  # noqa: E402

MAIN = rt.MAIN
SKIP = ("smoke", "probe", "pre-smoke", "failed", "lv-")   # and every discarded attempt (<window>.attempt<n>)
SETTINGS = ("max", "f1497", "f1113", "pin")
SETTING_TEXT = {"max": "2201.6 MHz, not pinned", "f1497": "1497.6 MHz", "f1113": "1113.6 MHz",
                "pin": "2201.6 MHz, the replay on cores 0,1,4,7,8,11"}
NAME = {"s1": "serial baseline, k = 8", "s2": "serial re-split, k = 6", "s4": "serial 2,6,6,4, k = 5",
        "s4b": "serial 2,6,6,4, k = 4", "c3": "fixed 2/6, k = 4"}
NOTE = {"s4": "one sub-block a period", "s4b": "SigLIP and the 2-layer block in the first period, the plan 2,1,1,1"}
ORDER = ("s1", "s2", "s4", "s4b", "c3")
LOADS = ("clean", "cpu", "camera", "mem")


def setting_of(name):
    for tag in SETTINGS[1:]:
        if f"-{tag}-" in name:
            return tag
    return "max"


def tag_of(run):
    """s1, s2, s4 and s4b (serial, SigLIP + 2,6,6,4: the loose budget's own split, one sub-block a period or with the
    plan 2,1,1,1), c3 — or None for anything else the batches also measured (two streams, the other splits and plans,
    the return)."""
    mode, quota, split, plan, text = rt.configuration(run)
    if mode == "serial":
        if split == (2, 6, 6, 4):
            return "s4b" if tuple(plan) == (2, 1, 1, 1) else "s4"
        return "s1" if split == rt.BASELINE else "s2"
    if mode == "fixed" and split == (2, 6, 6, 4) and plan == (2, 1, 1, 1):
        return "c3"
    return None


def load_of(run):
    text = run.get("interference")
    return (text or "clean").split(":")[0].split(" ")[0].lower() if text else "clean"


def load_windows(folders):
    out = []
    for folder in folders:
        folder = pathlib.Path(folder)
        for run in [r for window in sorted(folder.iterdir()) if (window / "summary_replay.json").exists() for r in rt.read(window)]:
            if ".attempt" in run["window"] or any(run["window"].startswith(s) or f".{s}" in run["window"] for s in SKIP):
                continue
            foreign = folder / f"{run['window']}.foreign"
            tag = tag_of(run)
            if tag is None:
                continue
            run.update(tag=tag, load=load_of(run), setting=setting_of(run["window"]),
                       batch=folder.name, foreign=sum(1 for _ in open(foreign)) if foreign.exists() else 0)
            out.append(run)
    return out


def med(values):
    return statistics.median(values) if values else float("nan")


def span(values, digits=2, unit=""):
    """min–max of a cell's window figures; one figure when there is one window."""
    values = sorted(values)
    if not values:
        return "—"
    if len(values) == 1 or abs(values[0] - values[-1]) < 10 ** (-digits) / 2:
        return f"{values[0]:.{digits}f}{unit}"
    return f"{values[0]:.{digits}f}–{values[-1]:.{digits}f}{unit}"


def rate(run):
    return 100.0 * run["summary"]["period_violations"] / len(run["rows"])


def ready(run, mark):
    return med([float(r[mark]) for r in run["refresh"] if r.get(mark) not in (None, "")])


def gain(ours, theirs, mark):
    """the median over the cell's window pairs of (1 − c3/something), in %"""
    if not ours or not theirs:
        return None
    a = [ready(run, mark) for run in ours]
    b = [ready(run, mark) for run in theirs]
    return 100.0 * (1 - med([x / y for x in a for y in b]))


def budget_table(windows):
    windows = [w for w in windows if w["setting"] == "max"]
    print("Table A — by period budget, configuration and load, on the lock's CPU setting (2201.6 MHz, not pinned).")
    print("viol. = periods with the main mark (release -> the host's completion notification of both pieces) above P; ready = the")
    print("refresh's ready median per window; 'end' = the tool's stamp (both pieces notified), 'VLM' = task book §7.2's (all VLM work")
    print("done; derived from the files for these windows). Intervals = least–greatest over a cell's windows; fgn = windows with")
    print("another account's process noted (samples of 5 s), kept by the driver.")
    for t in ("s4", "s4b"):
        print(f"  {NAME[t]}: {NOTE[t]}")
    for period in sorted({w["period"] for w in windows}):
        print(f"\nP = {period:g} ms")
        print("  load    configuration           n  viol. %       response median      p99          max  | ready end (ms)         ready VLM (ms)       | c3 against s2 / s1 (end | VLM)      fgn")
        for load in LOADS:
            here = {t: [w for w in windows if w["period"] == period and w["load"] == load and w["tag"] == t] for t in ORDER}
            if not any(here.values()):
                continue
            for t in ORDER:
                v = here[t]
                if not v:
                    continue
                text = ""
                if t == "c3":
                    def g(mark, other):
                        x = gain(v, here[other], mark)
                        return f"−{x:.1f} %" if x is not None else "—"
                    text = f"{g('ready_wall_ms', 's2')} / {g('ready_wall_ms', 's1')}  |  {g('ready_vlm_wall_ms', 's2')} / {g('ready_vlm_wall_ms', 's1')}"
                elif t in ("s2", "s4") and here["s1"]:
                    x = gain(v, here["s1"], "ready_wall_ms")
                    text = f"−{x:.1f} % vs baseline" if x is not None else "—"
                after = []
                if t == "c3":   # against the serial scheme re-split for this budget, in both of its forms
                    for other in ("s4", "s4b"):
                        a = [100 * (1 - ready(x, "ready_wall_ms") / ready(y, "ready_wall_ms")) for x in v for y in here[other]]
                        b = [100 * (1 - ready(x, "ready_vlm_wall_ms") / ready(y, "ready_vlm_wall_ms")) for x in v for y in here[other]]
                        if a:
                            after.append(f"          {NAME[other]} ({NOTE[other]}): c3 is −{min(a):.1f}…−{max(a):.1f} % by the period's end, "
                                         f"−{min(b):.1f}…−{max(b):.1f} % by §7.2")
                fgn = [w["foreign"] for w in v if w["foreign"]]
                print(f"  {load:6s}  {NAME[t]:22s} {len(v):d}  {span([rate(w) for w in v], 2):13s}  "
                      f"{span([w['summary'][MAIN]['median'] for w in v]):19s}  {span([w['summary'][MAIN]['p99'] for w in v]):10s}  "
                      f"{span([w['summary'][MAIN]['max'] for w in v]):8s}  | {span([ready(w, 'ready_wall_ms') for w in v]):20s}  "
                      f"{span([ready(w, 'ready_vlm_wall_ms') for w in v], 2):19s}  | {text:32s} {','.join(map(str, fgn)) if fgn else ''}")
                # the single windows of a cell: their own figures, so nothing is hidden by a one-window "interval"
                if len(v) <= 3 and (rate(v[0]) > 0 or len({round(rate(w), 2) for w in v}) > 1):
                    print(f"          {'':22s}    per window, viol. %: {', '.join(f'{rate(w):.2f}' for w in v)}; response max: {', '.join(f"{w['summary'][MAIN]['max']:.2f}" for w in v)}")
                for line in after:
                    print(line)


def host_costs(run):
    rows = run["rows"]
    co = run["mode"] != "serial"
    return {
        "wake med": med([r["wake_late_ms"] for r in rows]),
        "wake max": max(r["wake_late_ms"] for r in rows),
        "vstart med": med([r["vlm_start_ms"] for r in rows if r["blocks"] and r["vlm_start_ms"] is not None]) if co else None,
        "vstart p99": rt.quantile([r["vlm_start_ms"] for r in rows if r["blocks"] and r["vlm_start_ms"] is not None], 0.99) if co else None,
        "note med": med([r[MAIN] - r["period_response_ms"] for r in rows]),
        "note max": max(r[MAIN] - r["period_response_ms"] for r in rows),
        "expert med": med([r["expert_ms"] for r in rows]),
        "expert max": max(r["expert_ms"] for r in rows),
        "vlm med": med([r["vlm_ms"] for r in rows if r["blocks"]]),
        "late wake": sum(r["wake_late_ms"] > 1.0 for r in rows),
    }


def cpu_table(windows):
    windows = [w for w in windows if w["period"] == 180]
    print("\nTable B — the CPU setting at P = 180 ms (the tight budget). Host-side costs per period from the windows' rows: wake = the")
    print("host's wake-up after the planned release; vstart = the VLM side's first launch after the period's first one (a co-run);")
    print("note = the last piece's CUDA event -> the host's completion notification; late = periods waking more than 1 ms late;")
    print("expert = the Expert job by events; vlm = the VLM side of a period by events, medians over its sub-blocks. Intervals as in A.")
    for load in ("clean", "cpu"):
        if not any(w["load"] == load for w in windows):
            continue
        print(f"\nunder: {load}")
        print("  configuration           setting  n  wake med   max   vstart med   p99    note med    max  | expert   vlm  | response median       max  viol. %      | ready end        ready VLM       fgn")
        for t in ORDER:
            for setting in SETTINGS:
                v = [w for w in windows if w["load"] == load and w["tag"] == t and w["setting"] == setting]
                if not v:
                    continue
                costs = [host_costs(w) for w in v]
                vs = [c["vstart med"] for c in costs if c["vstart med"] is not None]
                vp = [c["vstart p99"] for c in costs if c["vstart p99"] is not None]
                vtext = f"{span(vs, 2):9s} {span(vp, 2):7s}" if vs else f"{'—':9s} {'—':7s}"
                fgn = [w["foreign"] for w in v if w["foreign"]]
                print(f"  {NAME[t]:22s} {SETTING_TEXT[setting][:28]:28s} {len(v):d}  {span([c['wake med'] for c in costs], 3):8s} "
                      f"{max(c['wake max'] for c in costs):6.2f}  {vtext}  {span([c['note med'] for c in costs], 2):8s} "
                      f"{max(c['note max'] for c in costs):7.2f}  | {span([c['expert med'] for c in costs], 1):6s} "
                      f"{span([c['vlm med'] for c in costs], 1):7s}  | {span([w['summary'][MAIN]['median'] for w in v]):18s} "
                      f"{span([w['summary'][MAIN]['max'] for w in v]):8s}  {span([rate(w) for w in v], 2):12s}  | "
                      f"{span([ready(w, 'ready_wall_ms') for w in v]):14s}  {span([ready(w, 'ready_vlm_wall_ms') for w in v]):14s}  "
                      f"{','.join(map(str, fgn)) if fgn else ''}")
        print(f"\nunder: {load} — each setting against max, per configuration: the medians over the windows of the host-side costs and")
        print("  the response, and their difference from max's (a negative response or ready time is faster; a positive cost is larger)")
        for t in ORDER:
            base = [w for w in windows if w["load"] == load and w["tag"] == t and w["setting"] == "max"]
            if not base:
                continue
            b = [host_costs(w) for w in base]
            keys = ("wake med", "note med", "expert med", "vlm med")
            print(f"  {NAME[t]}")
            print(f"    {'setting':8s} n  " + "  ".join(f"{k + ' med':>12s}" for k in keys) + "  " + f"{'response med':>13s} {'response max':>13s} {'viol. %':>9s} {'ready end':>10s} {'ready VLM':>10s}  late wakes")
            for setting in SETTINGS:
                v = [w for w in windows if w["load"] == load and w["tag"] == t and w["setting"] == setting]
                if not v:
                    continue
                c = [host_costs(w) for w in v]
                cells = []
                for k in keys:
                    a, z = med([x[k] for x in c if x[k] is not None]), med([x[k] for x in b if x[k] is not None])
                    digits = 3 if k.startswith("wake") else 1
                    cells.append(f"{a:.{digits}f} ({a - z:+.{digits}f})")
                ra, rb = med([w["summary"][MAIN]["median"] for w in v]), med([w["summary"][MAIN]["median"] for w in base])
                ma, mb = med([w["summary"][MAIN]["max"] for w in v]), med([w["summary"][MAIN]["max"] for w in base])
                ea, eb = ready_mean(v, "ready_wall_ms"), ready_mean(base, "ready_wall_ms")
                va, vb = ready_mean(v, "ready_vlm_wall_ms"), ready_mean(base, "ready_vlm_wall_ms")
                print(f"    {setting:8s} {len(v):d}  " + "  ".join(f"{x:>12s}" for x in cells)
                      + f"  {ra:8.2f} ({ra - rb:+5.2f})  {ma:8.2f} ({ma - mb:+5.2f})  {span([rate(w) for w in v], 2):>9s}  "
                      + f"{ea:6.1f} ({ea - eb:+5.1f})  {va:6.1f} ({va - vb:+5.1f})  {sum(x['late wake'] for x in c)}")


def page_blocks(windows):
    """Markdown for the route page: the loose budget's block and the CPU setting's block, from the windows given."""
    loose = sorted({w["period"] for w in windows if w["setting"] == "max" and w["period"] not in (180,185)})
    for period in loose:
        print(f"\n<!-- page: loose budget, P = {period:g} ms -->")
        print("| P | 对照 | 无负载 | camera | mem |")
        print("|---|---|---|---|---|")
        here = {(t, l): [w for w in windows if w["period"] == period and w["load"] == l and w["tag"] == t and w["setting"] == "max"]
                for t in NAME for l in ("clean", "camera", "mem")}
        if not any(here.values()):
            print("| 200 | （这一档还没有窗） | | | |")
        for t in ("c3", "s4b", "s4", "s2", "s1"):
            cells = []
            for l in ("clean", "camera", "mem"):
                v = here[(t, l)]
                cells.append(f"{span([ready(w, 'ready_vlm_wall_ms') for w in v])}（{len(v)} 窗）" if v else "—")
            label = {"c3": "候选 k=4（共跑）", "s4b": "串行 k=4（SigLIP + 2,6,6,4，首周期 SigLIP + 2 层块，plan 2,1,1,1）",
                     "s4": "串行 k=5（同一切分，每周期一个子块）", "s2": "重切 k=6", "s1": "基线 k=8"}[t]
            print(f"| {period:g} | {label} | " + " | ".join(cells) + " |")
        for other, text in (("s4b", "候选对串行 k=4（为这一档重切、重排）"), ("s4", "候选对串行 k=5（重切、每周期一个子块）"),
                            ("s2", "候选对重切 k=6"), ("s1", "候选对基线")):
            cells = []
            for l in ("clean", "camera", "mem"):
                g = [100 * (1 - ready(x, "ready_vlm_wall_ms") / ready(y, "ready_vlm_wall_ms")) for x in here[("c3", l)] for y in here[(other, l)]]
                cells.append(f"**−{min(g):.1f}…−{max(g):.1f} %**" if g else "—")
            print(f"| {period:g} | {text} | " + " | ".join(cells) + " |")
        print(f"\n违约率（P = {period:g} ms）：")
        print("| 配置 | 无负载 | camera | mem | 周期响应 max，无负载 |")
        print("|---|---|---|---|---|")
        for t in ORDER:
            cells = [span([rate(w) for w in here[(t, l)]], 2) + (f" %（{len(here[(t, l)])} 窗）" if here[(t, l)] else "") for l in ("clean", "camera", "mem")]
            print(f"| {NAME[t]} | " + " | ".join(cells) + f" | {span([w['summary'][MAIN]['max'] for w in here[(t, 'clean')]])} |")
    print("\n<!-- page: the CPU setting at P = 180 ms -->")
    print("| 配置 | 设置 | 窗数 | 唤醒 中位 / 最大 (ms) | VLM 侧首launch 中位 / p99 (ms) | 事件→通知 中位 / 最大 (ms) | 周期响应 中位 / 最大 (ms) | 违约 % | 就绪 周期末 / §7.2 (ms) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for load in ("clean", "cpu"):
        if not any(w["load"] == load and w["setting"] != "max" for w in windows) and load == "cpu":
            continue
        for t in ORDER:
            for setting in SETTINGS:
                v = [w for w in windows if w["period"] == 180 and w["load"] == load and w["tag"] == t and w["setting"] == setting]
                if not v:
                    continue
                c = [host_costs(w) for w in v]
                vs = [x["vstart med"] for x in c if x["vstart med"] is not None]
                vp = [x["vstart p99"] for x in c if x["vstart p99"] is not None]
                vtext = f"{span(vs, 2)} / {span(vp, 2)}" if vs else "—"
                print(f"| {NAME[t]}{'（cpu 负载）' if load == 'cpu' else ''} | {SETTING_TEXT[setting]} | {len(v)} | "
                      f"{span([x['wake med'] for x in c], 3)} / {max(x['wake max'] for x in c):.2f} | {vtext} | "
                      f"{span([x['note med'] for x in c], 2)} / {max(x['note max'] for x in c):.2f} | "
                      f"{span([w['summary'][MAIN]['median'] for w in v])} / {span([w['summary'][MAIN]['max'] for w in v])} | "
                      f"{span([rate(w) for w in v], 2)} | {span([ready(w, 'ready_wall_ms') for w in v])} / {span([ready(w, 'ready_vlm_wall_ms') for w in v])} |")


def ready_mean(windows_, mark):
    return med([ready(w, mark) for w in windows_])


if __name__ == "__main__":
    args = sys.argv[1:]
    which = [a for a in args if a.startswith("--")]
    folders = [a for a in args if not a.startswith("--")]
    windows = load_windows(folders)
    print(f"{len(windows)} windows from {len(folders)} batch folders: " + ", ".join(sorted({f.name for f in map(pathlib.Path, folders)})))
    print(f"({sum(1 for w in windows if w['setting'] != 'max')} of them on another CPU setting than the lock's)")
    if "--budgets" in which or not which:
        budget_table(windows)
    if "--cpu" in which or not which:
        cpu_table(windows)
    if "--page" in which:
        print("\n===== blocks for the route page =====")
        page_blocks(windows)
