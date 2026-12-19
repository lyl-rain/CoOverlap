#!/usr/bin/env python3
"""Period replay of a chunked-VLM refresh under a fixed period clock — the task book's §2.2, §3.2, §5.1, §5.2,
§5.4 and §7.2.

What runs. A fixed period clock releases period j at r_j = start + j * P on the host's monotonic clock, P being the
budget D (--period-ms). Every period does its mandatory work: an Expert job of --steps denoise steps on the
key/value cache of the last refresh that completed, and the next sub-blocks of the refresh in progress, in chain
order — --blocks-per-period a period, or the next entry of --plan (sub-blocks per period; the entries must add up
to the split's sub-blocks, so one refresh is one plan cycle and k is the plan's length). One refresh is one pass
over every sub-block of the split on one fixed input; a refresh is released every --arrive periods (by default: as
many as one refresh needs on the plan) and a later one waits for the one before it. Nothing else runs on the GPU.

How the two sides of a period are placed (--co-run; the task book's §3.2 and §5.2):
  serial   one stream, Expert first, then the period's sub-blocks: the serial baseline under the clock
  dual     two streams, no partition: the Expert job on one, the period's sub-blocks on the other, both on all
           TPCs (§5.2's plain two streams)
  fixed    two streams under a fixed TPC partition: the VLM's graphs were captured for --vlm-tpcs TPCs (the
           lowest), the Expert's for the others; nothing changes during the period
  return   as fixed while the Expert runs; a sub-block launched after the Expert's completion was seen on the GPU
           runs on all TPCs (§3.2's return at the boundary). The host launches one sub-block at a time and waits
           for the one before to end before it decides on the next; `returns` counts the sub-blocks of the period
           that ran with all TPCs. With one sub-block a period nothing is left to return to: the count says so.
  select   a plan's replay (--select-plan, written by pi05/plan_selector.py from the measured pairing grid): each
           sub-block's entry says how its period runs — serial, as above, or a co-run under a partition of its
           vlm_tpcs TPCs for the VLM and the rest for the Expert job, as fixed at that quota. Every sub-block of a
           period must share one entry. A serial period's sub-blocks count as restricted 0 (on all TPCs), a co-run
           period's as 1; the periods' CSV carries each period's execution, vlm_tpcs and expert_tpcs. Every graph is
           captured once — unmasked, and per distinct quota of the plan on that quota's two sides — and a period runs
           Replay.period with its entry in place of the run's: the serial and the fixed modes' own code.
  online   the online scheduler's replay (--policy with --online-table; Step 6.2, pi05/online_policy.py): the split is
           single layers and every sub-block's graph is captured under each quota of --online-quotas, so any count of
           layers from any prefix of the refresh can run beside the Expert job under any of those quotas. Between two
           periods the policy reads the frozen tables at the prefix reached and the time lost since the release: the
           original plan's edge while it is admitted, else — by policy — another quota, fewer layers, or a pause (the
           Expert job alone this period, the refresh kept; a refresh without a path is abandoned, unpublished). The
           next refresh starts in the period after the one before it ended (--refresh-release after); 'every:N'
           releases one every N periods whatever is in progress and supersedes the one in progress. --first-tick-loss X:
           the first period of every refresh waits X ms after its input snapshot is ready — once per refresh, a pause
           does not bring a second one — the clock and the deadline unchanged. --tick-loss t:X,... (Step 6.4): the
           period t (2 or later) of every refresh waits X ms after its release, before the policy is asked — once per
           refresh in each of those periods, a pause bringing no second one; it shows in that period's d_ms and loss_ms,
           and the policy is told nothing of the periods to come. --loss-sequence FILE (Step 6.5): every period of the
           replay takes one loss from a file — line n the n-th period release since the start, the lead-in's included —
           after its release before the policy is asked; the same file for every policy of a comparison, so all meet
           the same load (seq_ms, the file's value, beside loss_ms, the time the sleep took). --append R2|R3: full-GPU layers appended
           after both sides are done, inside the period's marks (Step 6.3). The periods' CSV carries each period's
           decision (tick, loss_ms, snapshot_ms, d_ms, decision_ms, prefix, status, edge, origin, pause, reader_refresh,
           obs_age_ms, appended); the refreshes' CSV the completed refreshes, incomplete_P*.csv those abandoned or
           superseded; "online" in the summary has the figures: the first period's and all periods' Expert and joint
           violations, the periods a refresh took and how many stayed within the plan's, how many refreshes completed,
           the pauses, the KV's ready time, the first action on the new KV, the backlog and the decision's own time.
In every mode one host thread launches after r_j — the Expert job first, then the sub-blocks; no start gate (the
serial baseline launches the same way) — and waits for both sides; vlm_start_ms is how far after the period's
start the first sub-block began. In every mode the Expert job is one graph of the --steps steps, one launch
(since 2026-12-13, an M3 fixed condition: the same graph optimization for every scheme; the batches before
launched it in the serial mode as a step graph per step, and --mark-steps still does, for untimed smokes): ten
launches take the host about 1.8 ms (measured 2026-12-10, probe_launch.py), and the VLM side would start that
much later in every period. Before the timed replays the job graph and the step graphs run once each from the
same noise and the job's x_t must be the same (the summary names it); a timed replay therefore has no step
marks. Every graph of a co-run holds the smid witness, and before the timed replays one
untimed period runs the Expert job beside every sub-block under the partition, after which each graph's witness is
read: a masked graph that ran on anything but its quota's SMs stops the run (task book §2.1: the mask takes
effect). The proof is in the summary ("co_run" in the environment).

Beside the replay (--interference TEXT): the text goes into the summary's environment as the window's interference.
The load itself is made by another process, pi05/interf_load.py (CPU compute, CPU memory traffic, a camera's transfer
and preprocessing — the task book's §2.1 "固定干扰", §3, §4.3, §5.4), started by the batch's driver before the replay
and ended after it; this tool neither makes nor checks it. Under a load the Expert job of the warm-up periods moves,
so --expect-expert-ms names the range the load gives (results/20261211-replay-interf).

The KV's life cycle (--lifecycle; the task book's §5.1, the user's decisions of 2026-12-11):
Without the flag the reader side is one Blocks object whose key/value cache was built once and never changes, and
the builder side is a second one that every refresh rewrites — versions that never swap. With it the same two
objects become two real versions that do: each is a full Blocks (its own hidden states, key/value cache, rotary
tables, noise buffers) with its own captured graphs, both on the same model weights, so a publish costs no copy.
Every period the reader — the Expert job — binds, at its launch, to the version that is published at that moment
and keeps it for all its --steps steps; the refresh in progress builds another version from its input snapshot.
When the build's last sub-block has been seen done on the GPU (its own event, waited for before the period's join,
so the publish is not held back by the Expert job), the host publishes: from then on new readers bind to the built
version, and the one it replaces goes to a free list. §7.2's ready time is stamped there: T_ready = t_publish −
t_release, with t_release (the snapshot fixed), t_vlm_done (the last sub-block's event), t_publish (the host's
observation of that event, which the refreshes' CSV carries next to t_vlm_done as publish_obs_ms) and t_consume
(the first reader launch on the new version) all recorded. A version returns to the free list only through the
gate: the next build acquires it, and waits (host-side, counted as gate_wait_ms) until every reader that had bound
to it has one GPU event behind it that has fired — §5.1's "旧缓冲等待所有读者的 GPU event 完成后才可复用". Every
period the reader's x_t is compared bitwise against the reference of the input its version was built from
(xt_ok in the periods' CSV; a mismatch stops nothing but is counted, and the batch's check refuses a window with
one). --alternating-inputs makes the refreshes alternate two inputs, A (the run's observation) and B (the same
observation with its images negated: the masks and lengths stay A's), each against its own reference — a stale
version, a publish that did not happen or an early overwrite cannot hide behind one input. On a refresh still
unfinished at its deadline (release + k·P; §7.2: late is counted, nothing is dropped and nothing is re-timed) the
default keeps building and publishes late; --refresh-restart instead discards the partial build once, at the
deadline, and rebuilds from the first sub-block (the readers keep the published version throughout; the counter is
restarted in the refreshes' CSV). Whatever the co-run mode — serial, dual, fixed, return — the life cycle is the
same machinery on the same rules (the user's fairness requirement), and the warm-up runs one complete scratch
refresh so the clock starts with one version published and one free.

Per period (periods.csv), ms:
  release_ms                the planned release of the period, r_j - r_0 = its index * P: fixed, whatever the
                            periods before took (wake_late_ms is measured against it on the host's clock)
  wake_late_ms              r_j -> the host launches the period's work: the period clock's own lateness, and any wait
                            for a period that overran into this one
  expert_ms                 CUDA events: the Expert job's time on the GPU
  expert_response_ms        r_j -> the Expert job done (wake_late_ms + expert_ms; the launch lies in between)
  vlm_start_ms              not serial: the period's start event -> the first sub-block's start
  vlm_ms                    CUDA events: the sub-blocks of the period
  vlm_span_ms               not serial: the start event -> the last sub-block's end, the host's launches and the
                            gaps between the sub-blocks included
  period_response_ms        r_j -> every mandatory piece of the period done, by CUDA events from the launch: the
                            decomposition of the main mark
  period_response_wall_ms   THE MAIN MARK (the user's definition of 2026-12-10): r_j -> the host's completion
                            notification, both on the host's monotonic clock — the later of the Expert job's and the
                            sub-blocks' completion, with the wake-up, the launch and the synchronize's return in it
  on_time                   the main mark within the budget (a violation when not); on_time_events: the event mark's
  expert_on_time            the Expert job done within the budget (by events)
  expert_step_end_ms        with --mark-steps only: each Expert step's end, ms from the period's start event
  blocks                    the sub-blocks the period took, in chain order; layers: their PaliGemma layers
  block                     the last of them (the periods of one sub-block: what the serial baseline ran)
  returns                   --co-run return: the sub-blocks of the period that ran on all TPCs
  restricted                not serial: per sub-block, 1 under the partition, 0 on all TPCs
  execution, vlm_tpcs, expert_tpcs
                            --co-run select only: the period's plan entry (serial, 8, 8; or co-run, q, 8 - q)
A late period is counted, nothing is dropped, and the next period is released at its own r_j all the same.
Per refresh (refreshes.csv): release period, ready period, k (the periods one refresh spans), ready_wall_ms
(r_release -> the host's notification of its last sub-block), ready_ms (the same by CUDA events), busy_ms (the GPU
time of its cycles), periods_late, and the work it ran: layers, expert_jobs (one a period), denoise_steps.
At the start (2026-12-13, the M3 fixed conditions) the tool reads from the objects what every graph froze — each
object's prefix positions, every layer's key/value length, the batch — and stops unless they are what the summary
names (the 2026-12-10 lesson: a log line that said 561 over blocks computing 968); it records the GPU, the model's
parameters and buffers by dtype and the frequencies the board runs at (sysfs, at the start and at the end), and with
--expect-clocks it stops before the clock unless every CPU cluster, the GPU and the memory controller are at the
given frequencies.
The first --lead-in periods of the clock run the plan on a scratch refresh and are the cold start, listed apart
(leadin_P*.csv, and "lead_in_figures" in the summary): the first sleep and the GPU's first work after a pause are
not the steady state (the task book's §5.2). The counted periods start with a refresh released in their first one.

The summary (summary_replay.json) has, per budget, the distributions of the marks (n, min, median, p99, p99.9, max;
p99 by linear interpolation), the main mark per period composition (SigLIP's periods apart) with the slack left to
the deadline, the violations with their count over the periods and the longest run of consecutive ones — with none,
the test length and its statistical bound, 3 / n — the VLM progress per period in sub-blocks and in layers, the
returns, and k, ready time and busy time of the refreshes. What these say is the student's reading.

Usage (tools/pi05_replay.sh fills in the paths):
    replay_run.py --out DIR [--period-ms 180,185] [--steps 10] [--block-layers 3,2,3,2,3,2,3] [--layout contract]
                  [--refreshes 250] [--arrive N] [--blocks-per-period 1 | --plan 2,1,1,1] [--mark-steps]
                  [--co-run serial|dual|fixed|return] [--vlm-tpcs 2] [--smctrl libsmctrl.so] [--witness libsmid_witness.so]
                  [--co-run select --select-plan plan.csv]
                  [--co-run online --policy fixed|quota|layers|full --online-table table.json --first-tick-loss X
                   [--tick-loss t:X,... | --loss-sequence FILE] [--online-quotas 1,2] [--refresh-release after | every:N]
                   [--append none|R2|R3]]
                  [--expect-expert-ms lo,hi] [--interference TEXT]
                  [--lifecycle] [--versions 2] [--alternating-inputs] [--refresh-restart] [--expect-clocks CPU_KHZ,GPU_HZ,EMC_HZ]
One timed replay per --period-ms entry, in turn inside one process: 250 refreshes take about 6 minutes a budget, so
one budget a lock window (tools/run_locked.sh's watchdog is 900 s). --mark-steps is for an untimed smoke.
The defaults are the configuration the user decided on for the main experiments (2026-12-10): the contract layout,
ten Expert steps, SigLIP + 3,2,3,2,3,2,3 as the baseline split (--layers-per-block is ignored unless --block-layers
is given as well, e.g. 6,6,6,6,6,6), and the two budgets.
Run it through tools/run_locked.sh; the numbers are only comparable under locked clocks.
"""
import argparse
import copy as copy_module
import csv
import hashlib
import json
import math
import pathlib
import platform
import resource
import socket
import statistics
import sys
import time
from collections import Counter

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pi05_ref as ref  # noqa: E402
from blocks import Blocks  # noqa: E402
from blocks_run import add_split_options, compare, setup, split_of  # noqa: E402
from layout import LAYOUTS, handed_model, positions  # noqa: E402
from online_policy import APPENDABLE, PAUSES, POLICIES, Policy  # noqa: E402
from partition import SmidWitness, StreamMasks  # noqa: E402

MAIN_MARK = "period_response_wall_ms"  # release -> the host's completion notification, the user's definition
PERIOD_MARKS = ("wake_late_ms", "expert_ms", "expert_response_ms", "vlm_start_ms", "vlm_ms", "vlm_span_ms",
                "period_response_ms", MAIN_MARK)
REFRESH_MARKS = ("k", "ready_wall_ms", "ready_ms", "busy_ms")
CO_RUN = ("serial", "dual", "fixed", "return", "select", "online")
PLAN_COLUMNS = ["block", "execution", "vlm_tpcs", "expert_tpcs"]   # --co-run select's plan file
TPCS = 8  # the board's TPCs (16 SMs): the partition gives the VLM 1..7 and the Expert job the rest
# the §7.2 ready decomposition and the life cycle's counters, when --lifecycle is on (empty elsewhere)
LC_PERIOD_KEYS = ("reader_version", "build_version", "xt_ok")
LC_REFRESH_MARKS = ("t_vlm_done_ms", "t_publish_ms", "publish_obs_ms", "t_consume_ms", "gate_wait_ms")
LC_REFRESH_KEYS = ("build_version", "input", *LC_REFRESH_MARKS, "timeout", "restarted")
# --co-run online: each period's decision in the periods' CSV; the refreshes' own figures in theirs
ONLINE_PERIOD_KEYS = ("tick", "loss_ms", "snapshot_ms", "d_ms", "decision_ms", "prefix", "status", "edge", "origin",
                      "pause", "reader_refresh", "obs_age_ms", "appended", "both_done_ms", "append_host_ms", "append_gap_ms",
                      "seq_ms")
ONLINE_REFRESH_KEYS = ("status", "pauses", "at_risk", "within_plan", "loss_ms", "decision_ms_median",
                       "decision_ms_max", "t_action_ms", "tick_losses", "tick_loss_ms", "seq_loss_ms")


def tick_losses(text):
    """--tick-loss's text, t:X[,t:X ...] -> {t: X}: t the period of a refresh from 2 on (the first period's loss is
    --first-tick-loss), a period once, X a non-negative finite number of ms; "" -> {}. SystemExit on anything else."""
    if not text.strip():
        return {}
    out = {}
    for item in text.split(","):
        tick, sep, ms = item.strip().partition(":")
        value = None
        if sep and tick.strip().isdigit():
            try:
                value = float(ms)
            except ValueError:
                pass
        if value is None or int(tick) < 2 or not 0 <= value < float("inf") or int(tick) in out:
            raise SystemExit(f"--tick-loss takes t:X[,t:X ...]: a period of the refresh from 2 on, once each, and a "
                             f"non-negative number of ms — not {text!r}")
        out[int(tick)] = value
    return out


def loss_sequence(path):
    """--loss-sequence's file -> {"values": [...], "sha256": ..., "name": ...}: one non-negative finite number of ms a
    line (blank lines and #-comments ignored); line n, from 0, is the constructed time loss of period n — the n-th period
    release since the replay's start, the lead-in's periods included — the same file for every policy of a comparison
    (Step 6.5). SystemExit on a missing file, an empty one or a line that is not such a number."""
    path = pathlib.Path(path)
    try:
        raw = path.read_bytes()
    except OSError as why:
        raise SystemExit(f"--loss-sequence cannot be read: {why}")
    values = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        try:
            value = float(text)
        except ValueError:
            value = None
        if value is None or not 0 <= value < float("inf"):
            raise SystemExit(f"--loss-sequence takes one non-negative number of ms a line — {path.name} line {number} is {line!r}")
        values.append(value)
    if not values:
        raise SystemExit(f"--loss-sequence {path} has no period: one number of ms a line")
    return {"values": values, "sha256": hashlib.sha256(raw).hexdigest(), "name": path.name}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=pathlib.Path)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--openpi-src", required=True, type=pathlib.Path)
    p.add_argument("--out", required=True, type=pathlib.Path)
    p.add_argument("--num-steps", type=int, default=10)
    add_split_options(p)
    p.set_defaults(block_layers="3,2,3,2,3,2,3")  # the baseline split, the user's decision of 2026-12-10
    p.add_argument("--layout", choices=LAYOUTS, default="contract",
                   help="token layout the model computes: contract = 561 positions (the main experiments', the user's "
                        "decision of 2026-12-10); openpi = 968 positions, 561 live")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--observation", type=pathlib.Path)
    p.add_argument("--state-normalized", action="store_true")
    p.add_argument("--noise-from", type=pathlib.Path)
    p.add_argument("--steps", type=int, default=10, help="denoise steps of the Expert job, the first of the schedule")
    p.add_argument("--period-ms", default="180,185",
                   help="period P = budget D in ms, as a list; one timed replay per entry, in turn")
    p.add_argument("--refreshes", type=int, default=250, help="complete refreshes per replay")
    p.add_argument("--arrive", type=int, default=0,
                   help="periods between two refreshes' releases; 0 = as many as one refresh needs on the plan")
    p.add_argument("--blocks-per-period", type=int, default=1,
                   help="sub-blocks of the refresh in progress that a period takes, after the Expert job")
    p.add_argument("--plan", default="",
                   help="sub-blocks that the periods of one refresh take, in turn, ',-separated (e.g. 2,1,1,1): they "
                        "must add up to the split's sub-blocks, so one refresh is one plan cycle. Default: "
                        "--blocks-per-period a period")
    p.add_argument("--lead-in", type=int, default=8,
                   help="periods the clock runs before the first counted one, on a scratch refresh: the cold start, "
                        "listed apart (leadin_P*.csv)")
    p.add_argument("--warmup", type=int, default=2, help="untimed refreshes before each timed replay")
    p.add_argument("--mark-steps", action="store_true",
                   help="record an event after every Expert step (expert_step_end_ms): for a smoke run's check that "
                        "each period runs the job's steps; ten events more a period, so off in the timed replays. "
                        "The serial mode only: a co-run replays the Expert job as one graph")
    p.add_argument("--co-run", default="serial", choices=CO_RUN,
                   help="how the Expert job and the period's sub-blocks are placed (the module's text): serial, the "
                        "baseline; dual, two streams without a partition; fixed, under a fixed TPC partition; return, "
                        "a sub-block launched after the Expert completed runs on all TPCs; select, each sub-block as "
                        "a plan file says (the module's text)")
    p.add_argument("--select-plan", type=pathlib.Path,
                   help="--co-run select: the plan file (pi05/plan_selector.py writes it) — block, execution "
                        "(serial | co-run), vlm_tpcs, expert_tpcs, one row per sub-block of the split in chain order")
    p.add_argument("--policy", choices=POLICIES, default="fixed",
                   help="--co-run online: which policy decides each period's work between the periods — fixed, the "
                        "original plan whatever was lost; quota, another quota of its layer boundaries; layers, fewer "
                        "layers and another quota; full, also a pause (pi05/online_policy.py's text); fixedq and dynq, "
                        "Step 6.4's: the original edge while admitted, else fewer layers, a serial period or a pause at "
                        "the plan's co-run quota (fixedq), the quota-1 edges added (dynq)")
    p.add_argument("--online-table", type=pathlib.Path,
                   help="--co-run online: the frozen tables the policy reads between two periods, written on the Mac "
                        "by the batch's on_tables.py from Codex's scheduler; the run stops unless its budget is P")
    p.add_argument("--first-tick-loss", type=float, default=0.0,
                   help="--co-run online: the constructed time loss X in ms — the first period of every refresh "
                        "waits X ms after its input snapshot is ready, once per refresh whatever the policy then "
                        "decides; the clock and the deadline stay where they are, so the loss is the period's")
    p.add_argument("--tick-loss", default="",
                   help="--co-run online: constructed time losses in the LATER periods of every refresh, t:X[,t:X ...] "
                        "with t the period of the refresh (2 or later; the first period's is --first-tick-loss) and X "
                        "in ms — the period waits X ms after its release, before the policy is asked, once per refresh "
                        "in each of those periods whatever came before (a pause brings no second one); the clock and "
                        "the deadline unchanged, the policy told nothing of the periods to come (Step 6.4)")
    p.add_argument("--loss-sequence", type=pathlib.Path,
                   help="--co-run online: constructed time losses for EVERY period from one file (Step 6.5) — one "
                        "non-negative number of ms a line, line n (from 0) the loss of period n, the n-th period release "
                        "since the replay's start, the lead-in's periods included; the period waits that long after its "
                        "release (a refresh's first period: after its input snapshot is ready), before the policy is "
                        "asked; the clock and the deadline unchanged; the same file gives every policy the same load")
    p.add_argument("--online-quotas", default="1,2",
                   help="--co-run online: the VLM's TPC quotas whose graphs are captured for every sub-block of the "
                        "single-layer split, besides the unmasked ones of the serial side (the split must be single "
                        "layers: any count of layers from any prefix then has a graph under each of these quotas")
    p.add_argument("--refresh-release", default="after",
                   help="--co-run online: 'after', the next refresh starts in the period after the one before it "
                        "ended, whatever that took (Step 6.2's main experiment; the default; or 'every:N', a refresh "
                        "released every N periods whatever is in progress — an unfinished one is superseded, its "
                        "build discarded unpublished (a separate experiment")
    p.add_argument("--append", choices=("none", "R2", "R3"), default="none",
                   help="--co-run online: full-GPU layers appended once both sides of a period are done, inside the "
                        "period's marks (Step 6.3; the user's mechanisms of 2026-12-16; R2, as many as the period's "
                        "time allows; R3, only when they make the rest of the refresh one period shorter")
    p.add_argument("--append-overhead", type=float, default=1.0,
                   help="--co-run online with --append: h in ms, what the decision, the launch and the notification "
                        "still take after both sides are done — measured on the board before a batch uses it")
    p.add_argument("--vlm-tpcs", type=int, default=2,
                   help="TPCs of the VLM side in fixed and return (the lowest ones); the Expert job gets the others. "
                        "180 ms: the Expert job needs six (175.2 ms beside a busy VLM in the pairing batch)")
    p.add_argument("--smctrl", type=pathlib.Path, default=HERE.parent / "third_party" / "libsmctrl" / "libsmctrl.so",
                   help="libsmctrl.so with this board's stream-mask offset (fixed and return)")
    p.add_argument("--witness", type=pathlib.Path, default=HERE.parent / "build" / "libsmid_witness.so",
                   help="libsmid_witness.so (tools/build.sh): the smid witness of every graph in a co-run")
    p.add_argument("--expect-expert-ms", default="",
                   help="low,high: the Expert job's time (median of the last warm-up periods) must lie in it, or the "
                        "replay stops before the clock starts: the board is not in the state the batch measures — "
                        "another job on it, or the clocks not locked — and nothing is timed")
    p.add_argument("--interference", default="",
                   help="what runs beside the replay, in a process of its own (pi05/interf_load.py), set by the batch's "
                        "driver; the text is written to the summary's environment. The replay tool neither makes nor "
                        "checks the load")
    p.add_argument("--lifecycle", action="store_true",
                   help="the KV's life cycle of §5.1 (the module's text): the two Blocks objects become two versions "
                        "that publish and swap — the reader binds at its launch, the built version is published when "
                        "its last sub-block has been seen done on the GPU, and a version is reused only after every "
                        "reader that bound to it has a fired GPU event. Off (the default): the reader side's cache is "
                        "built once and never changes, exactly as the batches before 2026-12-12 ran")
    p.add_argument("--versions", type=int, default=2, choices=(2, 3),
                   help="versions in the pool (--lifecycle). 2: the ping-pong — the freshly published version replaces "
                        "the one the readers leave. 3: one more, so a build rarely has to wait for a reader")
    p.add_argument("--alternating-inputs", action="store_true",
                   help="--lifecycle only: the refreshes alternate input A (the run's observation) and B (the same "
                        "observation with its images negated, so masks and lengths stay A's), each against its own "
                        "bitwise reference — a stale version or a missed publish cannot hide behind one input")
    p.add_argument("--refresh-restart", action="store_true",
                   help="--lifecycle only: a refresh still unfinished at its deadline (release + k*P) is discarded once "
                        "and rebuilt from its first sub-block, the readers keeping the published version throughout. "
                        "The default (§7.2) keeps building and publishes late; either way the lateness is counted")
    p.add_argument("--expect-clocks", default="",
                   help="CPU_KHZ,GPU_HZ,EMC_HZ: at the start every CPU cluster, the GPU and the memory controller must "
                        "read exactly these frequencies (sysfs), or the replay stops before the clock starts — nothing "
                        "is timed on a board not at the frequencies the batch fixes. The frequencies read are written "
                        "to the summary's environment at the start and at the end either way")
    args = p.parse_args()
    args.period_ms = [float(x) for x in args.period_ms.split(",")]
    args.plan = [int(x) for x in args.plan.split(",") if x]
    args.expect_expert_ms = [float(x) for x in args.expect_expert_ms.split(",")] if args.expect_expert_ms else None
    args.expect_clocks = [int(x) for x in args.expect_clocks.split(",")] if args.expect_clocks else None
    args.tick_losses = tick_losses(args.tick_loss)
    args.loss_sequence = loss_sequence(args.loss_sequence) if args.loss_sequence is not None else None
    if args.expect_clocks is not None and len(args.expect_clocks) != 3:
        raise SystemExit("--expect-clocks takes three frequencies: CPU_KHZ,GPU_HZ,EMC_HZ")
    if not args.lifecycle and (args.versions != 2 or args.alternating_inputs or args.refresh_restart):
        raise SystemExit("--versions, --alternating-inputs and --refresh-restart need --lifecycle")
    if (args.co_run == "select") != (args.select_plan is not None):
        raise SystemExit("--co-run select needs --select-plan, and no other mode takes it")
    if args.co_run == "select" and args.mark_steps:
        raise SystemExit("--mark-steps is for the serial mode: a select period replays the Expert job as one graph")
    if (args.co_run == "online") != (args.online_table is not None):
        raise SystemExit("--co-run online needs --online-table, and no other mode takes it")
    if args.co_run != "online" and (args.first_tick_loss or args.tick_losses or args.loss_sequence or args.append != "none"):
        raise SystemExit("--first-tick-loss, --tick-loss, --loss-sequence and --append are for --co-run online")
    if args.loss_sequence is not None and (args.first_tick_loss or args.tick_losses):
        raise SystemExit("--loss-sequence gives every period its loss: not together with --first-tick-loss or --tick-loss")
    args.release_every = None
    if args.co_run == "online":
        if not args.lifecycle:
            raise SystemExit("--co-run online needs --lifecycle: the policy's refreshes publish, pause and are abandoned "
                             "through the versions")
        if args.select_plan is not None or args.plan or args.mark_steps:
            raise SystemExit("--co-run online takes no --select-plan, no --plan (the policy decides) and no --mark-steps")
        if not (args.first_tick_loss >= 0 and args.first_tick_loss < float("inf")):  # also refuses NaN
            raise SystemExit(f"--first-tick-loss takes a non-negative number of ms, not {args.first_tick_loss}")
        if not (args.append_overhead >= 0 and args.append_overhead < float("inf")):
            raise SystemExit(f"--append-overhead takes a non-negative number of ms, not {args.append_overhead}")
        if args.append != "none" and args.policy not in APPENDABLE:
            # an appended layer moves the refresh past the original plan's boundary: the next period's work is the
            # table's from the prefix reached, which the fixed and quota policies do not have
            raise SystemExit("--append R2|R3 takes --policy layers, full, fixedq or dynq: an appended layer leaves the "
                             "original plan's prefixes")
        quotas = [int(x) for x in args.online_quotas.split(",") if x]
        if not quotas or any(not 1 <= q < 8 for q in quotas):  # 8 = the board's TPCs (TPCS in the module; the tests' parse_args has no constants but CO_RUN)
            raise SystemExit(f"--online-quotas takes VLM TPC quotas 1..7, not {args.online_quotas}")
        args.online_quotas = sorted(set(quotas))
        if args.refresh_release != "after":
            if not args.refresh_release.startswith("every:") or not args.refresh_release[6:].isdigit() \
                    or int(args.refresh_release[6:]) < 1:
                raise SystemExit(f"--refresh-release is 'after' or 'every:N' with N ≥ 1, not {args.refresh_release}")
            args.release_every = int(args.refresh_release[6:])
    return args


def read_plan(path):
    """--co-run select's plan file: comment lines (#), then the columns block, execution, vlm_tpcs, expert_tpcs —
    one row per sub-block of the split, in chain order (pi05/plan_selector.py writes it). -> [(block, execution,
    vlm_tpcs, expert_tpcs)], the rows checked against each other: serial is all TPCs for both sides, a co-run gives
    the VLM 1..7 TPCs and the Expert job the rest."""
    lines = [line for line in pathlib.Path(path).read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    if reader.fieldnames != PLAN_COLUMNS:
        raise SystemExit(f"{path}: the plan's columns are {reader.fieldnames}, not {PLAN_COLUMNS}")
    plan = []
    for row in reader:
        try:
            vlm, expert = int(row["vlm_tpcs"]), int(row["expert_tpcs"])
        except (TypeError, ValueError):
            vlm = expert = 0
        whole = row["execution"] == "serial" and vlm == expert == TPCS
        split = row["execution"] == "co-run" and 1 <= vlm < TPCS and expert == TPCS - vlm
        if not (whole or split):
            raise SystemExit(f"{path}: {dict(row)}: serial is vlm_tpcs {TPCS}, expert_tpcs {TPCS}; a co-run gives the "
                             f"VLM 1..{TPCS - 1} TPCs and the Expert job the rest")
        plan.append((row["block"], row["execution"], vlm, expert))
    if not plan:
        raise SystemExit(f"{path}: no plan rows")
    if len({entry[0] for entry in plan}) != len(plan):
        raise SystemExit(f"{path}: a sub-block is named twice: {[e[0] for e in plan]}")
    return plan


def timed():
    return torch.cuda.Event(enable_timing=True)


def distribution(values):
    """n, min, median, p99, p99.9 and max of a list of ms; the quantiles by linear interpolation (numpy's default)."""
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    data = torch.tensor(values, dtype=torch.float64)
    return {"n": len(values), "min": min(values), **{name: float(torch.quantile(data, q)) for name, q in
                                                     (("median", 0.5), ("p99", 0.99), ("p999", 0.999))},
            "max": max(values)}


def clock_state():
    """The frequencies the board runs at right now, read from sysfs: each CPU cluster's current frequency in kHz,
    the GPU's and the memory controller's in Hz. None where there is no such node (not a Jetson)."""
    def read(path):
        try:
            return int(pathlib.Path(path).read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None
    clusters = sorted(pathlib.Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq"))
    return {"cpu_khz": [read(p) for p in clusters], "gpu_hz": read("/sys/class/devfreq/17000000.gpu/cur_freq"),
            "emc_hz": read("/sys/class/devfreq/bwmgr/cur_freq")}


def check_clocks(state, expected):
    """-> whether every CPU cluster, the GPU and the memory controller are at the expected frequencies
    (`expected`: CPU kHz, GPU Hz, EMC Hz); None when nothing is expected or a node is not there to read."""
    if not expected:
        return None
    if not state["cpu_khz"] or any(v is None for v in (*state["cpu_khz"], state["gpu_hz"], state["emc_hz"])):
        return False
    return (all(v == expected[0] for v in state["cpu_khz"]) and state["gpu_hz"] == expected[1]
            and state["emc_hz"] == expected[2])


def model_dtypes(model):
    """The model's parameters and, apart from them, its buffers, by dtype — how many tensors and elements of each;
    for the parameters, whether those of a dtype are all norms and, when they are not, four of their names (a
    norm by its name in either case: Gemma's `layernorm`, SigLIP's `LayerNorm`). The precision a window ran with, as
    the accepted configuration has it (openpi's to_bfloat16_for_selected_params: every parameter rounded to bf16,
    the norms kept in float32: results/env/pi05-stack.txt)."""
    census = {"parameters": {}, "buffers": {}}
    for kind, named in (("parameters", model.named_parameters), ("buffers", model.named_buffers)):
        for name, tensor in named():
            entry = census[kind].setdefault(str(tensor.dtype).replace("torch.", ""),
                                            {"tensors": 0, "numel": 0, "all_named_norm": True, "not_norm": []})
            entry["tensors"] += 1
            entry["numel"] += tensor.numel()
            if kind != "parameters" or "norm" in name.lower():
                continue
            entry["all_named_norm"] = False
            if len(entry["not_norm"]) < 4:
                entry["not_norm"].append(".".join(name.split(".")[-2:]))
    return census


class Replay:
    """An Expert job and the sub-blocks of the refreshes on the same model and the same input, as k8_serial.Serial:
    the Expert side's prefix has run once and its Expert graph reads that key/value cache; the VLM side is a second
    Blocks object, so neither side overwrites what the other reads — which is what lets the two run on two streams.
    In fixed and return the VLM's graphs of the quota are the ones captured on a stream of --vlm-tpcs TPCs and the
    Expert's on a stream of the others: a graph captured under a mask stays masked whichever stream replays it.
    With --lifecycle the two objects are two of --versions interchangeable versions (self.versions, both prefix-run
    once, both with their own quota graphs and their own job graph in self.jobs): which of them a reader binds and
    which one a refresh builds is the state in self.lifecycle, moved by acquire_build_version/publish/discard_build.
    Without it everything below is exactly what it was: reader = self.expert (never rebuilt), builder = self.vlm."""

    def __init__(self, ctx, args, masks=None, witness=None):
        def make():
            return Blocks(ctx["model"], ctx["cfg"], ctx["observation"], args.num_steps, args.layers_per_block,
                          split_of(args))

        self.mode, self.witness = args.co_run, witness
        if args.mark_steps and self.mode != "serial":
            raise SystemExit("--mark-steps is for the serial mode: a co-run replays the Expert job as one graph")
        self.lifecycle = None
        self.versions, self.jobs = None, None
        self.job = None
        if args.lifecycle:
            self.versions = [make() for _ in range(args.versions)]
            self.expert, self.vlm = self.versions[0], self.versions[1]
            for version in self.versions:
                version.capture(witness=witness)
                version.replay_plan([(name, None) for name in version.prefix], ctx["noise"])
            # the published state the clock starts from is set by replay_budget's warm-up refresh; here every
            # version holds a complete key/value cache from its own prefix pass, so any of them can serve a reader
            self.lifecycle = {"published": 0, "building": None, "free": list(range(1, args.versions)),
                              "reader_done": {}, "version_input": {0: "A"}, "inputs": args.alternating_inputs,
                              "references": {}, "observations": {}, "init_proof": {}}
        else:
            self.expert, self.vlm = make(), make()
            self.expert.capture(witness=witness)
            self.vlm.capture(witness=witness)
            self.expert.replay_plan([(name, None) for name in self.expert.prefix], ctx["noise"])
            self.vlm.replay_plan([(name, None) for name in self.vlm.prefix], ctx["noise"])
        self.blocks, self.noise, self.steps = list(self.vlm.prefix), ctx["noise"], args.steps
        self.mark_steps = args.mark_steps
        self.layers = {name: 0 if name == "siglip" else self.vlm.layer_blocks[int(name[2:])][1]
                       - self.vlm.layer_blocks[int(name[2:])][0] for name in self.blocks}
        # what the graphs froze: the summary names the positions computed, and the two must agree (2026-12-10: a
        # shared setup() change made blocks compute 968 positions under a "contract: 561" log line)
        self.prefix_positions = {"expert": int(self.expert.reference_prefix.shape[1]),
                                 "vlm": int(self.vlm.reference_prefix.shape[1])}
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.quota = self.expert_key = None
        self.vlm_sms, self.expert_sms = [], []
        if self.mode == "serial":
            # the Expert job as one graph in the serial mode too (an M3 fixed condition, 2026-12-13: every scheme
            # the same graph optimization). --mark-steps, for untimed smokes, still launches the step graphs
            if self.lifecycle is not None:
                self.jobs = [self._capture_job(torch.cuda.Stream(), witness, version) for version in self.versions]
                self.job = self.jobs[0]
            else:
                self.job = self._capture_job(torch.cuda.Stream(), witness)
            return
        self.expert_stream, self.vlm_stream, self.join_stream = (torch.cuda.Stream() for _ in range(3))
        for stream in (self.expert_stream, self.vlm_stream, self.join_stream):
            stream.wait_stream(torch.cuda.current_stream())
        if self.mode == "dual":
            if self.lifecycle is not None:
                self.jobs = [self._capture_job(torch.cuda.Stream(), witness, version) for version in self.versions]
                self.job = self.jobs[0]
            else:
                self.job = self._capture_job(torch.cuda.Stream(), witness)
            return
        self.quota = args.vlm_tpcs
        vlm_tpcs, expert_tpcs = masks.lowest(self.quota), masks.others(masks.lowest(self.quota))
        vlm_capture, expert_capture = masks.masked_stream(vlm_tpcs), masks.masked_stream(expert_tpcs)
        if self.lifecycle is not None:
            for version in self.versions:
                for name in self.blocks:
                    version.capture_block(name, (name, self.quota), vlm_capture, witness=witness)
                version.capture_block("expert", ("expert", self.quota), expert_capture, witness=witness)
            self.jobs = [self._capture_job(expert_capture, witness, version) for version in self.versions]
            self.job = self.jobs[0]
        else:
            for name in self.blocks:
                self.vlm.capture_block(name, (name, self.quota), vlm_capture, witness=witness)
            self.expert.capture_block("expert", ("expert", self.quota), expert_capture, witness=witness)
            self.job = self._capture_job(expert_capture, witness)  # on the Expert's masked stream
        masks.clear(vlm_capture)
        self.expert_key = ("expert", self.quota)
        self.vlm_sms = sorted(2 * tpc + i for tpc in vlm_tpcs for i in (0, 1))  # TPC i is the SM pair {2i, 2i + 1}
        self.expert_sms = sorted(2 * tpc + i for tpc in expert_tpcs for i in (0, 1))
        masks.clear(expert_capture)

    # ---- the life cycle of the key/value cache (§5.1) ------------------------------------------------------

    def set_version_input(self, version, observation, name):
        """The input snapshot a version's next build computes (its pinned graph inputs are written between
        launches): input `name`'s preprocessed images and language tokens into version `version`'s buffers."""
        block = self.versions[version]
        images, _, lang_tokens, _, _ = block.model._preprocess_observation(observation, train=False)  # noqa: SLF001
        with torch.no_grad():
            for dst, src in zip(block.images, images):
                dst.copy_(src)
            block.lang_tokens.copy_(lang_tokens)
        self.lifecycle["version_input"][version] = name

    def acquire_build_version(self):
        """Which version the next refresh builds into: a free one whose readers have all finished on the GPU —
        §5.1's old buffer is reused only after its readers' GPU events. Waits (host) when none is ready; the wait
        is the gate, returned in ms, and lands inside the refresh's release -> publish span (§7.2). The published
        version itself is never handed out, whatever the pool's bookkeeping says."""
        lc = self.lifecycle
        began = time.perf_counter_ns()
        while True:
            for version in lc["free"]:
                if version == lc["published"]:
                    continue
                event = lc["reader_done"].get(version)
                if event is None or event.query():
                    lc["free"].remove(version)
                    lc["building"] = version
                    return version, (time.perf_counter_ns() - began) / 1e6
            time.sleep(0.0002)

    def publish(self, version):
        """The built version becomes the one new readers bind to (the caller has its last sub-block's GPU event
        behind it — §5.1's publish only what is fully ready); the version it replaces goes to the free list, its
        readers' events deciding when a later build may take it."""
        lc = self.lifecycle
        previous = lc["published"]
        lc["published"] = version
        lc["building"] = None
        lc["free"].append(previous)

    def discard_build(self):
        """A refresh that is dropped (the lead-in's scratch one) or aborted never publishes: its version goes back
        to the free list with whatever partial state it holds — the next build rewrites it from its first
        sub-block, and what the readers bound to stays untouched."""
        lc = self.lifecycle
        if lc["building"] is not None:
            lc["free"].append(lc["building"])
            lc["building"] = None

    def _capture_job(self, stream, witness, version_blocks=None):
        """The Expert job as one graph: the step graph's body once per step, each after its time of the schedule, the
        smid witness first when there is one — captured on `stream`, so under its mask. `version_blocks`: a life
        cycle version's own job graph (its buffers differ from the default side's)."""
        expert = self.expert if version_blocks is None else version_blocks
        seen = None if witness is None else witness.buffer()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            if witness is not None:
                witness.record(seen)
            for k in range(self.steps):
                expert.timestep.copy_(expert.times[k])
                expert.expert()
        return {"graph": graph, "seen": seen}

    def job_check(self):
        """The job graph beside the step graphs, once each from the same noise -> whether the job left the same x_t.
        With the life cycle, every version's job graph against its own step graphs."""
        pairs = ([(self.versions[v], self.jobs[v], self.expert_key) for v in range(len(self.versions))]
                 if self.lifecycle is not None else [(self.expert, self.job, self.expert_key)])
        equal = True
        with torch.no_grad():
            for expert, job, key in pairs:
                expert.x_t.copy_(self.noise)
                for k in range(self.steps):
                    expert.timestep.copy_(expert.times[k])
                    expert.replay_block("expert", key)
                steps = expert.x_t.clone()
                expert.x_t.copy_(self.noise)
                job["graph"].replay()
                torch.cuda.synchronize()
                equal = equal and bool(torch.equal(expert.x_t, steps))
        return equal

    def frozen_input(self):
        """What the graphs froze, read from the objects and not from the command line (the 2026-12-10 lesson: a
        log line said 561 while the blocks computed 968): per Blocks object — each life cycle version, or the two
        sides of a run without the life cycle — the positions its prefix computes, the length of the key/value
        cache its Expert attends to (every layer's, as one list), the width of the mask the Expert attends
        through, and the batch size."""
        sides = self.versions if self.versions is not None else [self.expert, self.vlm]
        rows = []
        for index, version in enumerate(sides):
            lengths = sorted({int(t.shape[-2]) for t in version.cache.key} | {int(t.shape[-2]) for t in version.cache.value})
            rows.append({"object": index, "prefix_positions": int(version.reference_prefix.shape[1]),
                         "kv_lengths": lengths, "expert_mask_width": int(version.step_mask.shape[-1]),
                         "expert_mask_query": int(version.step_mask.shape[-2]) if version.step_mask.dim() == 4 else None,
                         "batch_size": int(version.reference_prefix.shape[0])})
        return rows

    def check_frozen(self, computed):
        """Every object computes exactly `computed` positions, every layer's key/value cache is that long, and the
        batch is one — or nothing is timed. (The mask's width is recorded beside them, for the batch's own check
        to read: the tool does not assert its shape.)"""
        bad = [row for row in self.frozen_input()
               if row["prefix_positions"] != computed or row["kv_lengths"] != [computed] or row["batch_size"] != 1]
        if bad:
            raise SystemExit(f"the graphs froze other inputs than the summary would name ({computed} positions, a "
                             f"batch of one): {bad} — not running under a layout the blocks do not compute")

    def period(self, names, force_fixed=False):
        """One period's work — the Expert job and the sub-blocks `names` — launched and waited for. -> the host's
        time at the launch and after the wait (ns), the events, the sub-blocks' marks, and — with --mark-steps — an
        event behind each Expert step. force_fixed (the witness period): every graph under the partition.
        With the life cycle the job is the published version's (bound at this launch, fixed for its steps) and the
        sub-blocks are the building version's; out carries reader_version, build_version, publish_ns (the host's
        observation of the last sub-block's event, stamped before the join so the publish is not held back by the
        Expert job) and xt_ok (the reader's x_t bitwise against its version's input's reference)."""
        lc = self.lifecycle
        reader_version = lc["published"] if lc is not None else None
        reader = self.versions[reader_version] if lc is not None else self.expert
        builder = (self.versions[lc["building"]] if lc is not None and lc["building"] is not None else self.vlm)
        start, expert_done, end = timed(), timed(), timed()
        step_ends = [timed() for _ in range(self.steps)] if self.mark_steps else []
        marks = [(name, timed(), timed()) for name in names]
        out = {"start": start, "expert_done": expert_done, "end": end, "marks": marks, "step_ends": step_ends,
               "vlm_done": None, "returns": 0, "restricted": "",
               "layers": sum(self.layers[name] for name in names),
               "reader_version": reader_version, "build_version": lc["building"] if lc is not None else None,
               "publish_ns": None, "xt_ok": None, "job_graph": not step_ends}
        launch = time.perf_counter_ns()
        with torch.no_grad():
            if self.mode == "serial":
                with torch.cuda.stream(self.stream):
                    start.record(self.stream)
                    reader.x_t.copy_(self.noise)  # a job denoises from the noise
                    if step_ends:  # --mark-steps only: a step graph a step, an event behind each
                        for k in range(self.steps):
                            reader.timestep.copy_(reader.times[k])
                            reader.replay_block("expert")
                            step_ends[k].record(self.stream)
                    else:
                        job = self.jobs[reader_version] if lc is not None else self.job
                        job["graph"].replay()  # the job of --steps steps, one launch, as in every co-run
                    expert_done.record(self.stream)
                    for name, began, done in marks:
                        began.record(self.stream)
                        builder.replay_block(name)
                        done.record(self.stream)
                    end.record(self.stream)
                if lc is not None and marks:
                    marks[-1][2].synchronize()
                    out["publish_ns"] = time.perf_counter_ns()
                self.stream.synchronize()
            else:
                self._co_run(reader, builder, marks, out, force_fixed)
        if lc is not None and reader_version is not None:
            reference = lc["references"][lc["version_input"][reader_version]]
            out["xt_ok"] = bool(torch.equal(reader.x_t, reference))
        out["launch"], out["done"] = launch, time.perf_counter_ns()
        return out

    def _co_run(self, reader, builder, marks, out, force_fixed):
        """The Expert job on one stream and the sub-blocks on another; the join stream takes the period's end event
        behind both, and only it is waited for. With the life cycle, the job is the published version's job graph
        and the sub-blocks are the building version's; before the join the host observes the last sub-block's event
        and stamps publish_ns."""
        e, v, join = self.expert_stream, self.vlm_stream, self.join_stream
        lc = self.lifecycle
        job = self.jobs[out["reader_version"]] if lc is not None else self.job
        start, expert_done, end = out["start"], out["expert_done"], out["end"]
        limited = self.mode in ("fixed", "return")  # the graphs under the partition
        with torch.cuda.stream(e):
            start.record(e)
            reader.x_t.copy_(self.noise)
            job["graph"].replay()  # the job of --steps steps, one launch
            expert_done.record(e)
        vlm_done = timed()
        with torch.cuda.stream(v):
            for i, (name, began, done) in enumerate(marks):
                if self.mode == "return" and i and not force_fixed:
                    marks[i - 1][2].synchronize()  # the boundary: the GPU has finished the sub-block before
                # fixed: limited to the end; return: limited unless the Expert's completion was seen on the GPU.
                # A CPU thread's return is not that completion; the event's query is. The witness period
                # (force_fixed) replays the graphs of the partition whatever the Expert has done by then:
                # it is those graphs' witnesses that corun_proof reads.
                limit = limited and (force_fixed or self.mode == "fixed" or not expert_done.query())
                began.record(v)
                builder.replay_block(name, (name, self.quota) if limit else None)
                done.record(v)
                out["restricted"] += "1" if limit else "0"
                out["returns"] += self.mode == "return" and not force_fixed and not limit
            vlm_done.record(v)
        if lc is not None and marks:
            marks[-1][2].synchronize()
            out["publish_ns"] = time.perf_counter_ns()
        join.wait_stream(e)
        join.wait_stream(v)
        end.record(join)
        join.synchronize()
        out["vlm_done"] = vlm_done


class SelectReplay(Replay):
    """A plan's replay (--co-run select --select-plan). What a period is, is its sub-blocks' entry in the plan file:
    serial — the Expert job on all TPCs, then the sub-blocks on all TPCs — or a co-run under a partition of q TPCs
    for the VLM and the rest for the Expert job: the serial mode's period and the fixed mode's at that quota. Every
    graph is captured once. The base class builds the run as the serial mode (the unmasked graphs and the job graphs
    of all TPCs, which the serial periods use); this adds, per distinct quota of the plan, the sub-blocks of that
    quota on the VLM's lowest TPCs and a job graph per version on the others. A period puts its entry in place of the
    run's — mode, quota, job graphs, SMs — and runs Replay.period: the code the serial and the fixed windows run,
    nothing written a second time. self.of: {sub-block: (execution, vlm_tpcs, expert_tpcs)}; self.sides: what a
    period runs as, per label ("serial", or the quota as text); self.side_of: {sub-block: label}; self.partition:
    {quota: the sub-blocks of that quota and the SMs of its two sides}."""

    def __init__(self, ctx, args, masks, witness):
        mode, args.co_run = args.co_run, "serial"  # the base class builds the serial mode's run
        super().__init__(ctx, args, masks, witness)
        args.co_run, self.mode = mode, "select"
        self.masks = masks
        plan = read_plan(args.select_plan)
        if [entry[0] for entry in plan] != self.blocks:
            raise SystemExit(f"the plan {args.select_plan} names {[e[0] for e in plan]}, the split's sub-blocks are "
                             f"{self.blocks}: one row per sub-block, in chain order")
        self.of = {block: (execution, vlm, expert) for block, execution, vlm, expert in plan}
        self.side_of = {name: "serial" for name, entry in self.of.items() if entry[0] == "serial"}
        self.partition = {}
        self.sides = {"serial": ("serial", None, None, self.job, self.jobs, [], [])}
        self.as_run = ("select", None, None, self.job, self.jobs, [], [])
        self.expert_stream, self.vlm_stream, self.join_stream = (torch.cuda.Stream() for _ in range(3))
        for stream in (self.expert_stream, self.vlm_stream, self.join_stream):
            stream.wait_stream(torch.cuda.current_stream())
        builders = self.versions if self.lifecycle is not None else [self.vlm]
        for quota in sorted({entry[1] for entry in self.of.values() if entry[0] == "co-run"}):
            vlm_tpcs, expert_tpcs = masks.lowest(quota), masks.others(masks.lowest(quota))
            vlm_capture, expert_capture = masks.masked_stream(vlm_tpcs), masks.masked_stream(expert_tpcs)
            names = [name for name, entry in self.of.items() if entry[:2] == ("co-run", quota)]
            for version in builders:
                for name in names:
                    version.capture_block(name, (name, quota), vlm_capture, witness=witness)
                version.capture_block("expert", ("expert", quota), expert_capture, witness=witness)  # the job check's steps
            jobs = [self._capture_job(expert_capture, witness, version) for version in builders]
            masks.clear(vlm_capture)
            vlm_sms = sorted(2 * tpc + i for tpc in vlm_tpcs for i in (0, 1))  # TPC i is the SM pair {2i, 2i + 1}
            expert_sms = sorted(2 * tpc + i for tpc in expert_tpcs for i in (0, 1))
            masks.clear(expert_capture)
            self.partition[quota] = {"names": names, "vlm_sms": vlm_sms, "expert_sms": expert_sms}
            self.sides[str(quota)] = ("fixed", quota, ("expert", quota), jobs[0],
                                      jobs if self.lifecycle is not None else None, vlm_sms, expert_sms)
            self.side_of.update({name: str(quota) for name in names})

    def _under(self, label):
        """A side's mode, quota, job graphs and SMs in place of the run's -> what _restore takes back."""
        saved = (self.mode, self.quota, self.expert_key, self.job, self.jobs, self.vlm_sms, self.expert_sms)
        self.mode, self.quota, self.expert_key, self.job, self.jobs, self.vlm_sms, self.expert_sms = self.sides[label]
        return saved

    def _restore(self, saved):
        self.mode, self.quota, self.expert_key, self.job, self.jobs, self.vlm_sms, self.expert_sms = saved

    def period(self, names, force_fixed=False):
        """One period on its sub-blocks' plan entry — they must share one, and a period without sub-blocks (none of
        a refresh in progress) is the Expert job alone on all TPCs — through Replay.period under that side. Beside
        its record, plan_entry: the (execution, vlm_tpcs, expert_tpcs) the period ran; a serial period's sub-blocks
        count as restricted 0, on all TPCs, as a return's do."""
        entry = self.of[names[0]] if names else ("serial", TPCS, TPCS)
        if any(self.of[name] != entry for name in names):
            raise SystemExit(f"a period takes sub-blocks of different plan entries: {[(n, self.of[n]) for n in names]}")
        saved = self._under(self.side_of[names[0]] if names else "serial")
        try:
            out = Replay.period(self, names, force_fixed)
        finally:
            self._restore(saved)
        out["plan_entry"] = entry
        if entry[0] == "serial":
            out["restricted"] = "0" * len(names)
        return out

    def job_check(self):
        """The base's check under every side the plan uses: the job graphs of all TPCs against the unmasked step
        graphs, and each quota's job graphs against that quota's step graphs — every version."""
        equal = True
        for label in self.sides:
            saved = self._under(label)
            try:
                equal = Replay.job_check(self) and equal
            finally:
                self._restore(saved)
        return equal

    def proof(self):
        """The witness of a plan — task book §2.1's "the mask takes effect" under every partition it uses. Per
        quota one period with the Expert job beside that quota's sub-blocks, every graph under the partition, each
        witness read after the whole period (force_fixed); with the life cycle once per version as the builder, the
        other one the reader, so both versions' job graphs and quota graphs are witnessed. The serial sub-blocks run
        in one serial period the same way: nothing masked to find there, their SMs are listed. -> {"sides": {label:
        the sub-blocks, the SMs each graph ran on, the side's SMs, the wrong graphs, the period's marks}, "wrong":
        every masked graph outside its side's SMs}."""
        lc = self.lifecycle
        builders = list(self.versions) if lc is not None else [self.vlm]
        sides = {}
        for label in ["serial"] + [str(q) for q in self.partition]:
            quota = None if label == "serial" else int(label)
            names = [name for name in self.blocks if self.side_of[name] == label]
            if not names:
                continue
            extras = {}
            for index, builder in enumerate(builders):
                saved_state = (lc["published"], lc["building"]) if lc is not None else None
                if lc is not None:
                    lc["published"] = 1 - index % 2 if len(builders) == 2 else (index + 1) % len(builders)
                    lc["building"] = index
                job = self.sides[label][4][lc["published"]] if lc is not None else self.sides[label][3]
                key = (lambda name: None) if quota is None else (
                    lambda name: ("expert", quota) if name == "expert" else (name, quota))
                graphs = {"expert": job, **{name: builder.sets[key(name)][name] for name in names}}
                for graph in graphs.values():
                    graph["seen"].zero_()
                torch.cuda.synchronize()
                period = self.period(names, force_fixed=True)
                sms = {name: self.witness.seen_sms(graph["seen"]) for name, graph in graphs.items()}
                vlm_sms, expert_sms = self.sides[label][5], self.sides[label][6]
                one = {"names": names, "sms": sms, "vlm_sms": vlm_sms, "expert_sms": expert_sms,
                       # masked graphs must have run on exactly their side's SMs; the unmasked ones are only listed
                       "wrong": {} if quota is None else {name: seen for name, seen in sms.items()
                                                          if seen != (expert_sms if name == "expert" else vlm_sms)},
                       "expert_done_ms": period["start"].elapsed_time(period["expert_done"]),
                       "vlm_block_end_ms": [period["start"].elapsed_time(done) for _, began, done in period["marks"]]}
                if lc is not None:
                    lc["published"], lc["building"] = saved_state
                if index == 0:
                    sides[label] = one
                else:
                    extras[index] = one
            if extras:
                sides[label]["versions"] = extras
                sides[label]["wrong"] = {**sides[label]["wrong"],
                                         **{f"v{k}:{n}": s for k, one in extras.items() for n, s in one["wrong"].items()}}
        return {"sides": sides, "wrong": {f"{label}:{name}": seen for label, one in sides.items()
                                          for name, seen in one["wrong"].items()}}


class OnlineReplay(SelectReplay):
    """The online replay's run (--co-run online; the module's text). A select run without a plan file: the base class
    builds the serial mode's run — the unmasked graph of every sub-block and the job graphs of all TPCs, which are
    the serial side's (the Expert job alone; the appended layers) — and this adds, per quota of --online-quotas, every
    sub-block's graph on the VLM's lowest TPCs and a job graph per version on the others. The split being single
    layers, a period's work is any run of sub-blocks from the refresh's prefix: period_as runs it under a side chosen
    between the periods (the policy's edge), through Replay.period — the serial and the fixed modes' own code.
    period() itself, which the warm-up and nothing else calls, runs under the plan's quota. The append (Step 6.3)
    happens inside period_as, after both sides are done and before the period's marks are taken."""

    def __init__(self, ctx, args, masks, witness):
        mode, args.co_run = args.co_run, "serial"  # the base class builds the serial mode's run
        Replay.__init__(self, ctx, args, masks, witness)  # not SelectReplay's: there is no plan file here
        args.co_run, self.mode = mode, "online"
        self.masks = masks
        self.policy_quotas = sorted(set(args.online_quotas))
        self.home_quota = min(self.policy_quotas)  # main() sets the original plan's: the warm-up's side
        self.partition = {}
        self.sides = {"serial": ("serial", None, None, self.job, self.jobs, [], [])}
        self.as_run = ("online", None, None, self.job, self.jobs, [], [])
        self.expert_stream, self.vlm_stream, self.join_stream = (torch.cuda.Stream() for _ in range(3))
        for stream in (self.expert_stream, self.vlm_stream, self.join_stream):
            stream.wait_stream(torch.cuda.current_stream())
        builders = self.versions if self.lifecycle is not None else [self.vlm]
        for quota in self.policy_quotas:
            vlm_tpcs, expert_tpcs = masks.lowest(quota), masks.others(masks.lowest(quota))
            vlm_capture, expert_capture = masks.masked_stream(vlm_tpcs), masks.masked_stream(expert_tpcs)
            for version in builders:
                for name in self.blocks:  # every sub-block of the split under this quota: any run of layers has a graph
                    version.capture_block(name, (name, quota), vlm_capture, witness=witness)
                version.capture_block("expert", ("expert", quota), expert_capture, witness=witness)  # the job check's steps
            jobs = [self._capture_job(expert_capture, witness, version) for version in builders]
            masks.clear(vlm_capture)
            vlm_sms = sorted(2 * tpc + i for tpc in vlm_tpcs for i in (0, 1))  # TPC i is the SM pair {2i, 2i + 1}
            expert_sms = sorted(2 * tpc + i for tpc in expert_tpcs for i in (0, 1))
            masks.clear(expert_capture)
            self.partition[quota] = {"names": list(self.blocks), "vlm_sms": vlm_sms, "expert_sms": expert_sms}
            self.sides[str(quota)] = ("fixed", quota, ("expert", quota), jobs[0],
                                      jobs if self.lifecycle is not None else None, vlm_sms, expert_sms)

    def period(self, names, force_fixed=False):
        """The warm-up's period (nothing else calls it): the sub-blocks under the original plan's quota (main() sets
        it; home_quota) — the one the policies start from — and a period without sub-blocks is the Expert job alone."""
        home = str(self.home_quota) if names else "serial"
        if names and home not in self.sides:
            raise SystemExit(f"--co-run online: the original plan's quota {home} has no captured graphs (--online-quotas)")
        saved = self._under(home)
        try:
            out = Replay.period(self, names, force_fixed)
        finally:
            self._restore(saved)
        out["plan_entry"] = ("serial", TPCS, TPCS) if not names else ("co-run", int(home), TPCS - int(home))
        out["appended"], out["appended_marks"] = [], []
        return out

    def period_as(self, names, execution, quota, append=None, release_ns=None, prefix_after=None):
        """One period's work as decided between the periods: the sub-blocks `names` under a side — ("co-run", q): the
        VLM's graphs of quota q beside the Expert job on the other TPCs; ("serial", TPCS): the Expert job alone on
        all TPCs when there are no sub-blocks, else the Expert job first and then the sub-blocks on all TPCs — through
        Replay.period under that side. `append`, with `release_ns` (the period's release) and `prefix_after` (the
        refresh's prefix once `names` are done), decides once both sides are done how many full-GPU sub-blocks follow
        (Step 6.3's R2, R3); they run on the VLM stream before the period's end event, so they are in the period
        response, in what the period leaves to the next one and — on a refresh's last period — in the KV's completion
        event and the publish. -> Replay.period's record, with plan_entry = (execution, vlm_tpcs, expert_tpcs),
        appended (the sub-blocks that followed), appended_marks, both_done_ms."""
        label = "serial" if execution == "serial" else str(quota)
        if label != "serial" and label not in self.sides:
            raise SystemExit(f"--co-run online: the quota {quota} has no captured graphs (--online-quotas)")
        entry = ("serial", TPCS, TPCS) if execution == "serial" else ("co-run", quota, TPCS - quota)
        saved = self._under(label)
        try:
            out = Replay.period(self, names)
            out["appended"], out["appended_marks"] = [], []
            out["both_done_ms"] = out["append_host_ms"] = out["append_gap_ms"] = None
            if append is not None and execution != "serial" and release_ns is not None \
                    and prefix_after is not None and prefix_after < len(self.blocks):
                self._append(out, append, release_ns, prefix_after)
        finally:
            self._restore(saved)
        out["plan_entry"] = entry
        if execution == "serial":
            out["restricted"] = "0" * len(names)
        return out

    def _append(self, out, append, release_ns, prefix_after):
        """Step 6.3's append, inside the period: both sides are done (the join has been waited for); the callable says
        how many of the refresh's next sub-blocks run now on all TPCs — it sees the time used since the period's
        release; they are launched on the VLM stream as the builder's unmasked graphs, and the period's end event, its
        VLM-done event, its publish stamp and its done time are taken again behind them. What the append itself costs is
        measured (Step 6.3's h): append_host_ms on the host's clock, from the both-done stamp to the launches being
        submitted; append_gap_ms on the GPU's clock, from a gate event recorded at that stamp to the first appended
        graph's start — the time the decision and the launch take before the appended work begins."""
        lc = self.lifecycle
        builder = self.versions[lc["building"]] if lc is not None and lc["building"] is not None else self.vlm
        v = self.vlm_stream
        gate = timed()
        gate.record(v)
        out["both_done_ms"] = (time.perf_counter_ns() - release_ns) / 1e6
        began = time.perf_counter_ns()
        count = append(prefix_after, out["both_done_ms"])
        if not count:
            return
        extra = self.blocks[prefix_after:prefix_after + count]
        marks = [(name, timed(), timed()) for name in extra]
        with torch.no_grad(), torch.cuda.stream(v):
            for name, began_, done in marks:
                began_.record(v)
                builder.replay_block(name)  # the unmasked graph: all TPCs, the Expert job being done
                done.record(v)
            out["append_host_ms"] = (time.perf_counter_ns() - began) / 1e6
            marks[-1][2].synchronize()
            out["append_gap_ms"] = gate.elapsed_time(marks[0][1])
            out["publish_ns"] = time.perf_counter_ns()  # the last VLM event is now an appended one's
            if out["vlm_done"] is not None:
                out["vlm_done"].record(v)
            out["end"].record(v)
            v.synchronize()
        out["done"] = time.perf_counter_ns()
        out["marks"] = out["marks"] + marks
        out["layers"] += sum(self.layers[name] for name in extra)
        out["restricted"] += "0" * count
        out["appended"], out["appended_marks"] = list(extra), marks

    def proof(self):
        """The witness of the online run — task book §2.1's "the mask takes effect" over every graph the policy can
        launch (the user's rule of 2026-12-16: all quotas, all sub-blocks, all versions). Per quota of --online-quotas
        one period with the Expert job beside EVERY sub-block of the split, every graph under the partition, each
        witness read after the whole period (force_fixed); with the life cycle once per version as the builder, the
        other one the reader, so both versions' job graphs and both versions' quota graphs are witnessed; the
        unmasked graphs likewise in one serial period. -> {"sides": {label: the sub-blocks, the SMs each graph ran
        on, the side's SMs, the wrong graphs, the period's marks}, "wrong": every masked graph outside its side's
        SMs, "coverage": what was witnessed, counted}."""
        lc = self.lifecycle
        builders = list(self.versions) if lc is not None else [self.vlm]
        sides = {}
        for label in ["serial"] + [str(q) for q in self.partition]:
            quota = None if label == "serial" else int(label)
            names = list(self.blocks)
            extras = {}
            for index, builder in enumerate(builders):
                saved_state = (lc["published"], lc["building"]) if lc is not None else None
                if lc is not None:
                    lc["published"] = 1 - index % 2 if len(builders) == 2 else (index + 1) % len(builders)
                    lc["building"] = index
                job = self.sides[label][4][lc["published"]] if lc is not None else self.sides[label][3]
                key = (lambda name: None) if quota is None else (
                    lambda name: ("expert", quota) if name == "expert" else (name, quota))
                graphs = {"expert": job, **{name: builder.sets[key(name)][name] for name in names}}
                for graph in graphs.values():
                    graph["seen"].zero_()
                torch.cuda.synchronize()
                saved = self._under(label)
                try:
                    period = Replay.period(self, names, force_fixed=True)
                finally:
                    self._restore(saved)
                sms = {name: self.witness.seen_sms(graph["seen"]) for name, graph in graphs.items()}
                vlm_sms, expert_sms = self.sides[label][5], self.sides[label][6]
                one = {"names": names, "sms": sms, "vlm_sms": vlm_sms, "expert_sms": expert_sms,
                       # masked graphs must have run on exactly their side's SMs; the unmasked ones are only listed
                       "wrong": {} if quota is None else {name: seen for name, seen in sms.items()
                                                          if seen != (expert_sms if name == "expert" else vlm_sms)},
                       "expert_done_ms": period["start"].elapsed_time(period["expert_done"]),
                       "vlm_block_end_ms": [period["start"].elapsed_time(done) for _, began, done in period["marks"]]}
                if lc is not None:
                    lc["published"], lc["building"] = saved_state
                if index == 0:
                    sides[label] = one
                else:
                    extras[index] = one
            if extras:
                sides[label]["versions"] = extras
                sides[label]["wrong"] = {**sides[label]["wrong"],
                                         **{f"v{k}:{n}": s for k, one in extras.items() for n, s in one["wrong"].items()}}
        quotas = len(self.partition)
        coverage = {"quotas": list(self.partition), "sub_blocks": len(self.blocks), "versions": len(builders),
                    "witness_periods": (quotas + 1) * len(builders),
                    "masked_vlm_graphs": quotas * len(self.blocks) * len(builders),
                    "masked_job_graphs": quotas * len(builders), "unmasked_graphs": (len(self.blocks) + 1) * len(builders)}
        return {"sides": sides, "coverage": coverage,
                "wrong": {f"{label}:{name}": seen for label, one in sides.items() for name, seen in one["wrong"].items()}}


def corun_proof(replay):
    """Task book §2.1's "the mask takes effect", for this run: one period in which the Expert job and every
    sub-block of a refresh run together, every graph under the partition where there is one, and each graph's
    witness is read only after the whole period. -> the SMs each graph ran on, the SMs the quotas name, the graphs
    that disagree ("wrong"), and the period's marks by CUDA events. Every graph of the partition is replayed in this
    period whatever the Expert job has done by the time a sub-block is launched (force_fixed). With the life cycle
    the period runs once per version as the builder (the reader being the other one), so both versions' job graphs
    and quota graphs are witnessed; the first pass is the proof the summary and the check name, the rest are under
    "versions"."""
    masked = replay.mode in ("fixed", "return")
    vlm_key = (lambda name: (name, replay.quota)) if masked else (lambda name: None)
    lc = replay.lifecycle
    builders = list(replay.versions) if lc is not None else [replay.vlm]
    proof = None
    extras = {}
    for index, builder in enumerate(builders):
        saved = (lc["published"], lc["building"]) if lc is not None else None
        if lc is not None:
            lc["published"], lc["building"] = 1 - index % 2 if len(builders) == 2 else (index + 1) % len(builders), index
        job = (replay.jobs[lc["published"]] if lc is not None else replay.job)
        graphs = {"expert": job}
        graphs.update({name: builder.sets[vlm_key(name)][name] for name in replay.blocks})
        for graph in graphs.values():
            graph["seen"].zero_()
        torch.cuda.synchronize()
        period = replay.period(list(replay.blocks), force_fixed=True)
        sms = {name: replay.witness.seen_sms(graph["seen"]) for name, graph in graphs.items()}
        wrong = {name: seen for name, seen in sms.items()
                 if masked and seen != (replay.expert_sms if name == "expert" else replay.vlm_sms)}
        one = {"sms": sms, "vlm_sms": replay.vlm_sms, "expert_sms": replay.expert_sms, "wrong": wrong,
               "expert_done_ms": period["start"].elapsed_time(period["expert_done"]),
               "vlm_block_end_ms": [period["start"].elapsed_time(done) for _, began, done in period["marks"]]}
        if lc is not None:
            lc["published"], lc["building"] = saved
        if proof is None:
            proof = one
        else:
            extras[index] = one
    if extras:
        proof["versions"] = extras
        proof["wrong"] = {**proof["wrong"], **{f"v{k}:{n}": s for k, one in extras.items() for n, s in one["wrong"].items()}}
    return proof


def timed_replay(replay, args, period_ms, arrive, plan):
    """One timed replay under the clock -> the counted period rows, the lead-in's rows and the refresh rows.

    The clock starts when this is called: no idle gap before its first period. Its first --lead-in periods run the
    plan on a scratch refresh and are the cold start, kept apart from the counted periods (the task book's §5.2);
    the counted periods start with a refresh released in their first one. `plan`: the sub-blocks of the refresh in
    progress that the periods of one refresh take, in turn. With the life cycle the scratch refresh is dropped
    unpublished (replay.discard_build), every counted refresh acquires its build version behind the readers' gate,
    a refresh completed on the GPU is published the moment its last sub-block's event is observed (t_publish,
    §7.2's ready), and — with --refresh-restart — a refresh unfinished at release + k periods has its partial build
    discarded once and rebuilt; §7.2: late is counted, nothing dropped, nothing re-timed."""
    span = period_ms * 1e6  # ns
    origin = time.perf_counter_ns()
    lc = getattr(replay, "lifecycle", None)
    rows, lead_in, refreshes, queue, current, j = [], [], [], [], None, 0
    pending_consume = None
    while len(refreshes) < args.refreshes:
        counted = j >= args.lead_in
        if j == args.lead_in:
            current = None  # whatever scratch refresh the lead-in was on is dropped, not counted
            if lc is not None:
                replay.discard_build()  # its partial build is never published; its version goes back to the pool
        if counted and (j - args.lead_in) % arrive == 0 and (j - args.lead_in) // arrive < args.refreshes:
            queue.append(j)  # the release of a refresh: its input snapshot is fixed at r_j
        wake = time.perf_counter_ns()
        release = origin + j * span
        if wake < release:
            time.sleep((release - wake) / 1e9)
        if current is None and (queue or not counted):
            current = {"release": queue.pop(0) if queue else j, "next": 0, "busy_ms": 0.0, "late": 0,
                       "layers": 0, "discarded_layers": 0}
            if lc is not None:
                # the build's version: a free one whose readers have all finished (the gate), then its input
                # snapshot — the same input's reference is what its readers will be checked against
                index = (current["release"] - args.lead_in) // arrive
                current["input"] = ("B" if index % 2 else "A") if (lc["inputs"] and counted) else "A"
                current["build_version"], current["gate_wait_ms"] = replay.acquire_build_version()
                current["restarted"] = 0
                replay.set_version_input(current["build_version"], lc["observations"][current["input"]],
                                         current["input"])
        take = plan[(j - args.lead_in) % len(plan)]
        names = replay.blocks[current["next"]:current["next"] + take] if current else []
        m = replay.period(names)
        launch, done, start, marks = m["launch"], m["done"], m["start"], m["marks"]
        if lc is not None and pending_consume is not None:
            refreshes[pending_consume[0]]["t_consume_ms"] = (launch - pending_consume[1]) / 1e6
            pending_consume = None
        if lc is not None:
            lc["reader_done"][m["reader_version"]] = m["expert_done"]
        wake_late = (launch - release) / 1e6
        expert_ms = start.elapsed_time(m["expert_done"])
        cycle_ms = start.elapsed_time(m["end"])
        response = (done - release) / 1e6  # the main mark: r_j -> the host's completion notification
        row = {"period": j - args.lead_in if counted else j,  # the lead-in's rows are numbered from their own first
               "release_ms": ((j - args.lead_in) if counted else j) * period_ms,  # the plan: r_j - r_0 = j * P
               "wake_late_ms": wake_late, "expert_ms": expert_ms,
               "expert_response_ms": wake_late + expert_ms,
               "vlm_start_ms": start.elapsed_time(marks[0][1]) if m["vlm_done"] is not None and marks else "",
               "vlm_ms": sum(began.elapsed_time(done_) for _, began, done_ in marks),
               "vlm_span_ms": start.elapsed_time(m["vlm_done"]) if m["vlm_done"] is not None else "",
               "period_response_ms": wake_late + cycle_ms, MAIN_MARK: response,
               "on_time": response <= period_ms, "on_time_events": wake_late + cycle_ms <= period_ms,
               "expert_on_time": wake_late + expert_ms <= period_ms,
               "expert_step_end_ms": " ".join(f"{start.elapsed_time(x):.3f}" for x in m["step_ends"]),
               "blocks": "+".join(names), "layers": m["layers"],
               "block": names[-1] if names else "", "n_blocks": len(names),
               "returns": m["returns"], "restricted": m["restricted"],
               "refresh": (current["release"] - args.lead_in) // arrive if current and counted else ""}
        if lc is not None:
            row["reader_version"] = m["reader_version"]
            row["build_version"] = m["build_version"]
            row["xt_ok"] = m["xt_ok"]
        if "plan_entry" in m:  # --co-run select: the period as its plan entry ran it
            row["execution"], row["vlm_tpcs"], row["expert_tpcs"] = m["plan_entry"]
        (rows if counted else lead_in).append(row)
        if current:
            current["busy_ms"] += cycle_ms
            current["late"] += not row["on_time"]
            current["layers"] += m["layers"]
            current["next"] += len(names)
            if current["next"] >= len(replay.blocks):
                if counted:
                    began_ns = origin + current["release"] * span
                    # the refresh's wall deadline: release + k_planned * P (§7.2: late is counted, nothing
                    # dropped, nothing re-timed; a launched period cannot be preempted, so the decision on a
                    # deadline miss happens here, when the build is observed done)
                    missed = (done - began_ns) > arrive * span
                    if lc is not None and args.refresh_restart and missed and not current["restarted"]:
                        # the deadline passed while this build was in flight: a refreshed action this late is
                        # dropped once and the refresh rebuilds from its first sub-block (--refresh-restart);
                        # the readers go on with the published version, whose version of the buffers the gate
                        # keeps until their events — the partial work stays in the building version and is
                        # rewritten from its first sub-block
                        current["next"] = 0
                        current["restarted"] += 1
                        current["discarded_layers"] += current["layers"]  # the discarded pass's work, kept apart
                        current["layers"] = 0
                    else:
                        periods_in_refresh = j - current["release"] + 1
                        record = {"refresh": (current["release"] - args.lead_in) // arrive,
                                  "release_period": current["release"] - args.lead_in,
                                  "ready_period": j - args.lead_in, "k": periods_in_refresh,
                                  "ready_wall_ms": (done - began_ns) / 1e6,
                                  "ready_ms": (launch - began_ns) / 1e6 + cycle_ms,
                                  "busy_ms": current["busy_ms"], "periods_late": current["late"],
                                  # the work the refresh ran: one Expert job of replay.steps steps in each of its periods
                                  "layers": current["layers"], "discarded_layers": current["discarded_layers"],
                                  "expert_jobs": periods_in_refresh, "denoise_steps": periods_in_refresh * replay.steps}
                        if lc is not None:
                            # §7.2's ready time is release -> publish: the host's observation of the build's last
                            # sub-block event, stamped in the period before its join (not held back by the Expert job)
                            t_vlm_done = (launch - began_ns) / 1e6 + start.elapsed_time(marks[-1][2])
                            t_publish = (m["publish_ns"] - began_ns) / 1e6
                            record.update({"build_version": current["build_version"], "input": current["input"],
                                           "t_vlm_done_ms": t_vlm_done, "t_publish_ms": t_publish,
                                           "publish_obs_ms": t_publish - t_vlm_done, "t_consume_ms": "",
                                           "gate_wait_ms": current["gate_wait_ms"],
                                           "timeout": missed, "restarted": current["restarted"]})
                            refreshes.append(record)
                            pending_consume = (len(refreshes) - 1, m["publish_ns"])
                            replay.publish(current["build_version"])
                        else:
                            refreshes.append(record)
                        current = None
                else:
                    # the lead-in's scratch refreshes build for real and publish when complete — the §5.1 rule
                    # does not care whether the periods are counted; only a refresh dropped mid-build is
                    # unpublished, and that one the discard at the lead-in's end returns to the pool
                    if lc is not None:
                        replay.publish(current["build_version"])
                    current = None
        j += 1
    return rows, lead_in, refreshes


def online_replay(replay, args, period_ms, policy):
    """One replay under the clock with each period's work decided between the periods (the online mode's text).
    -> the counted period rows, the lead-in's rows, the completed refreshes' rows and the incomplete ones' (abandoned
    by the policy, superseded under --refresh-release every:N, or stuck).

    The clock is the static replay's: r_j = start + j * P, never re-based; a period that overruns leaves its lateness
    to the next one. A refresh starts — its input snapshot fixed, its build version acquired — in the period after
    the one before it ended (--refresh-release after), or every N periods whatever is in progress (the one in
    progress is then superseded: discarded, unpublished). In the first period of a refresh, its snapshot ready, the
    constructed time loss is taken once (--first-tick-loss; a pause does not bring a second one); in the periods
    --tick-loss names, the same after the release and before the policy is asked, once per refresh in each of them
    (Step 6.4). With --loss-sequence (Step 6.5) every period n of the replay takes the file's n-th loss instead — after
    its release, a refresh's first period after its snapshot — whatever the policy and whatever came before: every
    policy of a comparison reads the same file, so period n costs them all the same. Then the policy is asked for this
    period's work at the prefix reached and the time lost since the release beyond the modelled release overhead, and
    the period runs it: the edge's sub-blocks beside the Expert
    job, or the Expert job alone (a pause). A refresh is published when its last sub-block's event is observed, as in
    the static replay; one the
    policy finds without a path (NO_REFRESH_PATH) is abandoned in that period, unpublished. With --append, full-GPU
    layers may follow both sides' completion inside the period. §7.2: late is counted, nothing dropped, nothing
    re-timed."""
    span = period_ms * 1e6
    origin = time.perf_counter_ns()
    lc = getattr(replay, "lifecycle", None)
    end = len(replay.blocks)
    k_plan = len(policy.plan)
    overheads = policy.table.get("overheads", {})
    first_ms = float(overheads.get("first_tick_ms", 0.283283))      # the modelled release -> launch, the first period
    later_ms = float(overheads.get("later_tick_ms", 0.0935835))     # and the later ones
    every = args.release_every
    tick_losses = args.tick_losses
    sequence = args.loss_sequence["values"] if args.loss_sequence is not None else None
    rows, lead_in, refreshes, incomplete = [], [], [], []
    began, built_by = {}, {}
    current = pending_consume = None
    j = 0

    def unfinished(refresh, status, reason):
        """A refresh that ends without a publish: its build is discarded; a counted one is recorded among the
        incomplete ones."""
        if lc is not None:
            replay.discard_build()
        # a superseded refresh ends before the period that supersedes it runs; an abandoned or stuck one after its
        # period's decision
        periods = j - refresh["release"] + (status != "superseded")
        if refresh["counted"]:
            incomplete.append({"refresh": refresh["index"], "release_period": refresh["release"] - args.lead_in,
                               "end_period": j - args.lead_in, "k": periods, "status": status, "reason": reason,
                               "pauses": refresh["pauses"], "at_risk": refresh["at_risk"], "busy_ms": refresh["busy_ms"],
                               "periods_late": refresh["late"], "layers": refresh["layers"],
                               "expert_jobs": periods, "denoise_steps": periods * replay.steps,
                               "loss_ms": refresh["injected"] if refresh["injected"] is not None else 0.0,
                               "tick_losses": len(refresh["losses"]),
                               "tick_loss_ms": round(sum(refresh["losses"].values()), 6),
                               "seq_loss_ms": round(refresh["seq"], 6),
                               "build_version": refresh["build_version"] if lc is not None else ""})

    while current is not None or len(refreshes) + len(incomplete) < args.refreshes:
        counted = j >= args.lead_in
        wake = time.perf_counter_ns()
        release = origin + j * span
        if wake < release:
            time.sleep((release - wake) / 1e9)
        if j == args.lead_in and current is not None:
            # whatever scratch refresh the lead-in was on is dropped, not counted (as the static replay's)
            if lc is not None:
                replay.discard_build()
            current = None
        started = len(refreshes) + len(incomplete)
        due = every is not None and counted and (j - args.lead_in) % every == 0 and started < args.refreshes
        if current is not None and due:
            # a refresh is due and the one in progress has not ended: it is superseded, unpublished
            unfinished(current, "superseded", "release")
            current = None
            started = len(refreshes) + len(incomplete)   # the one that was in progress is among the incomplete now
        if current is None and (not counted or (started < args.refreshes and (every is None or due))):
            index = started
            current = {"release": j, "index": index, "counted": counted, "next": 0, "tick": 0, "busy_ms": 0.0,
                       "late": 0, "layers": 0, "appended": 0, "pauses": 0, "at_risk": 0, "replans": 0,
                       "injected": None, "losses": {}, "seq": 0.0, "decision_ms": [], "build_version": None, "gate_wait_ms": None}
            if lc is not None:
                # the build's version: a free one whose readers have all finished (the gate), then its input
                # snapshot — the same input's reference is what its readers will be checked against
                current["input"] = ("B" if index % 2 else "A") if (lc["inputs"] and counted) else "A"
                current["build_version"], current["gate_wait_ms"] = replay.acquire_build_version()
                replay.set_version_input(current["build_version"], lc["observations"][current["input"]],
                                         current["input"])
            current["snapshot_ms"] = (time.perf_counter_ns() - release) / 1e6
            began[index] = release
        # the constructed time loss: once per refresh, in its first period, the snapshot ready; the clock unchanged
        loss_ms = 0.0
        if current is not None and current["tick"] == 0 and args.first_tick_loss > 0 and current["injected"] is None:
            at = time.perf_counter_ns()
            time.sleep(args.first_tick_loss * 1e-3)
            loss_ms = (time.perf_counter_ns() - at) / 1e6
            current["injected"] = loss_ms
        dec, names, d, decision_ms, prefix, m = None, [], 0.0, 0.0, None, None
        if current is not None:
            current["tick"] += 1
            # Step 6.4: the loss of this period of the refresh (--tick-loss), after the release and before the policy is
            # asked — once per refresh in each such period whatever came before it (a pause brings no second one); the
            # clock unchanged, the loss in this period's d, nothing of the periods to come told
            if current["tick"] in tick_losses and current["tick"] not in current["losses"]:
                at = time.perf_counter_ns()
                time.sleep(tick_losses[current["tick"]] * 1e-3)
                loss_ms = (time.perf_counter_ns() - at) / 1e6
                current["losses"][current["tick"]] = loss_ms
            # Step 6.5: --loss-sequence — this period of the replay (its release number, the lead-in's counted in) takes
            # the file's loss, after the release and before the policy is asked, whatever the policy and whatever came
            # before; the clock unchanged, the loss in this period's d
            seq_ms = ""
            if sequence is not None:
                if j >= len(sequence):
                    raise SystemExit(f"--loss-sequence {args.loss_sequence['name']} has {len(sequence)} periods and this "
                                     f"replay reached period {j}: the file is too short for {args.refreshes} refreshes")
                seq_ms = sequence[j]
                current["seq"] += seq_ms
                loss_ms = 0.0
                if seq_ms > 0:
                    at = time.perf_counter_ns()
                    time.sleep(seq_ms * 1e-3)
                    loss_ms = (time.perf_counter_ns() - at) / 1e6
            prefix = current["next"]
            d = max(0.0, (time.perf_counter_ns() - release) / 1e6 - (first_ms if current["tick"] == 1 else later_ms))
            at = time.perf_counter_ns()
            dec = policy.decide(args.policy, prefix, d)
            decision_ms = (time.perf_counter_ns() - at) / 1e6
            current["decision_ms"].append(decision_ms)
        if dec is not None and dec["status"] == "RUN":
            edge = dec["edge"]
            names = replay.blocks[prefix:edge.j]
            execution = "serial" if edge.q == TPCS else "co-run"
            append = None  # Step 6.3's append after both sides are done: a co-run period whose edge leaves sub-blocks
            if args.append != "none" and execution == "co-run" and edge.j < end:
                append = lambda at_prefix, elapsed: policy.append(  # noqa: E731
                    args.append, at_prefix, elapsed, args.append_overhead)
            m = replay.period_as(names, execution, edge.q, append=append, release_ns=release, prefix_after=edge.j)
        else:
            m = replay.period_as([], "serial", TPCS)  # the Expert job alone: a pause, or no refresh due (every:N)
        launch, done, start, marks = m["launch"], m["done"], m["start"], m["marks"]
        if lc is not None and pending_consume is not None:
            index, publish_ns, began_ns = pending_consume
            # the first reader on the new version: this period's launch; the first action on the new KV is this
            # period's Expert job — its time from the refresh's release, and the job's own response in its period
            expert_ms = start.elapsed_time(m["expert_done"])
            record = refreshes[index]
            record["t_consume_ms"] = (launch - publish_ns) / 1e6
            record["t_action_ms"] = (launch - began_ns) / 1e6 + expert_ms
            record["first_action_period"] = j - args.lead_in
            record["first_action_expert_response_ms"] = (launch - began_ns) / 1e6 + expert_ms \
                - (j - args.lead_in - record["release_period"]) * period_ms
            pending_consume = None
        if lc is not None:
            lc["reader_done"][m["reader_version"]] = m["expert_done"]
        wake_late = (launch - release) / 1e6
        expert_ms = start.elapsed_time(m["expert_done"])
        cycle_ms = start.elapsed_time(m["end"])
        response = (done - release) / 1e6  # the main mark: r_j -> the host's completion notification
        status = dec["status"] if dec is not None else "IDLE"
        reader_refresh = built_by.get(m["reader_version"], "warm") if lc is not None else ""
        row = {"period": j - args.lead_in if counted else j,  # the lead-in's rows are numbered from their own first
               "release_ms": ((j - args.lead_in) if counted else j) * period_ms,  # r_j - r_0 = j * P
               "wake_late_ms": wake_late, "expert_ms": expert_ms, "expert_response_ms": wake_late + expert_ms,
               "vlm_start_ms": start.elapsed_time(marks[0][1]) if m["vlm_done"] is not None and marks else "",
               "vlm_ms": sum(began_.elapsed_time(done_) for _, began_, done_ in marks),
               "vlm_span_ms": start.elapsed_time(m["vlm_done"]) if m["vlm_done"] is not None else "",
               "period_response_ms": wake_late + cycle_ms, MAIN_MARK: response,
               "on_time": response <= period_ms, "on_time_events": wake_late + cycle_ms <= period_ms,
               "expert_on_time": wake_late + expert_ms <= period_ms,
               "expert_step_end_ms": " ".join(f"{start.elapsed_time(x):.3f}" for x in m["step_ends"]),
               "blocks": "+".join(names), "layers": m["layers"],
               "block": names[-1] if names else "", "n_blocks": len(names),
               "returns": m["returns"], "restricted": m["restricted"],
               "refresh": current["index"] if current and counted else "",
               # the online mode's own: the plan entry the period ran, and its decision
               "execution": m["plan_entry"][0], "vlm_tpcs": m["plan_entry"][1], "expert_tpcs": m["plan_entry"][2],
               "tick": current["tick"] if current else "",
               "loss_ms": (loss_ms if current else "") if sequence is not None
                          else (loss_ms if current and (current["tick"] == 1 or loss_ms) else ""),   # the loss taken in this period
               "seq_ms": seq_ms,   # Step 6.5: the sequence's value for this period of the replay ("" without a sequence)
               "snapshot_ms": current["snapshot_ms"] if current and current["tick"] == 1 else "",
               "d_ms": d if current else "", "decision_ms": decision_ms if current else "",
               "prefix": prefix if current else "", "status": status,
               "edge": dec["edge"].id if dec is not None and dec["edge"] else "",
               "origin": dec["origin"] if dec is not None else "", "pause": int(status in PAUSES),
               # which refresh built the version this period's Expert job read, and how old it was at the release
               "reader_refresh": reader_refresh,
               "obs_age_ms": (release - began[reader_refresh]) / 1e6 if isinstance(reader_refresh, int) else "",
               "appended": "+".join(m["appended"]) if m["appended"] else "",
               # Step 6.3: where layers were appended, when both sides were done (ms since the release) and what the
               # append itself cost — the host's decision and launches, and on the GPU's clock to the first appended graph
               "both_done_ms": "" if m["both_done_ms"] is None else m["both_done_ms"],   # every period the rule was asked in
               "append_host_ms": m["append_host_ms"] if m["appended"] else "",
               "append_gap_ms": m["append_gap_ms"] if m["appended"] else ""}
        if lc is not None:
            row["reader_version"], row["build_version"], row["xt_ok"] = m["reader_version"], m["build_version"], m["xt_ok"]
        else:
            row["reader_version"] = row["build_version"] = row["xt_ok"] = ""
        (rows if counted else lead_in).append(row)
        if current:
            current["busy_ms"] += cycle_ms
            current["late"] += not row["on_time"]
            current["layers"] += m["layers"]
            current["appended"] += len(m["appended"])
            if dec["status"] == "RUN":
                current["next"] = dec["edge"].j + len(m["appended"])
                current["replans"] += dec["origin"] != "plan"
            else:
                current["pauses"] += 1
                current["at_risk"] += dec["status"] == "EXPERT_AT_RISK"
            periods = j - current["release"] + 1
            if current["next"] >= end:
                if counted:
                    began_ns = began[current["index"]]
                    record = {"refresh": current["index"], "release_period": current["release"] - args.lead_in,
                              "ready_period": j - args.lead_in, "k": periods,
                              "ready_wall_ms": (done - began_ns) / 1e6,
                              "ready_ms": (launch - began_ns) / 1e6 + cycle_ms,
                              "busy_ms": current["busy_ms"], "periods_late": current["late"],
                              # the work the refresh ran: one Expert job of replay.steps steps in each of its periods
                              "layers": current["layers"], "discarded_layers": 0,
                              "expert_jobs": periods, "denoise_steps": periods * replay.steps,
                              # the online mode's own
                              "status": "complete", "pauses": current["pauses"], "at_risk": current["at_risk"],
                              "within_plan": periods <= k_plan, "replans": current["replans"],
                              "appended_layers": current["appended"],
                              "loss_ms": current["injected"] if current["injected"] is not None else 0.0,
                              "tick_losses": len(current["losses"]),
                              "tick_loss_ms": round(sum(current["losses"].values()), 6),
                              "seq_loss_ms": round(current["seq"], 6),
                              "decision_ms_median": statistics.median(current["decision_ms"]),
                              "decision_ms_max": max(current["decision_ms"]),
                              "first_action_period": "", "first_action_expert_response_ms": ""}
                    if lc is not None:
                        # §7.2's ready time is release -> publish: the host's observation of the build's last
                        # sub-block event, stamped in the period before its join
                        t_vlm_done = (launch - began_ns) / 1e6 + start.elapsed_time(marks[-1][2])
                        t_publish = (m["publish_ns"] - began_ns) / 1e6
                        record.update({"build_version": current["build_version"], "input": current["input"],
                                       "t_vlm_done_ms": t_vlm_done, "t_publish_ms": t_publish,
                                       "publish_obs_ms": t_publish - t_vlm_done, "t_consume_ms": "", "t_action_ms": "",
                                       "gate_wait_ms": current["gate_wait_ms"], "timeout": False, "restarted": 0})
                        built_by[current["build_version"]] = current["index"]
                    else:
                        record.update({"build_version": "", "input": "", "t_vlm_done_ms": "", "t_publish_ms": "",
                                       "publish_obs_ms": "", "t_consume_ms": "", "t_action_ms": "", "gate_wait_ms": "",
                                       "timeout": False, "restarted": 0})
                    refreshes.append(record)
                    if lc is not None:
                        pending_consume = (len(refreshes) - 1, m["publish_ns"], began_ns)
                        replay.publish(current["build_version"])
                else:
                    # the lead-in's scratch refreshes build for real and publish when complete — as the static replay's
                    if lc is not None:
                        replay.publish(current["build_version"])
                        built_by[current["build_version"]] = "scratch"
                current = None
            elif dec["status"] == "NO_REFRESH_PATH":
                # no complete refresh from this prefix: nothing published; the next refresh may start in the next period
                unfinished(current, "abandoned", dec["status"])
                current = None
            elif periods > 3 * k_plan + 2:
                unfinished(current, "stuck", dec["status"])     # cannot happen with the frozen tables; never loop for good
                current = None
        j += 1
    return rows, lead_in, refreshes, incomplete


def online_figures(rows, refreshes, incomplete, args, k_plan):
    """The figures of an online replay (the online mode's text): the perturbed first period's and all periods' Expert
    and joint violations; the periods a completed refresh took and how many of them stayed within the plan's; how
    many of the started refreshes completed, and what ended the others; the pauses; the KV's ready time and the first
    action on the new KV; the backlog, the observation age and the decision's own time; where the periods' work came
    from, each origin's violations beside its count."""
    def dist(values):
        return distribution(v for v in values if v not in ("", None))
    late = lambda group, key: sum(not r[key] for r in group)  # noqa: E731
    first = [r for r in rows if r["tick"] == 1]
    started = len(refreshes) + len(incomplete)
    ks = [r["k"] for r in refreshes]
    within = sum(k <= k_plan for k in ks)
    origins = {}
    for origin in sorted({r["origin"] for r in rows if r["origin"]}):
        group = [r for r in rows if r["origin"] == origin]
        one = [r for r in first if r["origin"] == origin]
        origins[origin] = {"n": len(group), "expert_violations": late(group, "expert_on_time"),
                           "joint_violations": late(group, "on_time"), "first_tick_n": len(one),
                           "first_tick_expert_violations": late(one, "expert_on_time")}
    first_actions = [r["first_action_expert_response_ms"] for r in refreshes if r["first_action_period"] != ""]
    taken = {}      # Step 6.4: the loss taken in each period --tick-loss names, and what each period of a refresh ran
    by_tick = {}
    for r in rows:
        if r["tick"] == "":          # a period without a refresh (--refresh-release every:N's idle ones)
            continue
        if args.tick_losses and r["tick"] != 1 and r["loss_ms"] != "":   # the rows' ticks are ints here; the CSV writes them as text
            taken.setdefault(str(r["tick"]), []).append(r["loss_ms"])
        one = by_tick.setdefault(str(r["tick"]), {"n": 0, "sides": Counter(), "layers": []})
        one["n"] += 1
        one["sides"][f"{r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}"] += 1
        one["layers"].append(int(r["layers"]))
    return {
        "policy": args.policy, "first_tick_loss_ms": args.first_tick_loss,
        "tick_losses_ms": {str(t): x for t, x in sorted(args.tick_losses.items())}, "append": args.append,
        "refresh_release": args.refresh_release, "plan_periods": k_plan,
        # Step 6.5: the loss sequence every period took (the file's value, and what the sleep took), and a refresh's load
        "loss_sequence": None if args.loss_sequence is None else {"name": args.loss_sequence["name"], "sha256": args.loss_sequence["sha256"],
                                                                  "periods": len(args.loss_sequence["values"])},
        "seq_ms": dist(r.get("seq_ms", "") for r in rows),
        "seq_taken_ms": dist(r.get("loss_ms", "") for r in rows) if args.loss_sequence is not None else None,
        "seq_loss_ms": dist(r.get("seq_loss_ms", "") for r in refreshes),
        "first_tick": {"n": len(first), "expert_violations": late(first, "expert_on_time"),
                       "joint_violations": late(first, "on_time"),
                       "wake_late_ms": dist(r["wake_late_ms"] for r in first),
                       "loss_ms": dist(r["loss_ms"] for r in first),
                       "snapshot_ms": dist(r["snapshot_ms"] for r in first),
                       "decision_ms": dist(r["decision_ms"] for r in first)},
        "periods": {"n": len(rows), "expert_violations": late(rows, "expert_on_time"),
                    "joint_violations": late(rows, "on_time"), "pauses": sum(int(r["pause"]) for r in rows)},
        "refreshes_started": started, "refreshes_completed": len(refreshes),
        "completion_rate": len(refreshes) / started if started else None,
        "incomplete": dict(sorted(Counter(r["status"] for r in incomplete).items())),
        "k_histogram": dict(sorted(Counter(ks).items())),
        "within_plan": within,
        "within_plan_rate": within / len(ks) if ks else None,
        "within_plan_of_started": within / started if started else None,
        "pauses": dict(sorted(Counter(r["status"] for r in rows if r["pause"]).items())),
        "refreshes_with_a_pause": sum(r["pauses"] > 0 for r in refreshes),
        "origins": dict(sorted(Counter(r["origin"] for r in rows if r["origin"]).items())), "by_origin": origins,
        "kv_ready_ms": dist(r["t_publish_ms"] for r in refreshes),
        "t_vlm_done_ms": dist(r["t_vlm_done_ms"] for r in refreshes),
        "t_action_ms": dist(r["t_action_ms"] for r in refreshes),
        "first_action_expert_response_ms": distribution(first_actions),
        "first_action_expert_violations": sum(v > args.period_ms[0] for v in first_actions),
        "decision_ms": dist(r["decision_ms"] for r in rows),
        "snapshot_ms": dist(r["snapshot_ms"] for r in rows),
        "loss_ms": dist(r["loss_ms"] for r in first),        # the first period's, every refresh
        "tick_loss_ms": {t: dist(v) for t, v in sorted(taken.items(), key=lambda kv: int(kv[0]))},
        "tick_loss_injections": sum(len(v) for v in taken.values()),
        "sides": dict(sorted(Counter(f"{r['execution']} {r['vlm_tpcs']}/{r['expert_tpcs']}" for r in rows).items())),
        "by_tick": {t: {"n": one["n"], "sides": dict(sorted(one["sides"].items())), "layers_median": statistics.median(one["layers"])}
                    for t, one in sorted(by_tick.items(), key=lambda kv: int(kv[0]))},
        "observation_age_ms": dist(r["obs_age_ms"] for r in rows),
        "appended_layers": sum(len(r["appended"].split("+")) for r in rows if r["appended"]),
    }


def slack(figures, period_ms):
    """The deadline's distance to a distribution of the main mark: P less its median, p99 and max (the last is the
    smallest slack seen)."""
    return {"slack_median_ms": period_ms - figures["median"], "slack_p99_ms": period_ms - figures["p99"],
            "slack_min_ms": period_ms - figures["max"]}


def chain_order(composition):
    """Sort key of a period's sub-blocks as printed ("siglip+pg0"): SigLIP first, then by block number."""
    return [int(name[2:]) if name.startswith("pg") else -1 for name in composition.split("+")]


def summarize(rows, refreshes, period_ms):
    """The figures of one replay."""
    late = [not row["on_time"] for row in rows]
    longest = streak = 0
    for flag in late:
        streak = streak + 1 if flag else 0
        longest = max(longest, streak)
    progress = Counter(row["n_blocks"] for row in rows)
    main = distribution(row[MAIN_MARK] for row in rows)
    by_block = {}
    for blocks in sorted({row["blocks"] for row in rows if row["blocks"]}, key=chain_order):
        group = [row for row in rows if row["blocks"] == blocks]
        figures = {mark: distribution(row[mark] for row in group if row[mark] != "")
                   for mark in ("vlm_ms", "vlm_span_ms", "expert_ms", "period_response_ms", MAIN_MARK)}
        figures.update(n=len(group), violations=sum(not row["on_time"] for row in group),
                       layers=group[0]["layers"], returns=sum(int(row["returns"]) for row in group))
        figures.update(slack(figures[MAIN_MARK], period_ms))
        by_block[blocks] = figures
    out = {
        "period_ms": period_ms, "periods": len(rows), "refreshes": len(refreshes), "main_mark": MAIN_MARK,
        **{mark: distribution(row[mark] for row in rows if row[mark] != "") for mark in PERIOD_MARKS},
        # what the events do not see: the launch and the synchronize's return, between the event mark and the main one
        "notification_after_events_ms": distribution(row[MAIN_MARK] - row["period_response_ms"] for row in rows),
        "period_violations": sum(late), "event_violations": sum(not row["on_time_events"] for row in rows),
        "expert_violations": sum(not row["expert_on_time"] for row in rows),
        "longest_consecutive_violations": longest,
        **slack(main, period_ms),
        "by_block": by_block,
        "blocks_completed": sum(row["n_blocks"] for row in rows),
        "layers_completed": sum(int(row["layers"]) for row in rows),
        "blocks_per_period_histogram": {str(k): v for k, v in sorted(progress.items())},
        "layers_per_period_histogram": {str(k): v for k, v in sorted(Counter(int(row["layers"]) for row in rows).items())},
        "returns": sum(int(row["returns"]) for row in rows),
        "periods_with_a_return": sum(int(row["returns"]) > 0 for row in rows),
        "periods_with_two_or_more_blocks": sum(int(row["n_blocks"]) >= 2 for row in rows),
        "restricted_histogram": dict(sorted(Counter(row["restricted"] for row in rows if row["restricted"]).items())),
        **{mark: distribution(r[mark] for r in refreshes) for mark in REFRESH_MARKS},
        "k_histogram": dict(sorted(Counter(r["k"] for r in refreshes).items())),
        "refresh_periods_late": sum(r["periods_late"] for r in refreshes),
        "refreshes_with_a_late_period": sum(r["periods_late"] > 0 for r in refreshes),
    }
    if refreshes and "layers" in refreshes[0]:  # the work each refresh ran, as its periods add up
        out["work_per_refresh"] = {
            **{mark: distribution(r[mark] for r in refreshes) for mark in ("layers", "expert_jobs", "denoise_steps")},
            "discarded_layers": sum(r["discarded_layers"] for r in refreshes)}
    if rows and "xt_ok" in rows[0]:  # --lifecycle: the life cycle's own figures
        out["lifecycle"] = {
            "readers_checked": sum(row["xt_ok"] is not None for row in rows),
            "version_mismatches": sum(row["xt_ok"] is False for row in rows),
            "publishes": len(refreshes),
            "refresh_timeouts": sum(r["timeout"] for r in refreshes),
            "refresh_restarts": sum(r["restarted"] for r in refreshes),
            "input_histogram": dict(sorted(Counter(r["input"] for r in refreshes).items())),
            "build_version_histogram": dict(sorted(Counter(str(r["build_version"]) for r in refreshes).items())),
            **{f"refresh_{mark}": distribution(r[mark] for r in refreshes if r[mark] != "")
               for mark in LC_REFRESH_MARKS},
        }
        mismatches = out["lifecycle"]["version_mismatches"]
        if mismatches == 0:  # a zero is not a rate: the bound, the task book's §7.3
            out["lifecycle"]["no_mismatch_bound"] = {"readers": out["lifecycle"]["readers_checked"],
                                                     "mismatches_above_per_reader_95": 3.0 / max(1, out["lifecycle"]["readers_checked"])}
    if out["period_violations"] == 0:  # a zero is not a rate: the test length and its bound, the task book's §7.3
        out["no_violation_bound"] = {"periods": len(rows), "violations_above_per_period_95": 3.0 / len(rows)}
    return out


def replay_budget(replay, args, period_ms, arrive, plan, policy=None):
    """The warm-up and the timed replay under one budget; writes the CSV files and -> the summary's entry.

    Before the clock starts, the state of the board: the Expert job's time over the last warm-up pass (one period a
    sub-block) — "warm_up" in the entry — and with --expect-expert-ms a replay whose Expert job is not in that range
    stops here, with nothing timed. --co-run online: the replay is online_replay's, each period's work decided by
    `policy`, and the entry has the online figures beside the others."""
    warm = []
    if getattr(replay, "lifecycle", None) is not None:
        # the warm-up builds and publishes one complete scratch refresh, so the clock starts with a version
        # published (its cache the input the init proof checked) and the pool's rest free; the periods churn the
        # reader's x_t and the builder's buffers exactly as a timed one does
        version, _ = replay.acquire_build_version()
        replay.set_version_input(version, replay.lifecycle["observations"]["A"], "A")
    for _ in range(args.warmup):
        for name in replay.blocks:
            warm.append(replay.period([name]))
    if getattr(replay, "lifecycle", None) is not None:
        replay.publish(version)
    last = warm[-len(replay.blocks):]
    warm_up = {"expert_ms": {"median": statistics.median(m["start"].elapsed_time(m["expert_done"]) for m in last),
                             "max": max(m["start"].elapsed_time(m["expert_done"]) for m in last)}}
    if replay.mode != "serial":
        starts = [m["start"].elapsed_time(m["marks"][0][1]) for m in last]
        warm_up["vlm_start_ms"] = {"median": statistics.median(starts), "max": max(starts)}
    if last and "plan_entry" in last[0]:  # --co-run select and online: the job's time under each side the run uses
        by_side = {}
        for m in last:
            by_side.setdefault(m["plan_entry"], []).append(m["start"].elapsed_time(m["expert_done"]))
        warm_up["by_execution"] = {f"{e} {v}/{x}": {"median": statistics.median(t), "max": max(t)} for (e, v, x), t in by_side.items()}
    if args.expect_expert_ms and not args.expect_expert_ms[0] <= warm_up["expert_ms"]["median"] <= args.expect_expert_ms[1]:
        raise SystemExit(f"the Expert job took {warm_up['expert_ms']['median']:.1f} ms (median over the last warm-up "
                         f"periods, at most {warm_up['expert_ms']['max']:.1f}): outside {args.expect_expert_ms[0]:g}-"
                         f"{args.expect_expert_ms[1]:g} ms, the state this batch measures — another job on the board, "
                         "or the clocks not locked; nothing was timed")
    began = time.perf_counter()
    incomplete = []
    if getattr(args, "co_run", None) == "online":
        rows, lead_in, refreshes, incomplete = online_replay(replay, args, period_ms, policy)
    else:
        rows, lead_in, refreshes = timed_replay(replay, args, period_ms, arrive, plan)
    print(f"  P = {period_ms:g} ms: {len(rows)} periods after a lead-in of {len(lead_in)}, "
          f"{len(refreshes)} refreshes, {time.perf_counter() - began:.0f} s", flush=True)
    for name, marks in (("periods", rows), ("leadin", lead_in), ("refreshes", refreshes), ("incomplete", incomplete)):
        if not marks:
            continue
        with open(args.out / f"{name}_P{period_ms:g}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(marks[0]))
            writer.writeheader()
            writer.writerows(marks)
    entry = {"period_rows": rows, "lead_in_rows": lead_in, "refresh_rows": refreshes, "incomplete_rows": incomplete,
             "warm_up": warm_up, **summarize(rows, refreshes, period_ms), "lead_in_periods": len(lead_in),
             "lead_in_figures": {mark: distribution(row[mark] for row in lead_in if row[mark] != "")
                                 for mark in ("wake_late_ms", "expert_ms", "period_response_ms", MAIN_MARK)}}
    if getattr(args, "co_run", None) == "online":
        entry["online"] = online_figures(rows, refreshes, incomplete, args, len(policy.plan))
    return entry


def report(out, environment, blocks, summary):
    """Writes summary_replay.json — the figures of every replay, without the rows, which are in the CSV files — and
    prints them."""
    (out / "summary_replay.json").write_text(json.dumps(
        {"environment": environment, "blocks": blocks,
         "runs": {k: {m: v for m, v in run.items() if m not in ("period_rows", "refresh_rows", "lead_in_rows", "incomplete_rows")}
                  for k, run in summary.items()}},
        indent=2) + "\n")
    co_run = environment.get("co_run")
    for key, run in summary.items():
        period = run["period_ms"]
        print(f"\n{key}: {run['periods']} periods, {run['refreshes']} refreshes; sub-blocks completed "
              f"{run['blocks_completed']}, layers {run['layers_completed']}; the main mark is {run['main_mark']}",
              flush=True)
        cold = run["lead_in_figures"]
        print(f"  lead-in    {run['lead_in_periods']} periods apart: wake_late max {cold['wake_late_ms']['max']:.3f}, "
              f"expert_ms max {cold['expert_ms']['max']:.2f}, period response max {cold['period_response_ms']['max']:.2f} "
              f"by events, {cold[MAIN_MARK]['max']:.2f} ms by the host's clock", flush=True)
        print(f"  wake_late  median {run['wake_late_ms']['median']:.3f}  p99 {run['wake_late_ms']['p99']:.3f}  "
              f"max {run['wake_late_ms']['max']:.3f} ms", flush=True)
        print(f"  expert_ms  median {run['expert_ms']['median']:.2f}  p99 {run['expert_ms']['p99']:.2f}  "
              f"max {run['expert_ms']['max']:.2f}", flush=True)
        if run["vlm_start_ms"]:
            start, span = run["vlm_start_ms"], run["vlm_span_ms"]
            print(f"  the VLM side of a period, by events: first sub-block started median {start['median']:.3f}  "
                  f"max {start['max']:.3f} ms after the period's start; sub-blocks ended median {span['median']:.2f}  "
                  f"p99 {span['p99']:.2f}  max {span['max']:.2f} ms", flush=True)
        for mark, label in (("period_response_ms", "period response, events   "),
                            (MAIN_MARK, "PERIOD RESPONSE, main mark ")):
            d = run[mark]
            print(f"  {label} median {d['median']:.2f}  p99 {d['p99']:.2f}  p99.9 {d['p999']:.2f}  max {d['max']:.2f} ms",
                  flush=True)
        after = run["notification_after_events_ms"]
        print(f"  the main mark after the event mark (the launch and the synchronize's return): median "
              f"{after['median']:.3f}  p99 {after['p99']:.3f}  max {after['max']:.3f} ms", flush=True)
        print(f"  slack to the deadline, P - main mark: median {run['slack_median_ms']:.2f}  p99 {run['slack_p99_ms']:.2f}"
              f"  smallest seen {run['slack_min_ms']:.2f} ms", flush=True)
        for block, figures in run["by_block"].items():
            d = figures[MAIN_MARK]
            ends = (f"  sub-blocks ended {figures['vlm_span_ms']['median']:6.2f}  max {figures['vlm_span_ms']['max']:6.2f}"
                    if figures["vlm_span_ms"] else "")
            print(f"  period of {block:12s} n {figures['n']:4d}  vlm {figures['vlm_ms']['median']:6.1f}  expert "
                  f"{figures['expert_ms']['median']:6.2f}  response median {d['median']:6.2f}  p99 {d['p99']:6.2f}  "
                  f"max {d['max']:6.2f}  slack p99 {figures['slack_p99_ms']:5.2f}  smallest {figures['slack_min_ms']:5.2f}"
                  f"  violations {figures['violations']}{ends}", flush=True)
        print(f"  violations: period {run['period_violations']} of {run['periods']} by the main mark "
              f"({run['event_violations']} by the event mark), Expert {run['expert_violations']}; longest run "
              f"{run['longest_consecutive_violations']}"
              + (f"; zero -> bound {run['no_violation_bound']['violations_above_per_period_95']:.4f} per period at 95 %"
                 if "no_violation_bound" in run else ""), flush=True)
        print(f"  VLM progress, sub-blocks a period {run['blocks_per_period_histogram']}, PaliGemma layers "
              f"{run['layers_per_period_histogram']}; periods with two or more sub-blocks "
              f"{run['periods_with_two_or_more_blocks']}", flush=True)
        if co_run:
            print(f"  restricted per sub-block, as counted: {run['restricted_histogram']}", flush=True)
        if co_run and co_run["mode"] == "return":
            print(f"  returns: {run['returns']} sub-block(s) ran on all TPCs after the Expert completed, in "
                  f"{run['periods_with_a_return']} of {run['periods']} periods", flush=True)
        ready = run["ready_wall_ms"]
        print(f"  k: {run['k_histogram']}; refresh ready (r_release -> the host's notification) median {ready['median']:.2f}"
              f"  p99 {ready['p99']:.2f}  max {ready['max']:.2f} ms; refreshes with a late period "
              f"{run['refreshes_with_a_late_period']}", flush=True)
        life = run.get("lifecycle")
        if life:
            publish, consume = life["refresh_t_publish_ms"], life["refresh_t_consume_ms"]
            obs = life["refresh_publish_obs_ms"]
            print(f"  lifecycle: {life['publishes']} publishes, {life['version_mismatches']} bitwise mismatch(es) in "
                  f"{life['readers_checked']} reader checks"
                  + (f"; zero -> bound {life['no_mismatch_bound']['mismatches_above_per_reader_95']:.4f} per reader at 95 %"
                     if life["version_mismatches"] == 0 else "")
                  + f"; timeouts {life['refresh_timeouts']}, restarts {life['refresh_restarts']}, "
                  f"gate wait median {life['refresh_gate_wait_ms']['median']:.3f} max {life['refresh_gate_wait_ms']['max']:.3f} ms",
                  flush=True)
            print(f"    §7.2's ready = t_publish - t_release: median {publish['median']:.2f}  p99 {publish['p99']:.2f}  "
                  f"max {publish['max']:.2f} ms; t_vlm_done median {life['refresh_t_vlm_done_ms']['median']:.2f}; the "
                  f"publish observed {obs['median']:.3f} ms after the event; the first reader on the new version "
                  f"{consume['median']:.3f} ms after t_publish (median)", flush=True)
        online = run.get("online")
        if online:  # --co-run online: the step's figures (the online mode's text)
            def say(figures, unit=""):
                return "—" if figures is None else f"{figures['median']:.3f} / p99 {figures['p99']:.3f} / max {figures['max']:.3f}{unit}"
            first, periods = online["first_tick"], online["periods"]
            rate = "—" if online["within_plan_rate"] is None else f"{100 * online['within_plan_rate']:.1f} %"
            print(f"  online: policy {online['policy']}, the first period's loss {online['first_tick_loss_ms']:g} ms"
                  + (f", the losses of periods {online['tick_losses_ms']} ms" if online["tick_losses_ms"] else "")
                  + (f", the loss sequence {online['loss_sequence']['name']} ({online['loss_sequence']['periods']} periods, sha256 "
                     f"{online['loss_sequence']['sha256'][:16]}…)" if online.get("loss_sequence") else "")
                  + f", release {online['refresh_release']}, the plan {online['plan_periods']} periods, append {online['append']}",
                  flush=True)
            print(f"    the perturbed first period ({first['n']}): Expert violations {first['expert_violations']}, joint "
                  f"{first['joint_violations']}; the loss taken {say(first['loss_ms'])} ms after a snapshot ready in "
                  f"{say(first['snapshot_ms'])} ms", flush=True)
            print(f"    all periods ({periods['n']}): Expert violations {periods['expert_violations']}, joint "
                  f"{periods['joint_violations']}, pauses {periods['pauses']}", flush=True)
            print(f"    refreshes: started {online['refreshes_started']}, completed {online['refreshes_completed']}, "
                  f"unfinished {online['incomplete']}; k {online['k_histogram']}; within the plan's periods "
                  f"{online['within_plan']} = {rate} of the completed", flush=True)
            print(f"    pauses by status {online['pauses']}, refreshes with a pause {online['refreshes_with_a_pause']}; "
                  f"the periods' work by origin {online['origins']}", flush=True)
            print("    each origin's Expert / joint violations: "
                  + "; ".join(f"{k} {v['expert_violations']} / {v['joint_violations']}" for k, v in online["by_origin"].items()),
                  flush=True)
            print(f"    KV ready (release -> publish) {say(online['kv_ready_ms'])} ms; the first action on the new KV "
                  f"{say(online['t_action_ms'])} ms, its Expert job past its period in "
                  f"{online['first_action_expert_violations']} refreshes", flush=True)
            wake = run["wake_late_ms"]
            print(f"    the decision's own time {say(online['decision_ms'])} ms; backlog (wake_late, all periods) median "
                  f"{wake['median']:.3f} p99 {wake['p99']:.3f} max {wake['max']:.3f} ms; the observation's age at the "
                  f"release {say(online['observation_age_ms'])} ms; appended layers {online['appended_layers']}", flush=True)
    print(f"\nwrote {out}: periods_P*.csv, leadin_P*.csv, refreshes_P*.csv"
          + (", incomplete_P*.csv" if any(run.get("online") for run in summary.values()) else "")
          + ", summary_replay.json", flush=True)


def input_b_of(observation):
    """The alternating test's input B: the run's observation with its images negated — a different input to every
    pixel and so to every key/value entry, while masks, token lengths and the state stay the input A's."""
    b = copy_module.copy(observation)
    b.images = {name: -image for name, image in observation.images.items()}
    return b


def lifecycle_init(replay, ctx, args):
    """The init proof of the life cycle: on every input, one direct inference per version — the versions must be
    bitwise interchangeable (a reader on any version has to see the same key/value cache), and each version's
    graphs must replay the direct inference bitwise (the platform's acceptance). The input's own reference is the
    version-0 direct run the per-period reader checks go against. The layout's action cross-check against
    FlashRT's contract is not repeated here — in the 561 layout direct-vs-openpi is bitwise False by design (the
    layout computes other positions; the k8-contract batch of 2026-12-10, results/20261210-k8-contract/check:
    max |diff| 0.0994, the same for every version, while graph-vs-direct was bitwise True)."""
    lc = replay.lifecycle
    inputs = {"A": ctx["observation"]}
    if args.alternating_inputs:
        inputs["B"] = input_b_of(ctx["observation"])
    lc["observations"] = inputs
    proof = {}
    for name, observation in inputs.items():
        versions_equal, graphs_equal, worst = True, True, 0.0
        reference = None
        for version in range(len(replay.versions)):
            replay.set_version_input(version, observation, name)
            with torch.no_grad():
                direct = replay.versions[version].run_direct(replay.noise)
                graphed = replay.versions[version].replay(replay.noise)
            if version == 0:
                lc["references"][name] = direct.clone()
                reference = direct
            else:
                against_reference = compare(reference, direct)
                versions_equal = versions_equal and against_reference["bitwise_equal"]
                worst = max(worst, against_reference["max_abs_diff"])
            against = reference if version else direct  # version 0's graphs go against its own direct run
            graphs_equal = graphs_equal and compare(against, graphed)["bitwise_equal"]
        proof[name] = {"versions_bitwise_equal": versions_equal, "graphs_bitwise_equal": graphs_equal,
                       "max_abs_diff": worst, "versions_compared": len(replay.versions)}
        if not versions_equal or not graphs_equal:
            raise SystemExit(f"the life cycle's init proof failed on input {name}: versions bitwise "
                             f"{versions_equal}, graphs bitwise {graphs_equal}, max |diff| {worst:.3e} — "
                             "the versions are not interchangeable or a graph is not a replay of the blocks")
    return {"versions": len(replay.versions), "alternating_inputs": args.alternating_inputs,
            "refresh_restart": args.refresh_restart,
            "inputs": {name: what for name, what in
                       (("A", "the run's observation"), ("B", "input A with its images negated")) if name in inputs},
            "init_proof": proof,
            "input_reference": "the version-0 direct run per input; the per-period reader checks compare the "
                               "reader's x_t against it bitwise",
            "layout_note": "direct-vs-openpi is bitwise False in the 561 layout by design (max |diff| 0.0994, "
                           "results/20261210-k8-contract/check); the layout's cross-check is that batch's",
            "rule": "a reader binds at its launch and keeps its version for the whole job; the built version is "
                    "published when its last sub-block's event is observed; a version is rebuilt only behind the "
                    "gate of its readers' GPU events (§5.1), and §7.2's ready is t_publish - t_release"}


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    masks = witness = None
    if args.co_run != "serial":  # every graph then holds the smid witness: the proof that the mask takes effect
        if not args.witness.exists():
            raise SystemExit(f"--co-run {args.co_run} needs the witness library: {args.witness} does not exist")
        witness = SmidWitness(args.witness)
        if args.co_run != "dual":
            if not args.smctrl.exists():
                raise SystemExit(f"--co-run {args.co_run} needs libsmctrl: {args.smctrl} does not exist")
            masks = StreamMasks(args.smctrl)
    ctx = setup(args)
    ctx["raw_model"], ctx["model"] = ctx["model"], handed_model(ctx["model"], ctx["observation"], args.layout)
    computed, live = positions(ctx["raw_model"], ctx["observation"], args.layout)
    print(f"loaded; token layout {args.layout}: {computed} positions computed, {live} live; "
          f"prompt {ctx['n_tokens']} tokens", flush=True)
    summary = {}
    with torch.no_grad():
        at_capture = time.perf_counter()
        replay = (SelectReplay if args.co_run == "select" else OnlineReplay if args.co_run == "online" else Replay)(
            ctx, args, masks, witness)
        capture_seconds = time.perf_counter() - at_capture     # the graphs' capture and checks, before anything is timed
        # the blocks must freeze the positions the summary names: no run under a layout it does not compute
        if any(n != computed for n in replay.prefix_positions.values()):
            raise SystemExit(f"the graphs froze {replay.prefix_positions} positions, the summary would name {computed} "
                             f"(token layout {args.layout})")
        # the startup checks of the fixed conditions (2026-12-13), before anything is timed: what every graph froze,
        # read from the objects, and the frequencies the board runs at, read from sysfs
        replay.check_frozen(computed)
        frozen = replay.frozen_input()
        clocks_start = clock_state()
        if check_clocks(clocks_start, args.expect_clocks) is False:
            raise SystemExit(f"the board is not at the frequencies this batch fixes: {clocks_start}, expected "
                             f"{args.expect_clocks} (CPU kHz, GPU Hz, EMC Hz) — nothing was timed")
        print(f"frozen input: {frozen}", flush=True)
        print(f"clocks at the start: {clocks_start}"
              + (f" (expected {args.expect_clocks})" if args.expect_clocks else ""), flush=True)
        lifecycle_env = lifecycle_init(replay, ctx, args) if args.lifecycle else None
        if lifecycle_env:
            print(f"lifecycle: {lifecycle_env['versions']} versions, inputs "
                  f"{'A/B alternating' if args.alternating_inputs else 'A only'}, restart {args.refresh_restart}; "
                  f"the init proof, versions and graphs bitwise: "
                  + ", ".join(f"input {name} {'ok' if p['versions_bitwise_equal'] and p['graphs_bitwise_equal'] else 'MISMATCH'}"
                              for name, p in lifecycle_env["init_proof"].items()), flush=True)
        plan = args.plan or [args.blocks_per_period]
        if min(plan) < 1 or (args.plan and sum(plan) != len(replay.blocks)):
            raise SystemExit(f"the plan {plan} does not cover the split's {len(replay.blocks)} sub-blocks: its entries "
                             "must add up to them, one refresh a plan cycle")
        policy = None
        if args.co_run == "online":
            # the online run's own startup checks, before anything is timed: the split is single layers (every prefix
            # of the refresh is a block boundary, so every edge has its graphs), one budget a run, the frozen tables are
            # this budget's, and every quota the tables can launch has its captured graphs
            layers = split_of(args)
            if len(replay.blocks) != 19 or len(layers) != 18 or any(n != 1 for n in layers):
                raise SystemExit(f"--co-run online needs the single-layer split (18 blocks of one PaliGemma layer), "
                                 f"not {layers}: every prefix of the refresh must be a block boundary")
            if len(args.period_ms) != 1:
                raise SystemExit("--co-run online takes one --period-ms: one budget a run, as its tables are")
            policy = Policy(args.online_table)
            if args.policy not in policy.policies:
                raise SystemExit(f"--policy {args.policy} does not run on the tables {args.online_table}: they carry "
                                 f"{policy.policies}")
            if args.loss_sequence is not None and len(args.loss_sequence["values"]) < args.lead_in + args.refreshes * len(policy.plan):
                # the fewest periods the replay can take (every refresh in the plan's periods, no pause); a run that
                # needs more than the file has stops on the first period without a value
                raise SystemExit(f"--loss-sequence {args.loss_sequence['name']} has {len(args.loss_sequence['values'])} periods; "
                                 f"{args.refreshes} refreshes of {len(policy.plan)} periods after a lead-in of {args.lead_in} need "
                                 f"at least {args.lead_in + args.refreshes * len(policy.plan)}")
            if policy.period != args.period_ms[0] or policy.deadline != args.period_ms[0]:
                raise SystemExit(f"the tables {args.online_table} are for P = {policy.period:g} ms and D = "
                                 f"{policy.deadline:g} ms, this run's budget is {args.period_ms[0]:g} ms — not running on them")
            launchable = {edge.q for edges in policy.allowed.values() for edge in edges} | set(policy.plan_quotas)
            missing = sorted(launchable - set(replay.policy_quotas) - {TPCS})
            if missing:
                raise SystemExit(f"the tables can launch the quota(s) {missing}, whose graphs are not captured "
                                 f"(--online-quotas {replay.policy_quotas}) — not running on them")
            chain = [policy.edges[policy.plan[p]] for p in sorted(policy.plan)]  # the plan names edges by id
            if chain[0].i != 0 or chain[-1].j != len(replay.blocks) or any(a.j != b.i for a, b in zip(chain, chain[1:])):
                raise SystemExit("the original plan is not a chain of edges from prefix 0 to the split's end")
            replay.home_quota = min(policy.plan_quotas)  # the warm-up runs under the original plan's quota
        periods_per_refresh = len(plan) if args.plan else -(-len(replay.blocks) // args.blocks_per_period)
        if args.co_run == "select":  # one Expert job, one quota a period: the sub-blocks a period takes share one entry
            taken, at = [], 0
            while at < len(replay.blocks):
                take = plan[len(taken) % len(plan)]
                taken.append(replay.blocks[at:at + take])
                at += take
            mixed = [group for group in taken if len({replay.of[name] for name in group}) > 1]
            if mixed:
                raise SystemExit(f"the periods' plan mixes plan entries in one period: {mixed} — every sub-block of a "
                                 "period must run the same way (the Expert job has one quota a period)")
        arrive = args.arrive or periods_per_refresh
        if args.co_run == "online":
            # what a refresh takes is the policy's from one refresh to the next; the record names the original plan's
            arrive = periods_per_refresh = len(policy.plan)
        job_equal = None if replay.job is None else replay.job_check()
        if job_equal is False:
            raise SystemExit("the Expert job graph and the step graphs disagree on the same noise: not a replay of the job")
        proof = ((replay.proof() if args.co_run in ("select", "online") else corun_proof(replay))
                 if witness is not None else None)
        if proof and proof["wrong"]:
            raise SystemExit(f"graphs ran outside their quota's SMs in one co-run period: {proof['wrong']} "
                             f"(the quotas name VLM {proof['vlm_sms']}, Expert {proof['expert_sms']})" if args.co_run not in ("select", "online")
                             else f"graphs ran outside their side's SMs in the witness periods: {proof['wrong']}")
        print(f"graphs captured; sub-blocks {replay.blocks}; Expert job {args.steps} step(s); prefix "
              f"{replay.prefix_positions['vlm']} positions in the VLM's graphs, {replay.prefix_positions['expert']} in "
              f"the Expert's; a refresh released "
              + (f"as the policy and --refresh-release {args.refresh_release} decide" if args.co_run == "online"
                 else f"every {arrive} period(s)"), flush=True)
        if args.co_run == "online":
            print(f"co-run online: policy {args.policy}; the tables {args.online_table} (P = {policy.period:g} ms, "
                  f"δ = {policy.margin:g} ms, profile {policy.table.get('profile')}); the original plan "
                  + " | ".join(f"{policy.edges[e].label} at {policy.edges[e].q}/{TPCS - policy.edges[e].q}"
                               for e in policy.plan.values())
                  + f"; every sub-block's graphs under quotas {replay.policy_quotas} beside the unmasked ones; the first "
                  f"period's loss {args.first_tick_loss:g} ms"
                  + (f", the losses of periods {dict(sorted(args.tick_losses.items()))} ms" if args.tick_losses else "")
                  + (f", the loss sequence {args.loss_sequence['name']} ({len(args.loss_sequence['values'])} periods)" if args.loss_sequence else "")
                  + f", append {args.append}, its x_t "
                  f"{'equal' if job_equal else 'NOT EQUAL'} to the step graphs' on the same noise", flush=True)
            for label, one in proof["sides"].items():
                print(f"  witness of the {label} side ({len(one['names'])} sub-blocks), by events: Expert job "
                      f"{one['expert_done_ms']:.1f} ms, the last sub-block ended {one['vlm_block_end_ms'][-1]:.1f} ms; "
                      + ", ".join(f"{name} SMs {sms}" for name, sms in list(one["sms"].items())[:2])
                      + f" … {len(one['sms'])} graphs witnessed", flush=True)
            print(f"  the proof's coverage: {proof['coverage']}", flush=True)
        if args.co_run == "select":
            print(f"co-run select, the plan {args.select_plan}: "
                  + "; ".join(f"{name} {execution} {vlm}/{expert}" for name, (execution, vlm, expert) in replay.of.items())
                  + f"; the Expert job as one graph of {args.steps} steps under each side of the plan, its x_t "
                  f"{'equal' if job_equal else 'NOT EQUAL'} to the step graphs' on the same noise", flush=True)
            for label, one in proof["sides"].items():
                print(f"  witness of the {label} side ({'+'.join(one['names'])}), by events: Expert job "
                      f"{one['expert_done_ms']:.1f} ms, sub-blocks ended {[round(x, 1) for x in one['vlm_block_end_ms']]}; "
                      + ", ".join(f"{name} SMs {sms}" for name, sms in one["sms"].items()), flush=True)
        elif args.co_run not in ("serial", "online"):   # the online mode printed its own witness above
            print(f"co-run {args.co_run}"
                  + (f", the VLM's graphs on TPCs {masks.lowest(args.vlm_tpcs)} (SMs {replay.vlm_sms}), the Expert's on "
                     f"{masks.others(masks.lowest(args.vlm_tpcs))} (SMs {replay.expert_sms})" if masks else
                     ", no partition, every graph on all TPCs")
                  + f"; the Expert job as one graph of {args.steps} steps, its x_t "
                  f"{'equal' if job_equal else 'NOT EQUAL'} to the step graphs' on the same noise"
                  + (f"; the witness period, by events: Expert job {proof['expert_done_ms']:.1f} ms, sub-blocks ended "
                     f"{[round(x, 1) for x in proof['vlm_block_end_ms']]}" if proof else ""), flush=True)
            for name, sms in proof["sms"].items():
                print(f"  witness of {name:7s}: SMs {sms}", flush=True)
        if args.co_run == "serial":
            how = (f"as one graph of {args.steps} steps, one launch, its x_t "
                   f"{'equal' if job_equal else 'NOT EQUAL'} to the step graphs' on the same noise"
                   if not args.mark_steps else "launched as step graphs, an event behind each (--mark-steps)")
            print(f"serial: the Expert job {how}", flush=True)
        for period_ms in args.period_ms:
            summary[f"P={period_ms:g}"] = replay_budget(replay, args, period_ms, arrive, plan, policy=policy)
    gpu = torch.cuda.get_device_properties(0)
    environment = {
        "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0), "openpi_commit": ctx["commit"],
        "gpu": {"name": gpu.name, "sm_count": gpu.multi_processor_count, "memory_gib": round(gpu.total_memory / 2**30, 1)},
        "checkpoint": str(args.checkpoint), "checkpoint_layout": ctx["cfg"].layout,
        "token_layout": args.layout, "positions_computed": computed, "positions_live": live,
        "prefix_positions": replay.prefix_positions,
        "frozen_input": frozen, "action_horizon": ctx["cfg"].action_horizon,
        "model_dtypes": model_dtypes(ctx["model"]),
        "prompt_tokens": ctx["n_tokens"], "schedule_steps": args.num_steps, "expert_steps": args.steps,
        "layers_per_block": args.layers_per_block, "block_layers": split_of(args), "arrive_periods": arrive,
        "blocks_per_period": args.blocks_per_period, "plan": plan, "k": arrive, "refreshes": args.refreshes,
        "lead_in_periods": args.lead_in,
        "periods_per_refresh": periods_per_refresh, "layers_in_split": sum(replay.layers.values()),
        "expert_job_equal_to_steps": job_equal,  # the job graph's x_t against the step graphs' on the same noise
        "expert_job": ("one graph of the Expert job, one launch, in every mode" if not args.mark_steps
                       else "the serial mode's step graphs, an event behind each (--mark-steps: untimed smokes only)"),
        "clocks": {"at_start": clocks_start, "at_end": clock_state(), "expected": args.expect_clocks},
        "expert_steps_marked": args.mark_steps, "main_mark": MAIN_MARK,
        "capture_seconds": round(capture_seconds, 1),
        # what the process needed for its graphs: the peak of its resident memory over the run, and the device memory
        # torch's allocator held at most (a graph's pool is allocated before the capture)
        "memory": {"peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30, 2),
                   "torch_max_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "torch_max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)},
        "interference": args.interference or None,
        "lifecycle": lifecycle_env,
        # --co-run online: what the policy ran on. Its own key: m3's "外部干扰" row reads environment.interference
        **({"online": {"policy": args.policy, "table": str(args.online_table),
                       "table_sha256": hashlib.sha256(args.online_table.read_bytes()).hexdigest(),
                       "period_ms": policy.period, "margin_ms": policy.margin, "deadline_ms": policy.deadline,
                       "expert_margin_ms": policy.expert_margin, "profile": policy.table.get("profile"),
                       "plan": [policy.plan[p] for p in sorted(policy.plan)], "plan_periods": len(policy.plan),
                       "quotas_captured": replay.policy_quotas, "menu_quotas": policy.menu,
                       "first_tick_loss_ms": args.first_tick_loss,
                       "tick_losses_ms": {str(t): x for t, x in sorted(args.tick_losses.items())},
                       "loss_sequence": None if args.loss_sequence is None else {
                           "name": args.loss_sequence["name"], "sha256": args.loss_sequence["sha256"],
                           "periods": len(args.loss_sequence["values"]),
                           "mean_ms": sum(args.loss_sequence["values"]) / len(args.loss_sequence["values"]),
                           "max_ms": max(args.loss_sequence["values"]), "share_over_zero": sum(v > 0 for v in args.loss_sequence["values"]) / len(args.loss_sequence["values"])},
                       "refresh_release": args.refresh_release,
                       "append": args.append, "append_overhead_ms": args.append_overhead}}
           if args.co_run == "online" else {}),
        "co_run": None if args.co_run == "serial" else {
            "mode": args.co_run,
            # a plan's replay has a quota per sub-block, not one for the run
            # a plan's or a policy's replay has a quota a period, not one for the run: the periods' CSV has them
            **({"vlm_tpcs": None, "expert_tpcs": None, "plan_file": str(args.select_plan),
                "plan": [{"block": b, "execution": e, "vlm_tpcs": v, "expert_tpcs": x} for b, (e, v, x) in replay.of.items()],
                "quotas": sorted(replay.partition)} if args.co_run == "select" else
               {"vlm_tpcs": None, "expert_tpcs": None, "quotas": sorted(replay.partition)} if args.co_run == "online" else
               {"vlm_tpcs": args.vlm_tpcs if masks else None, "expert_tpcs": masks.tpcs - args.vlm_tpcs if masks else None}),
            "launch": "after r_j one host thread launches the Expert job, then the period's sub-blocks; no start gate",
            "expert_job": f"one graph of the {args.steps} steps, one launch; its x_t "
                          f"{'equal' if job_equal else 'NOT EQUAL'} to the {args.steps} step graphs' on the same noise",
            "proof": proof},
        # pi05_ref of 2026-12-10 12:03 has LEAN_LOAD; the AGX's copy of that day has not
        "model_load": "lean (COOVERLAP_LEAN_LOAD=1)" if getattr(ref, "LEAN_LOAD", False) else "standard",
        "load_seconds": {k: round(v, 1) for k, v in ctx["load_seconds"].items()},
        "clock": "host CLOCK_MONOTONIC (time.perf_counter_ns); r_j = start + j * P, never re-based; the main mark ends "
                 "at the host's completion notification after a synchronize; CUDA events from the launch decompose it",
        "kernels": "openpi eager kernels, each block one CUDA graph over fixed buffers; "
                   + ("one stream, no partition" if args.co_run == "serial" else {
                       "dual": "two streams, no partition; every graph holds the smid witness",
                       "fixed": f"two streams under a fixed partition: the VLM's graphs captured for {args.vlm_tpcs} TPCs "
                                f"(the lowest), the Expert's for the others; every graph holds the smid witness",
                       "return": f"two streams: the VLM's graphs captured for {args.vlm_tpcs} TPCs (the lowest), the "
                                 "Expert's for the others; a sub-block launched after the Expert's completion ran on all "
                                 "TPCs; every graph holds the smid witness",
                       "select": "a plan's replay: a serial sub-block's period on one stream and all TPCs, a co-run "
                                 "sub-block's on two streams under its own partition (the VLM's graphs captured for its "
                                 "TPCs, the lowest, the Expert's for the others); every graph holds the smid witness",
                       "online": "the online scheduler's replay: every sub-block's graphs under each quota of "
                                 "--online-quotas beside the unmasked ones; a period runs the edge the policy chose — "
                                 "the VLM's graphs of its quota on the lowest TPCs, the Expert job's on the others — or "
                                 "the Expert job alone; every graph holds the smid witness"}[args.co_run]),
    }
    report(args.out, environment, replay.blocks, summary)


if __name__ == "__main__":
    main()
