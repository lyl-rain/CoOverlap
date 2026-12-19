#!/usr/bin/env python3
"""The online decision between two periods — Step 6.2's four policies over Codex's offline scheduler.

The scheduler is results/20261215-budget-policy (schedule.py, decisions.py): its state is the prefix i of a refresh —
0 before SigLIP, 1 + n once SigLIP and n PaliGemma layers are confirmed done, 19 at the end — and an edge (i, j, q)
is one period's work: the sub-blocks blocks[i:j] beside the Expert job, the VLM on the lowest q TPCs and the Expert
job on the others (q = 8: the serial period, the Expert job on all TPCs first, then the sub-blocks). An edge is
admitted at a delay d — the time lost beyond the modelled release overhead of this period, the period's deadline
unchanged — when both gates hold:

    E + d + m_E <= D            the Expert job done by its deadline (D = P)
    J + d + δ     <= P          the period — the later of the two sides, the host's notification included — within P

with E, J the edge's times as the frozen table has them (the five fits' maximum) and δ the period's margin (3 ms).
Codex compiles the tables offline (decisions.compile_table) and the host looks one row up between two periods.

For tables marked best_publish_suffix, Full consults the budget-specific optimum
on every dispatch. Rank feasible suffixes by fewest ticks, earliest publication,
then largest minimum slack. Unmarked tables keep the original behavior.

The four policies (the user's Step 6.2), all starting from one original plan — SigLIP+2 | 6 | 6 | 4, the VLM on 2
TPCs throughout — and keeping it while it is admitted (the user's rule of 2026-12-16: the budget decides, the plan is
left alone while it passes the gates):

  fixed   the original plan's edge from this prefix, whatever d (origin plan-over when it is not admitted)
  quota   the original edge while admitted; else an edge of the original plan's layer boundaries at another quota;
          no pause — when nothing is admitted, a forced fallback (below)
  layers  the original edge while admitted; else any edge of the menu (layers and quota); no pause — forced fallback
  full    the original edge while admitted; else the table's answer: RUN an edge, DEFER_ONE_TICK (the Expert job
          alone this period, the refresh kept, a fresh decision next period), NO_REFRESH_PATH (no complete refresh
          is possible from this prefix even on time: the refresh is abandoned, nothing published),
          EXPERT_AT_RISK (not even the Expert job alone fits: no new VLM work, the system's degrade policy)

A decision carries its origin: plan (the original edge, admitted), plan-over (the original edge run although it is
not — only `fixed`), replan (an edge the table admitted), forced (no edge admitted and the policy cannot pause:
the edge that needs the least relaxation of the budget, max(E + d + m_E - D, J + d + δ - P, 0), ties to fewer layers
and then to the quota nearest the plan's 2), or the pause's own name.

The opportunistic append of Step 6.3 (R2, R3; Codex's bonus): after both sides of a period are done, full-GPU
sub-blocks are appended while the period's time allows — R2 whenever they fit, R3 only when they make the rest of
the refresh one period shorter. The tails are the serial edges' full-GPU times (timing.csv's max_tail).

Step 6.4 (the user's "验证动态 TPC 配额调整的独立价值" of 2026-12-17): a time loss in the later, pure-PaliGemma periods
of a refresh, where the Expert job at 6 TPCs no longer fits beside any layer but does at 7. Two policies over two
tables of one file, each the original edge while it is admitted and then its own table's answer (a pause included),
differing only in the edges the table may launch:
  fixedq  (the user's B)    the edges at the original plan's co-run quota and the serial ones: fewer layers beside
                            the job at 2/6, a serial period (the job alone on all TPCs, then the layers), or a pause
  dynq    (the user's Full)  those and the quota-1 edges (the VLM on 1 TPC, the job on 7)
Both capture the same graphs (--online-quotas 1,2): fixedq has quota 1's graphs and launches none of them.

Standard library only: this runs on the board's host thread between a period's release and its launch, and on the
Mac in tests/test_online_policy.py. The table file is written by results/20261216-step62-online/on_tables.py.
"""
import json
import math
import pathlib

EPS = 1e-9
END = 19
POLICIES = ("fixed", "quota", "layers", "full", "fixedq", "dynq")
ORIGINS = ("plan", "plan-over", "replan", "forced")
PAUSES = ("DEFER_ONE_TICK", "NO_REFRESH_PATH", "EXPERT_AT_RISK")
APPENDS = ("none", "R2", "R3")
TABLE_OF = {"quota": "quota", "layers": "menu", "full": "menu", "fixedq": "fixedq", "dynq": "dynq"}   # what is looked up
PAUSING = ("full", "fixedq", "dynq")        # take the table's pause when nothing is admitted; the others launch a forced edge
APPENDABLE = ("layers", "full", "fixedq", "dynq")   # an appended layer leaves the plan's prefixes: a table from every one


class Edge:
    __slots__ = ("id", "i", "j", "q", "expert", "joint", "publish", "tail", "known")

    def __init__(self, row):
        self.id, self.i, self.j, self.q = row["id"], int(row["i"]), int(row["j"]), int(row["q"])
        self.expert, self.joint, self.publish, self.tail = (float(row[k]) for k in ("expert", "joint", "publish", "tail"))
        self.known = bool(row["known"])

    @property
    def label(self):
        return self.id.split("/")[1]           # SigLIP, SigLIP+n or n

    @property
    def layers(self):
        return self.j - self.i - (1 if self.i == 0 else 0)   # PaliGemma layers; SigLIP when i is 0

    def as_json(self):
        return {k: getattr(self, k) for k in self.__slots__}


class Policy:
    """The frozen tables of one budget and the policies over them."""

    def __init__(self, source):
        table = json.loads(pathlib.Path(source).read_text()) if not isinstance(source, dict) else source
        self.table = table
        self.best_publish_suffix = table.get("dispatch_rule") == "best_publish_suffix"
        if self.best_publish_suffix and table.get("objective") != "publish":
            raise ValueError("best_publish_suffix requires a publish table")
        self.period = float(table["period_ms"])
        self.margin = float(table["margin_ms"])
        self.deadline = float(table["deadline_ms"])
        self.expert_margin = float(table["expert_margin_ms"])
        self.edges = {row["id"]: Edge(row) for row in table["edges"]}
        self.plan = {int(prefix): edge for prefix, edge in table["plan"].items()}       # prefix -> the original edge
        self.plan_quotas = {self.edges[edge].q for edge in table["plan"].values()}
        self.tables = {name: {int(prefix): rows for prefix, rows in one.items()} for name, one in table["tables"].items()}
        self.allowed = {name: [self.edges[edge] for edge in edges] for name, edges in table["allowed"].items()}
        self.from_prefix = {name: {} for name in self.allowed}
        for name, edges in self.allowed.items():
            for edge in edges:
                self.from_prefix[name].setdefault(edge.i, []).append(edge)
        self.append_rules = table.get("append", {})
        self.menu = [int(q) for q in table.get("menu_quotas", [])]

    @property
    def policies(self):
        """The policies that run on this file: `fixed`, and each whose table the file carries."""
        return tuple(name for name in POLICIES if name == "fixed" or TABLE_OF[name] in self.tables)

    # ---- the gates -----------------------------------------------------------------------------------------

    def slack(self, edge, delay):
        """The smaller headroom of the edge's two gates at a delay; 0 or more is admitted."""
        return min(self.period - self.margin - edge.joint, self.deadline - self.expert_margin - edge.expert) - delay

    def admitted(self, edge, delay):
        return edge is not None and self.slack(edge, delay) >= -EPS

    def relaxation(self, edge, delay):
        """How much budget the edge would need beyond D and P at this delay: 0 when admitted."""
        return max(0.0, edge.expert + delay + self.expert_margin - self.deadline,
                   edge.joint + delay + self.margin - self.period)

    # ---- the decision --------------------------------------------------------------------------------------

    def lookup(self, name, prefix, delay):
        """The table's first row whose delay reaches: (status, the first edge, the path's edges). A row is
        [extra_up_to_ms, status, the first edge's id, the path's ids] (Codex's decisions.write, with the path kept)."""
        if prefix == END:
            return "COMPLETE", None, []
        for limit, status, _first, path in self.tables[name][prefix]:
            if delay <= limit + EPS:
                edges = [self.edges[e] for e in path]
                return status, (edges[0] if edges else None), edges
        raise ValueError(f"the {name} table has no row for prefix {prefix} at delay {delay}")

    def forced(self, name, prefix, delay):
        """The edge of the policy's set that needs the least relaxation of the budget (ties: fewer layers, the quota
        nearest the plan's, the lower quota); None when the set has no edge from this prefix."""
        plan_q = min(self.plan_quotas)
        best = None
        for edge in self.from_prefix[name].get(prefix, []):
            key = (round(self.relaxation(edge, delay), 9), edge.layers, abs(edge.q - plan_q), edge.q)
            if best is None or key < best[0]:
                best = (key, edge)
        return best[1] if best else None

    def decide(self, name, prefix, delay):
        """-> {status, edge, origin, delay, expert_over, joint_over, table_status}: the period's work from `prefix`
        at `delay`. The edge is None for a pause; expert_over / joint_over are what the chosen edge runs past its
        gate at this delay (0 when within)."""
        if name not in POLICIES or not 0 <= prefix <= END:
            raise ValueError(f"unknown policy {name!r} or prefix {prefix}")
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("invalid excess time")
        if prefix == END:
            return {"status": "COMPLETE", "edge": None, "origin": "COMPLETE", "delay": delay,
                    "expert_over": 0.0, "joint_over": 0.0, "table_status": "COMPLETE"}
        table = TABLE_OF.get(name)
        if table is not None and table not in self.tables:
            raise ValueError(f"the {name} policy does not run on these tables: the file has no {table} table")
        original = self.plan.get(prefix)
        if name in ("fixed", "quota") and original is None:
            # the fixed plan never leaves its own prefixes, and the quota policy keeps its layer boundaries
            raise ValueError(f"the {name} policy has no original edge from prefix {prefix}")
        optimize = name == "full" and self.best_publish_suffix
        if original is not None and not optimize:
            edge = self.edges[original]
            if self.admitted(edge, delay):
                return self._run(edge, "plan", delay, None)
            if name == "fixed":
                return self._run(edge, "plan-over", delay, None)
        status, edge, _ = self.lookup(table, prefix, delay)
        if status == "RUN":
            if optimize:
                if not self.admitted(edge, delay):
                    raise ValueError("table selected an inadmissible edge")
                if edge.id == original:
                    return self._run(edge, "plan", delay, status)
            return self._run(edge, "replan", delay, status)
        if name not in PAUSING:
            forced = self.forced(table, prefix, delay)
            if forced is None:  # nothing launches from this prefix: the pause is not the policy's to choose, it is all there is
                return {"status": status, "edge": None, "origin": status, "delay": delay,
                        "expert_over": 0.0, "joint_over": 0.0, "table_status": status}
            return self._run(forced, "forced", delay, status)
        return {"status": status, "edge": None, "origin": status, "delay": delay,
                "expert_over": 0.0, "joint_over": 0.0, "table_status": status}

    def _run(self, edge, origin, delay, table_status):
        return {"status": "RUN", "edge": edge, "origin": origin, "delay": delay,
                "expert_over": max(0.0, edge.expert + delay + self.expert_margin - self.deadline),
                "joint_over": max(0.0, edge.joint + delay + self.margin - self.period),
                "table_status": table_status}

    # ---- the Expert job alone (a pause) ----------------------------------------------------------------------

    def solo(self, prefix):
        """The Expert job's time alone on all TPCs as the table has it for this prefix (a serial edge's E)."""
        for edge in self.edges.values():
            if edge.i == prefix and edge.q == 8:
                return edge.expert
        return None

    # ---- the opportunistic append (Step 6.3) -----------------------------------------------------------------

    def append(self, mode, prefix, elapsed, overhead):
        """How many full-GPU layers to append after both sides of a period are done — the sub-blocks are the single
        layers blocks[prefix:prefix + n]; 0 when none. R2: as many as fit. R3: the first of the counts that make the
        rest of the refresh shorter — in the table's bonus order — whose tail fits (Codex's bonus among those that
        fit). `elapsed`: the period's time used at the decision; `overhead`: what the decision, the launch and the
        notification still take (h). The rules are the table's: {"R2": {prefix: [[n, tail_ms], ...]},
        "R3": {prefix: [[n, tail_ms], ...] in bonus order}}."""
        if mode not in APPENDS:
            raise ValueError(f"unknown append mode {mode!r}")
        if mode == "none" or prefix < 1 or prefix >= END:
            return 0
        if not (math.isfinite(overhead) and overhead >= 0 and math.isfinite(elapsed) and elapsed >= 0):
            raise ValueError("invalid append timing")
        rules = self.append_rules.get(mode, {}).get(str(prefix), [])
        if mode == "R3":
            for count, tail in rules:          # bonus order: the first that fits is bonus()'s choice
                if elapsed + overhead + float(tail) + self.margin <= self.period + EPS:
                    return int(count)
            return 0
        best = 0
        for count, tail in rules:
            if elapsed + overhead + float(tail) + self.margin <= self.period + EPS:
                best = max(best, int(count))
        return best
