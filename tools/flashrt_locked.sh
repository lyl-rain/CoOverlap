#!/usr/bin/env bash
# FlashRT timed on the board with locked clocks. Every variant gets its own short lock window:
# tools/run_locked.sh pins the clocks, runs it, and puts the board's own limits back before the
# next one starts.
# Usage: nohup flashrt_locked.sh <out dir> <label:bench options> ... &
#   e.g. flashrt_locked.sh results/20261209-flashrt-locked "graph:--stages" "nograph:--no-graph --stages"
set -u
cd "$(dirname "$0")/.."
OUT=$1; shift
mkdir -p "$OUT"

for spec in "$@"; do
  label=${spec%%:*}; opts=${spec#*:}
  echo "before $label: $(date '+%F %T'), GPU at $(cat /sys/class/devfreq/17000000.gpu/cur_freq) Hz"
  # shellcheck disable=SC2086
  tools/run_locked.sh "$OUT/$label.log" tools/flashrt_ref.sh bench --out "$OUT/$label" $opts
  echo "$label: exit $? at $(date '+%F %T')"
done
echo "===== finished $(date '+%F %T') ====="

for f in "$OUT"/*/summary_bench.json; do
  [ -f "$f" ] || continue
  python3 - "$f" <<'EOF'
import json, sys, statistics, pathlib
f = pathlib.Path(sys.argv[1]); s = json.loads(f.read_text())
name = f.parent.name
if "bench" in s:
    b = s["bench"]
    print(f"{name}: median {b['wall_ms']['median']:.1f} ms, p5-p95 [{b['wall_ms']['p5']:.1f}, {b['wall_ms']['p95']:.1f}], "
          f"n={b['wall_ms']['n']} (FlashRT's own counter: median {b['flashrt_ms']['median']:.1f} ms)")
    for stage, st in s.get("stages_ms", {}).items():
        print(f"    {stage}: median {st['median']:.1f} ms")
else:
    print(f"{name}: no bench block ({sorted(s)})")
EOF
done
