#!/usr/bin/env bash
# Clock control for CoOverlap measurements on the Orin. Runs as lyl without any password: it only
# writes the sysfs nodes in lyl's passwordless sudo whitelist (tee on the cpufreq/devfreq min and
# max frequency files). An account without such a whitelist (the Orin NX, 2026-12-10) names another
# way to root in COOVERLAP_SUDO, e.g. "sudo -A" with SUDO_ASKPASS=env/askpass.sh.
#
# Usage: clocks.sh status | lock | restore
#
# `lock` pins the CPU clusters, the GPU and the memory controller to their top frequency by setting
# min = max. The board's own limits are stored once in $PRISTINE and every restore reads that copy,
# so a crashed run that left the board locked can never overwrite the saved "before" state.
#
# Two kinds of board. JetPack 7 (the AGX Orin): the nodes below are written directly. JetPack 6 (the Orin
# NX, 2026-12-10): the memory controller has no devfreq node there, and nvpmodel caps the CPUs below
# cpuinfo_max_freq, so the board's own jetson_clocks does the pinning and reads back the limits it stored.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PRISTINE=${COOVERLAP_PRISTINE:-$ROOT/results/env/clock-limits.pristine.conf}
SUDO=${COOVERLAP_SUDO:-sudo -n}
JETSON_CLOCKS=/usr/bin/jetson_clocks
CPUFREQ=/sys/devices/system/cpu/cpufreq
GPU=/sys/class/devfreq/17000000.gpu
BWM=/sys/class/devfreq/bwmgr
UNPINNED="$CPUFREQ/policy*/scaling_min_freq $CPUFREQ/policy*/scaling_max_freq $GPU/min_freq $GPU/max_freq"
NODES="$UNPINNED $BWM/min_freq $BWM/max_freq"

on_jetpack6() { [ ! -e "$BWM" ]; }

# set_node <sysfs frequency-limit node> <Hz or kHz as the node expects>
set_node() { echo "$2" | $SUDO /usr/bin/tee "$1" > /dev/null; }

save_pristine() {
  [ -s "$PRISTINE" ] && return
  # Only an unlocked board may become the reference: a pinned CPU or GPU range means someone is locked.
  local n
  for n in $UNPINNED; do
    if [ "$(cat "${n%/*}/min_freq" 2>/dev/null || cat "${n%/*}/scaling_min_freq")" = "$(cat "${n%/*}/max_freq" 2>/dev/null || cat "${n%/*}/scaling_max_freq")" ]; then
      echo "clocks: refusing to save pristine limits: $(dirname "$n") is already pinned" >&2
      return 1
    fi
  done
  mkdir -p "$(dirname "$PRISTINE")"
  if on_jetpack6; then
    $SUDO "$JETSON_CLOCKS" --store "$PRISTINE"  # in its own format; jetson_clocks --restore reads it
  else
    for n in $NODES; do echo "$n=$(cat "$n")"; done > "$PRISTINE"
  fi
  echo "clocks: saved the board's own limits to $PRISTINE"
}

status() {
  echo "clocks: power mode $(nvpmodel -q | sed -n 's/^NV Power Mode: //p')"
  local p d z temps=""
  for p in $CPUFREQ/policy*; do
    echo "clocks: $(basename "$p") cpus=$(tr -d ' ' < "$p/related_cpus") cur_khz=$(cat "$p/scaling_cur_freq") min_khz=$(cat "$p/scaling_min_freq") max_khz=$(cat "$p/scaling_max_freq") governor=$(cat "$p/scaling_governor")"
  done
  for d in $GPU $BWM; do
    [ -e "$d" ] || continue
    echo "clocks: $(cat "$d/name") cur_hz=$(cat "$d/cur_freq") min_hz=$(cat "$d/min_freq") max_hz=$(cat "$d/max_freq") governor=$(cat "$d/governor")"
  done
  for z in /sys/class/thermal/thermal_zone*; do
    temps+="$(cat "$z/type")=$(($(cat "$z/temp" 2>/dev/null || echo 0) / 1000))C "
  done
  echo "clocks: temps $temps"
  echo "clocks: $($SUDO /usr/bin/jetson_clocks --show 2>/dev/null | grep -E '^(Active GPU TPCs|EMC|NV Power Mode)' | tr -s ' ' | tr '\n' ';')"
}

lock() {
  save_pristine
  echo "--- clocks: pinning CPU clusters, GPU and memory controller to their top frequency ---"
  if on_jetpack6; then
    $SUDO "$JETSON_CLOCKS"  # to the top of what the power mode allows; it also closes the CPU idle states
    status
    return
  fi
  local p d top
  for p in $CPUFREQ/policy*; do
    top=$(cat "$p/cpuinfo_max_freq")
    set_node "$p/scaling_min_freq" "$top"
    set_node "$p/scaling_max_freq" "$top"
  done
  for d in $GPU $BWM; do
    top=$(tr ' ' '\n' < "$d/available_frequencies" | sed '/^$/d' | sort -n | tail -1)
    set_node "$d/min_freq" "$top"
    set_node "$d/max_freq" "$top"
  done
  status
}

restore() {
  echo "--- clocks: restoring the board's own limits ---"
  if [ -s "$PRISTINE" ]; then
    if on_jetpack6; then
      $SUDO "$JETSON_CLOCKS" --restore "$PRISTINE"
    else
      local node value
      while IFS='=' read -r node value; do
        [ -n "$node" ] && set_node "$node" "$value"
      done < "$PRISTINE"
    fi
  else
    echo "clocks: no pristine limits at $PRISTINE; nothing restored"
  fi
  status
}

case "${1:-status}" in
  status) status ;;
  lock) lock ;;
  restore) restore ;;
  *) echo "usage: $0 status|lock|restore" >&2; exit 64 ;;
esac
