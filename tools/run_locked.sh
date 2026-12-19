#!/usr/bin/env bash
# Locks CPU/GPU/memory-controller clocks, runs a command, and always restores the board's own limits.
# The board is shared, so the lock only lives as long as this one command.
#
# Usage: run_locked.sh <log file> <command...>
# Exit: the command's exit code. 75 when nothing was timed — a RelayRT job is on the board, or the board was
# not free in time — and also when the command was timed but the board's own limits could not be put back
# afterwards (the board may still be locked: see the log). When the clocks could not be locked, the command is
# not started at all, the limits are put back, and the lock's own exit code is returned.
set -uo pipefail

LOG=$1; shift
ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tools/board_mutex.sh"

# RelayRT, the user's other project on this board, changes the clocks for its own runs. Locking over a
# live one would silently change its measurements, so refuse instead (COOVERLAP_FORCE=1 overrides).
if [ "${COOVERLAP_FORCE:-0}" != 1 ] && pgrep -u "$(id -un)" -f 'python[^ ]* .*(relayrt|run_pi05)' >/dev/null; then
  echo "run_locked: a RelayRT job is running; not locking clocks (COOVERLAP_FORCE=1 overrides)" >&2
  exit 75
fi

mkdir -p "$(dirname "$LOG")"

# Two lock windows of one account must not overlap: whichever ended first would restore the limits under the
# other's measurement. A window holds the board's mutex (tools/board_mutex.sh) while it runs; a second one
# waits for it, up to COOVERLAP_LOCK_WAIT seconds (default 1800), and leaves without locking if the board is
# not free by then.
board_mutex_take "${COOVERLAP_LOCK_WAIT:-1800}" || exit $?

# The board's own limits go back on every way out of this script, a lock that failed halfway included.
# RESTORED says whether the last restore succeeded; it decides the exit code when the command's is 0.
restore() { RESTORED=0; "$ROOT/env/clocks.sh" restore >> "$LOG" 2>&1 && RESTORED=1; }

# Safety net for the shared board: if this script dies without running the trap, a detached
# watchdog still puts the board's own limits back after COOVERLAP_MAX_LOCK_SECONDS. It sits in a process
# group of its own, so that finishing a window ends its sleep as well and not only the shell around it.
setsid bash -c 'sleep "$1"; exec "$2" restore' _ "${COOVERLAP_MAX_LOCK_SECONDS:-900}" "$ROOT/env/clocks.sh" >/dev/null 2>&1 &
WATCHDOG=$!
finish() {
  local rc=$?
  kill -- "-$WATCHDOG" 2>/dev/null
  restore
  if [ "$RESTORED" != 1 ]; then
    # A window that leaves the shared board locked is not a clean one, whatever its command's exit code.
    echo "run_locked: the board's own limits were not put back after this window; the board may still be locked — see $LOG" >&2
    [ "$rc" -ne 0 ] || rc=75
  fi
  board_mutex_release
  exit "$rc"
}
trap finish EXIT

locked=0
{
  echo "# ===== CoOverlap run: $(date '+%F %T %Z') on $(hostname) ====="
  echo "# command: $*"
  "$ROOT/env/board_env.sh"
  "$ROOT/env/clocks.sh" lock || locked=$?
} >> "$LOG" 2>&1
if [ "$locked" -ne 0 ]; then
  # Nothing is timed on a board that is not locked: env/clocks.sh ends with a non-zero code when a node
  # could not be written or the pristine limits could not be saved, and until 2026-12-11 this script
  # ignored it — the command ran anyway and the window could exit 0.
  echo "# clocks: the lock failed (exit $locked); the command was not started" >> "$LOG"
  echo "run_locked: the clocks could not be locked (exit $locked); the command was not started" >&2
  exit "$locked"
fi

# Empty stdin: the command must not block on whatever this script inherited.
"$@" >> "$LOG" 2>&1 < /dev/null
rc=$?
echo "# exit code: $rc at $(date '+%F %T %Z')" >> "$LOG"
exit $rc
