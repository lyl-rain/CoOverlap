#!/usr/bin/env bash
# The board mutex of this account, for tools/run_locked.sh and tools/hold_board.sh to source after ROOT is set.
# The directory results/env/run_locked.mutex is what the other scripts look at; the holder's pid is the file in
# it. A lock window must not overlap with another window or an untimed GPU run of this account: whichever ended
# first would put the board's own clock limits back under the other's measurement.
#   board_mutex_take <wait limit, s>   0: this process holds the board; 76: another window still holds it by then
#   board_mutex_release                gives back what this process holds
# Every look at the mutex — taking it, reading its holder, clearing the mutex of a window that died — runs under
# a flock on results/env/run_locked.guard, and only for that moment. So two waiters that find a stale mutex
# cannot both clear it: one clears it and takes it, and the other looks only after that and finds a live holder.
# (Until 2026-12-11 each waiter cleared a stale mutex on its own, and the later one removed what the earlier one
# had taken a moment before: two windows on the board at once.)

BOARD_MUTEX=${BOARD_MUTEX:-$ROOT/results/env/run_locked.mutex}
BOARD_MUTEX_GUARD=${BOARD_MUTEX_GUARD:-$ROOT/results/env/run_locked.guard}

under_guard() { { flock -x 9 && "$@"; } 9>>"$BOARD_MUTEX_GUARD"; }

take_now() { mkdir "$BOARD_MUTEX" 2>/dev/null && echo $$ > "$BOARD_MUTEX/pid"; }

live_holder() {  # prints the pid of the window that holds the board, nothing when there is none
  local holder
  holder=$(cat "$BOARD_MUTEX/pid" 2>/dev/null || true)
  [ -n "$holder" ] && kill -0 "$holder" 2>/dev/null && echo "$holder"
}

clear_dead() {  # a mutex without a live holder
  [ -z "$(live_holder)" ] && { rm -f "$BOARD_MUTEX/pid"; rmdir "$BOARD_MUTEX" 2>/dev/null; }
}

board_mutex_take() {  # <wait limit, s>
  local limit=$1 waited=0 holder again=""
  # Without the guard a wait could never end, so a guard that cannot be taken ends here.
  under_guard true || {
    echo "${0##*/}: the guard of the board's mutex cannot be taken ($BOARD_MUTEX_GUARD, $(command -v flock >/dev/null || echo "no flock on this machine")); not running" >&2
    return 74
  }
  until under_guard take_now; do
    holder=$(under_guard live_holder)
    if [ -z "$holder" ]; then
      # No live holder. Seen twice, three seconds apart, the window died without releasing the mutex; seen once,
      # it may be a window that has just created the directory and is about to write its pid.
      [ -n "$again" ] && under_guard clear_dead
      again=1
    else
      again=""
      if [ "$waited" -ge "$limit" ]; then
        echo "${0##*/}: window $holder still holds the board after ${waited} s; not running" >&2
        return 76
      fi
    fi
    sleep 3; waited=$((waited + 3))
  done
}

release_own() {  # only what this process holds
  [ "$(cat "$BOARD_MUTEX/pid" 2>/dev/null)" = "$$" ] && { rm -f "$BOARD_MUTEX/pid"; rmdir "$BOARD_MUTEX" 2>/dev/null; }
}
board_mutex_release() { under_guard release_own; }
