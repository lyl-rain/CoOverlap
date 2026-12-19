#!/usr/bin/env bash
# Runs an untimed command on the GPU while holding run_locked.sh's mutex (results/env/run_locked.mutex).
# The board is shared with other sessions of this account: a lock window that started beside an untimed GPU run
# would be timed against its load. For checks and smoke runs; timed runs go through tools/run_locked.sh, which takes
# the same mutex itself. A second window waits for this one as for any other, up to its COOVERLAP_LOCK_WAIT.
#
# Usage: hold_board.sh <command...>
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$ROOT/tools/board_mutex.sh"

board_mutex_take "${COOVERLAP_LOCK_WAIT:-1800}" || exit $?

release_board() {
  board_mutex_release
  trap - EXIT
}
trap 'release_board' EXIT

"$@" < /dev/null
