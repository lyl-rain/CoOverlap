#!/bin/sh
# sudo's askpass helper for a board whose account has no passwordless whitelist (the Orin NX, 2026-12-10).
# With COOVERLAP_SUDO="sudo -A" and SUDO_ASKPASS=<this file>, sudo takes the password from here. The
# password is the one the user gave for that run: it arrives in COOVERLAP_SUDO_PASS through the
# environment of the launching ssh command, lives in the memory of the run's processes only, and is
# written nowhere (not into a file, a log or the process list).
printf '%s\n' "$COOVERLAP_SUDO_PASS"
