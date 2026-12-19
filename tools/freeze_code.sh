#!/usr/bin/env bash
# The frozen copy of the code a batch runs on: <batch>/code/, with MANIFEST.md5 of that copy.
#   A batch's first start copies the files it names. A restart copies nothing and only verifies the copy against
#   its manifest, so the windows a restart adds run on the code of the windows that passed before it, whatever
#   the live tree is by then; a copy that is not as its manifest says stops the restart. Another version of the
#   code is another batch.
# (Until 2026-12-11 a driver copied the live tree at every start, so a restart ran its new windows on the code
# of that moment beside the windows that had passed on an earlier one.)
#
# Usage: freeze_code.sh <batch folder> <file>...
#   A file is named by its path from the tree's root and lands under the same path in code/; "name=path" lands
#   as code/name (a batch's own scripts). Globs are read from the tree's root. What a batch reads beside these
#   files — third_party/, which its driver links into code/, the checkpoint — is not frozen.
#   On a restart every line of MANIFEST.md5 has to hold, and every file named now has to be in the manifest.
#   The manifests of the batches before this helper named the modules of pi05/ without their folder; such a
#   line is looked up in code/ and then in code/pi05/.
# Prints "frozen" (copied now) or "verified" (a restart). Exit 1 when it refuses, with the reason.
set -uo pipefail

[ $# -ge 2 ] || { echo "usage: $0 <batch folder> <file>..." >&2; exit 64; }
BATCH=$1; shift
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case $BATCH in /*) CODE=$BATCH/code ;; *) CODE=$ROOT/$BATCH/code ;; esac

refuse() { echo "freeze_code: $*" >&2; exit 1; }

# The files named now: dests in code/, srcs in the tree.
dests=() srcs=()
for item in "$@"; do
  n=0
  while IFS= read -r path; do
    [ -n "$path" ] || continue
    case $item in
      *=*) [ "$n" -eq 0 ] || refuse "several files for one name: $item"; dest=${item%%=*} ;;
      *) dest=${path#$ROOT/} ;;
    esac
    dests+=("$dest"); srcs+=("$path"); n=$((n + 1))
  done < <(compgen -G "$ROOT/${item#*=}")
  [ "$n" -gt 0 ] || refuse "no file ${item#*=} in the tree"
done
MANIFEST=$CODE/MANIFEST.md5

if [ -e "$MANIFEST" ]; then
  # A restart: nothing is copied. The copy of the first start is checked, and so is that the driver still names
  # the files that copy was made of.
  for dest in "${dests[@]}"; do
    grep -q -E "  (${dest}|${dest##*/})\$" "$MANIFEST" || refuse "$dest is not in the frozen copy of $BATCH: the driver names other files now — another version of the code is another batch"
  done
  bad=0
  while read -r hash name; do
    [ -n "$name" ] || continue
    [ -e "$CODE/$name" ] || name=pi05/$name
    printf '%s  %s\n' "$hash" "$name" | (cd "$CODE" && md5sum --quiet -c - >/dev/null 2>&1) ||
      { echo "freeze_code: $name is not as the first start of $BATCH froze it (md5 $hash in MANIFEST.md5) — not running on it; another version of the code is another batch" >&2; bad=1; }
  done < "$MANIFEST"
  [ "$bad" -eq 0 ] || exit 1
  echo "verified at $(date '+%F %T'): the frozen copy of the first start in $BATCH/code, $(grep -c . "$MANIFEST") files against MANIFEST.md5"
  exit 0
fi

# The first start: nothing regular may be in code/ yet — a copy without a manifest is not mixed with.
[ -z "$(find "$CODE" -type f -print -quit 2>/dev/null)" ] || refuse "$BATCH/code holds files without MANIFEST.md5: not freezing over them"
for i in "${!srcs[@]}"; do
  mkdir -p "$CODE/$(dirname "${dests[$i]}")" && cp -p "${srcs[$i]}" "$CODE/${dests[$i]}" || refuse "could not copy ${srcs[$i]}"
done
(cd "$CODE" && md5sum "${dests[@]}" > MANIFEST.md5) || refuse "could not write MANIFEST.md5"
echo "frozen at $(date '+%F %T'): ${#dests[@]} files in $BATCH/code, MANIFEST.md5 md5 $(md5sum < "$MANIFEST" | cut -d' ' -f1)"
