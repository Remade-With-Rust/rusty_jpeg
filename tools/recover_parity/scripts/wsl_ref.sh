#!/bin/sh
# libjpeg-turbo reference + parity harness, all inside WSL's own filesystem (9p is too
# slow for ~2,000 PNM writes). Copies the sets to /tmp/rjrec, runs djpeg on each file
# (exit status + warnings into lj-<set>.tsv), runs the musl build of recover_parity
# with the djpeg outputs as its PNM directory, copies the TSVs back, removes /tmp/rjrec.
set -e
W=/mnt/f/cargo-targets/rj-recover-corpus
T=/var/tmp/rjrec
BIN=$1   # path of the musl recover_parity binary (under /mnt/f)
rm -rf $T; mkdir -p $T
cp -r $W/material-damaged $W/grid-damaged $W/material-sources $T/
cp "$BIN" $T/recover_parity; chmod +x $T/recover_parity
mkdir -p $T/lj-src
for f in $T/material-sources/*.jpg; do djpeg -pnm -outfile "$T/lj-src/$(basename "$f" .jpg).pnm" "$f" 2>/dev/null || true; done
for set in mat grid; do
  case $set in mat) dir=material-damaged;; grid) dir=grid-damaged;; esac
  mkdir -p $T/lj-$set; : > $T/lj-$set.tsv
  for f in $T/$dir/*.jpg; do
    s=$(basename "$f" .jpg)
    # -verbose x3: trace level 3, the level at which libjpeg prints EVERY warning
    # (below it, only the first one of a decode is printed).
    err=$(djpeg -verbose -verbose -verbose -pnm -outfile "$T/lj-$set/$s.pnm" "$f" 2>&1 >/dev/null) && rc=0 || rc=$?
    err=$(printf '%s' "$err" | grep -E "Corrupt JPEG|Premature end|Invalid SOS|Unsupported|Bogus|Not a JPEG|Improper|Invalid |Bad |Wrong|Empty" || true)
    [ $rc -eq 1 ] && rm -f "$T/lj-$set/$s.pnm"
    printf '%s\t%s\t%s\n' "$s" "$rc" "$(printf '%s' "$err" | tr '\n' '|')" >> $T/lj-$set.tsv
  done
  cp $W/list-$set-linux.tsv $T/list-$set.tsv
  $T/recover_parity $T/list-$set.tsv $T/lj-$set $T/lj-src > $T/par-$set.tsv
  cp $T/lj-$set.tsv $T/par-$set.tsv $W/
  rm -rf $T/lj-$set
done
rm -rf $T
echo wsl-ref-done
