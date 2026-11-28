#!/bin/bash
# Fuzz the branch in WSL (cargo-fuzz + ASan; the Windows toolchain cannot link sancov).
# Copies the crate to WSL's own filesystem (cargo over 9p hangs), seeds the decode
# corpora with the small damaged Freehold files, runs each target, removes the copy.
set -e
src=/mnt/f/coding/rusty_jpeg_work/wt-recover
T=/var/tmp/rjfuzz
rm -rf $T; mkdir -p $T/crate
cd $src && tar cf - Cargo.toml Cargo.lock src fuzz examples README.md CHANGES.md LICENSE-MIT LICENSE-APACHE NOTICE.md | (cd $T/crate && tar xf -)
for t in decode decode_planar; do
  mkdir -p $T/corp/$t
  cp $T/crate/fuzz/corpus/$t/* $T/corp/$t/ 2>/dev/null || true
  cp /mnt/f/cargo-targets/rj-recover-fuzzcorp/decode/* $T/corp/$t/
done
mkdir -p $T/corp/decode_modes $T/corp/roundtrip
cd $T/crate/fuzz
export CARGO_TARGET_DIR=$T/target
for spec in decode:300 decode_planar:120 decode_modes:90; do
  t=${spec%%:*}; s=${spec##*:}
  cargo +nightly fuzz run $t $T/corp/$t -- -max_total_time=$s -rss_limit_mb=4096 > $T/$t.log 2>&1 && rc=0 || rc=$?
  echo "$t rc=$rc $(grep -E '^Done|DONE' $T/$t.log | tail -1)"
  grep -E "panicked|ERROR|SUMMARY" $T/$t.log | head -5 || true
  cp $T/$t.log /mnt/f/cargo-targets/rj-recover-fuzzcorp/wsl-$t.log
done
rm -rf $T
echo fuzz-done
