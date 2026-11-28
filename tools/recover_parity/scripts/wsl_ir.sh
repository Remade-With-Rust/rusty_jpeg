#!/bin/bash
# Deterministic instruction counts (callgrind Ir) for the speed gate: decode_bench built
# from 0.5.0 and from this branch, same toolchain, rusty_alloc in both, single-threaded
# RGB decode of each file. Copies the trees to WSL's own filesystem (cargo over 9p hangs).
# Usage: wsl_ir.sh <reps> <file>...
set -e
REPS=$1; shift
T=/var/tmp/rjir
rm -rf $T; mkdir -p $T
for arm in base:/mnt/f/coding/rusty_jpeg_work/wt-recover-base new:/mnt/f/coding/rusty_jpeg_work/wt-recover; do
  name=${arm%%:*}; src=${arm#*:}
  mkdir -p $T/$name
  (cd $src && tar cf - Cargo.toml Cargo.lock src examples README.md CHANGES.md LICENSE-MIT LICENSE-APACHE NOTICE.md) | (cd $T/$name && tar xf -)
  (cd $T/$name && CARGO_TARGET_DIR=$T/target-$name cargo build --release --offline --example decode_bench -q)
done
for f in "$@"; do
  cp "$f" $T/in.jpg
  for name in base new; do
    valgrind --tool=callgrind --callgrind-out-file=$T/cg.$name.out $T/target-$name/release/examples/decode_bench $T/in.jpg $REPS rgb st > /dev/null 2> $T/vg.$name.txt
    ir=$(grep -E "Collected" $T/vg.$name.txt | awk '{print $NF}')
    echo "$(basename "$f") $name Ir=$ir"
  done
  callgrind_annotate $T/cg.base.out 2>/dev/null | sed -n 20,60p > /mnt/f/cargo-targets/rj-recover-corpus/ir-base-$(basename "$f").txt || true
  callgrind_annotate $T/cg.new.out 2>/dev/null | sed -n 20,60p > /mnt/f/cargo-targets/rj-recover-corpus/ir-new-$(basename "$f").txt || true
done
rm -rf $T
