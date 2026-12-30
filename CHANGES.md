# Changes since vendoring

Everything this fork does differently from upstream `jpeg-decoder` 0.3.2 and
`jpeg-encoder` 0.7.0. Keep this current — it is what makes re-syncing with
upstream possible.

## Unreleased

- **The AVX2 forward DCT rounds like the scalar one**
  ([#53](https://github.com/Remade-With-Rust/rusty_jpeg/issues/53), reported
  with the cause, a test and the fix by @maxim729467). `PW_DESCALE_P2X` was
  eight 32-bit values but is added to 16-bit lanes, so the odd columns of rows
  0 and 4 were cut off instead of rounded and often came out 1 too low. It is
  sixteen 16-bit values in libjpeg-turbo, and now here.
  - **Coded bytes change** on x86 with AVX2 and `simd` (the default). They now
    equal the scalar build's. On 7 photos at 4:2:0 and 4:4:4: quality 50-95
    0.01-0.03% larger at the same PSNR (within 0.002 dB), quality 100 0.24%
    smaller and 0.02 dB better.
  - `fdct_avx2_matches_scalar` gates the kernel. The golden test has one row
    for every build; its x86-64 row had pinned the wrong bytes as a rounding
    difference.
- **Pictures of 65529 to 65535 rows decode in builds with overflow checks.**
  A row count was multiplied in `u16`, so valid greyscale and progressive files
  of that height panicked there (`attempt to multiply with overflow`). Found by
  the `decode_planar` fuzz target. Builds without the checks were not affected.

- **Warning classes.** `Warning::class()` puts every kind in one of three
  classes, and `Decoder::is_complete()` / `has_damage()` sum up a decode:
  - `Concealed` (`is_complete()` false): some pixels are stand-ins --
    `Truncated`, `SegmentEndedEarly`, `BadHuffmanCode`, `BadArithmeticCode`,
    `RestartMarkerMismatch`, `MissingScan`.
  - `Damaged` (`has_damage()` true): every pixel decoded from coded data,
    but that data or a table it used is known damaged or substituted --
    `InvalidCoefficient`, `DefaultHuffmanTable`, `UnknownMarker`.
  - `Harmless`: irregular stream, pixels untouched -- `ExtraneousBytes`,
    `InvalidScanParameters`, `MissingEoi`.
- **`Warning::MissingEoi`**, split off `Truncated`: the data ended after
  every scan the image needs was decoded in full from real data (per
  component, every coefficient coded to full precision). A file missing only
  its `FF D9` is complete and says so; `is_truncated()` is false for it.
  Arithmetic-coded images still report `Truncated` (their decoder cannot
  tell the end of the data from coded zeros). Strict mode still refuses
  it with `Error::UnexpectedEof`. Pixels are unchanged.

- **The recovering decoder opens every damaged file of Freehold's
  migration corpora that zune-jpeg opened.** Default (non-strict) mode only;
  strict mode refuses all of them, as before, and complete well-formed
  files decode byte-identically. Each repair is a warning:
  - A sequential scan whose Ss/Se/Ah/Al are not 0/63/0/0 is decoded as if
    they were, as libjpeg-turbo does (`JWRN_NOT_SEQUENTIAL`):
    `Warning::InvalidScanParameters`. It used to be refused ("spectral
    selection is not allowed in non-progressive scan").
  - A marker segment no supported process defines (RESn, JPGn, JPG, a DHP
    or EXP after a non-hierarchical frame header, a stray TEM) is skipped
    by its declared length, as zune-jpeg does: `Warning::UnknownMarker`.
    These are damaged bytes of known markers (`FF DB` -> `FF 9B`, APP0 ->
    JPG0, SOS -> DHP). libjpeg-turbo refuses them ("Unsupported marker
    type"). A hierarchical file, which opens with DHP, is still
    `Unsupported(Hierarchical)`.
  - A stream cut right after its first scan header is the fill (uniform
    grey) with `Truncated` and `SegmentEndedEarly`, as libjpeg-turbo
    outputs it. It used to be `Error::UnexpectedEof`. The image it
    allocates is bounded by `set_max_decoding_buffer_size`, as for a stream
    with one byte of scan data; strict mode still refuses it before
    allocating anything.
  - An EOB-run symbol (0x10..=0xE0) in a sequential scan is a plain end of
    block, as in libjpeg-turbo's sequential decoder. It used to be read as a
    progressive EOB run, which skipped the following blocks: a DHT with one
    damaged symbol value turned a picture libjpeg-turbo shows intact into
    noise.
  - A scan that names a Huffman table no DHT defined (slot 0 or 1) uses the
    Annex K.3 standard table, as libjpeg-turbo does (`jpeg_std_huff_table`;
    Motion-JPEG frames rely on it): `Warning::DefaultHuffmanTable`, except
    in an AVI1 Motion-JPEG stream. A DHT marker hit by a bit flip loses its
    segment this way. It used to be refused.
  - A value the precision does not allow in the entropy-coded data (a
    magnitude category above 11 for 8-bit samples, 15 for 12-bit; a run
    past the end of the block; an EOB run in a sequential scan) is decoded
    as before, as libjpeg-turbo decodes it, and now reported:
    `Warning::InvalidCoefficient`. These were the damaged files that
    decoded `Ok` with no warning (Grid's `026-flip5`, `037-flip5`).
- **`Decoder::set_concealment(Concealment::CarryDc)`** (new, opt-in): the
  rest of a segment whose data ran out is filled flat at each component's
  last good DC instead of mid-grey. The default, `Concealment::Grey`, is
  libjpeg-turbo's fill and unchanged.
- Default-path cost: none measured. `CarryDc` is a constant of the scan
  loop (a second copy, taken only by scans that code DC first) and the
  category test sits in `receive_extend`, which only categories too wide
  for the lookup tables reach; callgrind on 1920x1200 files, 3 decodes,
  0.5.0 -> this: baseline 4:2:0 173.33M -> 172.85M Ir, progressive
  291.95M -> 289.30M, 4:4:4 with restarts 249.25M -> 248.03M.
- How it was measured, and what each class looked like, is in the PR.

- **Decoding now gives the same pixels on every CPU. On x86 the default
  output changes: it now equals the scalar build and every other platform,
  and differs from 0.4.15 by up to ±3 per sample.** Until now the SSSE3 and
  AVX2 IDCT kernels (and the NEON and wasm ones) used Q15 `mulhrs` constants
  with saturating 16-bit adds, and the YCbCr->RGB kernels used Q15 constants
  against the scalar's 20-bit ones. So an x86 machine with SSSE3 decoded
  most JPEGs differently from `platform_independent`, `no_std`, aarch64 or
  an older CPU. On a 554-file corpus (libjpeg-turbo `cjpeg` across
  subsamplings, qualities, progressive, restart and arithmetic coding; the
  repo fixtures; 246 JPEGs from the pdf.js test PDFs), 536 files decode
  differently from 0.4.15 on x86. 2.07% of output samples change: 87.9% of
  those by 1, 11.9% by 2, 0.16% by 3. The IDCT alone (luma plane) accounts
  for 1.32% of samples, all by 1; the rest is colour conversion. Scalar
  output is unchanged, so non-x86 and scalar builds decode exactly as
  before.
  - **Scalar is the reference.** Neither path matches libjpeg-turbo's ISLOW
    IDCT (3.1.0, `djpeg -dct int`), but the scalar comes closer: on luma it
    differs from ISLOW in 0.30% of samples, the old SIMD path in 1.20%. The
    scalar is stb_image's IDCT (12-bit constants); ISLOW uses 13-bit ones.
  - **How the kernels are exact.** Up to its final shifts, the scalar IDCT
    is wrapping `i32` arithmetic, i.e. linear modulo 2^32. So each 1-D output
    regroups into dot products of input pairs (`idct::simd_k`), which
    `pmaddwd`, `i32x4.dot_i16x8_s` and `vmlal` compute exactly. Their inputs
    are 16-bit, so a block takes the vector path only if every dequantized
    coefficient and every first-pass output fits `i16`. Every block of the
    corpus above did (9.97 M blocks); one that does not (16-bit tables,
    hostile data) goes to the scalar kernel whole. Colour:
    `(y << 20 + HALF + K*c) >> 20 == y + ((HALF + K*c) >> 20)`. R and B use
    16-bit `pmulhrsw` forms proven over all 256 inputs; G uses an exact
    32-bit split of `K*c`.
  - **Tests**, all exact equality: every IDCT kernel and the AVX2 pair
    against the scalar over 300k/150k blocks in eight families that straddle
    the fast-path limits, plus extremes. Every colour kernel on all 65,536
    (cb, cr) pairs. Whole images decoded at each x86 rung against the
    forced-scalar decode. The saturated-block test no longer skips SIMD
    builds. The no_std golden hash now has a single decoded value, asserted
    on every target. CI runs the NEON decode kernels (`--features
    nightly_aarch64_neon`) on the ARM runner.
  - **New knob:** `RUSTY_JPEG_DECODE_ISA=scalar|ssse3|avx2` caps the x86
    decode kernels (read once), so one binary can be checked on every rung.
  - **Speed: exactness costs up to 8%.** 3840x2400 q90 photos, median of
    12 paired rounds against 0.4.15, in a run where 0.4.15 against itself
    read 0.983-1.031: baseline 4:2:0 0.92-0.96x, 4:2:2 0.92x, 4:4:4 0.97x,
    progressive 4:2:0 1.00x and 4:4:4 0.97x, greyscale 0.95x,
    1024x640 4:2:0 0.97x. Instruction count per decode: +4.4% greyscale,
    +7.7% 4:2:0, +10.4% 4:4:4 (callgrind). Still 1.19-1.64x faster than
    zune-jpeg 0.5.15 on every layout. Recovered along the way: cheaper exact
    R/B forms in the x86 colour kernels (colour line 250.6M -> 166.0M Ir
    for six 4:4:4 decodes) and IDCT half-passes finished one at a time,
    which cut the AVX2 pair kernel's stack spills from 153 to 99
    references.

- **Data that runs out inside a scan's last MCU is reported**
  (`Warning::SegmentEndedEarly`), as libjpeg-turbo reports it ("Corrupt JPEG
  data: premature end of data segment", `JWRN_HIT_MARKER`). The scan loops
  looked for exhausted data at the start of each MCU, so a cut inside the last
  one was silent when an EOI followed and reported only `Truncated` when none
  did. Now `finish_scan` checks it too (DCT and lossless scans; arithmetic
  coding reports nothing here, in both decoders). Diagnostics only: pixels are
  unchanged, since that MCU was always finished from the zero fill. In strict
  mode such a stream is now refused (`Error::Format`) where it decoded.
  Two orders now follow libjpeg-turbo as well: `Truncated` comes before
  `RestartMarkerMismatch` when the end of the data is what stood in for the
  RST, and before `BadArithmeticCode` when the bad code was decoded from the
  zero bytes after the end. Checked against libjpeg-turbo 3.1.0 on 14,590
  streams cut near the end of every scan of 50 `cjpeg` files (baseline,
  4:2:0/4:2:2/4:4:4/grey, restart intervals, progressive, multi-scan
  sequential, lossless, arithmetic), with and without an appended EOI: the
  warning kinds and their order now agree on all but the streams where this
  decoder adds `MissingScan`, which libjpeg-turbo has no warning for.
  Regression streams: section 6 of `tests/truncated_streams.rs`.

- **12-bit, arithmetic-coded and two-component lossless JPEGs decode** (#28).
  Oracle for all of it: libjpeg-turbo 3.1.0. Fixtures it wrote, and the hashes
  of what it decodes them to, are in `tests/extended_modes.rs`
  (`tools/generate_modes_libjpeg.c`).
  - **12-bit DCT** (SOF1 and SOF2; a 12-bit SOF0 stays an error, as B.2.2
    says). `decode` returns two bytes per sample in native byte order, as it
    does for lossless images of more than 8 bits; samples are unscaled,
    `0..=4095`. IDCT, upsampling and colour conversion are libjpeg-turbo's
    12-bit arithmetic and match it sample for sample (`decoder/twelve.rs`,
    scalar). The whole frame's coefficients are kept and rendered at the end.
    `decode_planar` refuses these frames (`SamplePrecision(12)`).
  - **Arithmetic coding**, SOF9 and SOF10 at 8 and 12 bits, and DAC: a port of
    `jdarith.c` (`decode/arith.rs`). As there, running into a marker early is
    legal and reads as zero bytes, and a coefficient that overflows its band
    or 15 bits stops the segment: new `Warning::BadArithmeticCode`. SOF11
    (lossless) stays `Unsupported(ArithmeticEntropyCoding)`. A DAC in a Huffman
    file is checked and ignored; it was refused.
  - **Two-component lossless** (SOF3), the layout DNG codes CFA tiles in:
    interleaved samples. Full-size components only; every other process still
    refuses two.
  - **API:** `Decoder::decode_u16`, `Decoder::frame_header` -> `FrameHeader`
    (dimensions, components, precision, coding process, arithmetic or not,
    `bytes_per_sample`), `Warning::BadArithmeticCode`. `Decoder::info` is
    `None` for two components, which no `PixelFormat` describes.
  - **Lossless images with one scan per component decoded wrongly**, even when
    intact: each scan's plane was stored by its position in the scan, so all
    of them landed on component 0. They match libjpeg-turbo now.
  - `set_max_decoding_buffer_size` counts a 12-bit sample as two bytes, and
    also bounds the stored coefficients of 12-bit and arithmetic frames.
  - Known limit, unchanged and shared with 8-bit: in a sequential scan a
    damaged AC table's symbol `r0` (`1 <= r <= 14`) is read as a progressive
    end-of-band run; libjpeg-turbo reads it as end of block.

- **Four encoder defects, found by new property tests and Kani proofs.**
  `tests/properties.rs` and in-crate proptests check the encode -> decode
  round trip and Huffman table construction against real oracles; Kani
  harnesses (`cargo kani --lib --no-default-features`) prove `extend` /
  `get_code`, `choose_idct_size` and `far_row`. Items marked *upstream* are
  also present in `jpeg-encoder` 0.7.1 and are being sent there.
  - **Trellis + optimized tables + streaming optimize corrupted output.**
    Pass 1 trellised against the default Huffman tables, pass 2 against the
    optimized ones, so pass 2 wrote symbols with no code: a debug panic, and in
    release a file that decodes `Ok` with MAE ~75-100 instead of ~18. Trellis
    now always rates against the default AC tables (`trellis_rate_tables`).
    Local only: upstream has neither trellis nor streaming optimize.
  - *Upstream:* **`QuantizationTableType::Custom` clamps to 1..=255**, not
    2048. The DQT segment is 8-bit, so 256 was declared as 0 and 300 as 44
    while the encoder quantized with the real value.
  - *Upstream:* **`HuffmanTable::new_optimized` builds tables of any depth.**
    K.2-K.4 size the length histogram at 33 and sort sizes 1..=32; skewed
    counts (33 symbols, ~18.5M total) go deeper and indexed past `bits[33]`.
    Counts now also merge in `u64`.
  - *Upstream:* **Exact reciprocal quantizer.** The fixed 15-bit shift was off
    by one on ~1-3% of real coefficients; it now uses libjpeg-turbo's
    per-divisor shift (`16 + floor(log2 d)`), in `u32`, in the scalar, AVX2
    and NEON kernels. Output bytes change; size within ±0.05%, PSNR within
    0.003 dB on 4K photos.
  - Known limit, documented at the counting sites: per-symbol Huffman counts
    are `u32` and can overflow on 4:4:4 colour images of ~46,700x46,700 px
    and up.

- **Files that end early decode, as libjpeg-turbo decodes them** (#28 item 5;
  the follow-up on #29). A download cut short or a crashed write used to be
  refused with "unexpected end of JPEG data" -- even a file missing only its
  final `FF D9`. libjpeg-turbo's data source answers the end of the data with
  an EOI of its own (`fill_input_buffer`, jdatasrc.c), warns "Premature end of
  JPEG file", and decodes on; this decoder now does the same, by extending the
  0.4.9 recovery for a marker that arrives early (`process_restart`,
  `insufficient_data`) to the end of the data itself. Regression streams,
  built byte by byte, are in `tests/truncated_streams.rs`:
  - **Missing EOI only**: the complete image.
  - **Cut inside a baseline or extended-sequential scan**: everything decoded
    so far, the MCU the data ran out in finished from inserted zero bits, the
    rest of the scan uniform grey. With restart intervals the same: every
    restart after the cut finds the end of the data and nothing resumes.
  - **Cut between scans, or inside a marker segment after a scan**: the image
    as the scans so far give it. A component no scan delivered is mid-grey
    (also when a proper EOI ends such a stream, which was "not all components
    have data"). A segment cut in two is dropped whole; libjpeg-turbo reads
    its inserted `FF D9` as the missing bytes, which is either harmless or
    fatal, so this is the one place more is recovered than it recovers.
  - **Progressive**: every block at the precision the scans that arrived gave
    it, rendered with libjpeg-turbo's **interblock smoothing** -- a port of
    `smoothing_ok` / `decompress_smooth_data` (jdcoefct.c, the 3.x 5x5
    version) and the `coef_bits` bookkeeping behind it. That is what makes a
    half-downloaded progressive image a soft picture instead of a mosaic, and
    it is what every libjpeg-based viewer shows. Smoothing is applied only to
    a stream whose data ended early: a stream with a proper EOI decodes
    exactly as before, including one whose scans stop short of full precision
    (which libjpeg-turbo would also smooth).
  - **Lossless (SOF3)**: rows before the cut exact, the row the data ran out
    in finished from zero bits, every later row of the segment mid-grey, as
    `decode_mcus` (jdlhuff.c) does. This also replaces the 0.4.9 behaviour of
    decoding an emptied restart segment from the zero fill. Doing it needed
    the prediction to start afresh at each restart marker (H.1.1), which this
    decoder never did: **a lossless image with restart intervals decoded
    wrongly even when intact**, and now decodes as libjpeg-turbo decodes it.
    (Lossless images without restart intervals are unchanged, except those
    with a point transform: see the next item.)
  - **Lossless with a point transform (Pt > 0) decoded wrongly** even when
    intact: each sample was scaled up by 2^Pt as it was decoded, and the
    scaled value then fed the prediction of its neighbours. The prediction
    works on the unscaled samples (H.1.2.1) and the output is scaled once,
    afterwards, as libjpeg-turbo does. Checked against libjpeg-turbo 3.1.0's
    djpeg: four `cjpeg -lossless 1,2` files now match it exactly (0.4.9: 98 %
    of samples differed).
  - **Before any scan data** (inside the headers, or a first scan header with
    nothing after it): still `Error::UnexpectedEof`. There is nothing to show,
    and a bare header must not make the decoder allocate the image it
    declares. libjpeg-turbo fails the first case too ("no image"); for the
    second it would output a uniform grey image.
- **A bad Huffman code no longer fails the image.** As `jpeg_huff_decode`
  (jdhuff.c): the code is taken to be symbol 0 after 17 bits have been
  consumed, and decoding goes on -- out of step until the next restart marker,
  where the 0.4.9 resynchronisation picks it up, or to the end of the scan.
  Was "failed to decode huffman code". The rest of the entropy decoder now
  takes libjpeg-turbo's path through corrupt data as well, so that both
  decoders stay in step and run out of data at the same MCU: a coefficient
  whose zero run passes the end of its band is still read and stored
  (position 63, via `jpeg_natural_order`'s padding), DC categories 12..=15
  are read (was "invalid DC difference magnitude category"), a refinement
  scan's new coefficient with a size other than 1 reads as 1 (was "unexpected
  huffman code") and a refined coefficient wraps instead of failing (was
  "Coefficient overflow"). Valid streams reach none of this.
- **`Decoder::warnings()`, `is_truncated()` and `set_strict()`.** Recovery is
  the default, as it already was for the damage 0.4.9 handles, and as
  libjpeg-turbo returns pixels plus warnings. What was recovered from is now
  visible: `warnings()` lists each kind of repair once (`Warning::Truncated`,
  `SegmentEndedEarly`, `BadHuffmanCode`, `RestartMarkerMismatch`,
  `ExtraneousBytes`, `MissingScan`), `is_truncated()` answers the common
  question, and a decode with no warnings read a complete, well-formed stream.
  `set_strict(true)` turns every warning into an error at the point it would
  be raised: `Error::UnexpectedEof` for a truncated stream, exactly as before,
  `Error::Format` for the rest. **Behaviour change:** code that relied on
  `Err(UnexpectedEof)` to drop a cut-short frame (an MJPEG receiver, say) must
  now call `set_strict(true)` or check `is_truncated()`.
- **`set_max_decoding_buffer_size` is enforced before the first scan is
  decoded**, not only after the last. A stream may now end anywhere and still
  decode, so the limit has to refuse an oversized frame before a scan sizes
  its planes from the header. Same error as before ("size of decoded image
  exceeds maximum allowed size").
- **Damaged streams decode as libjpeg-turbo decodes them.** Four upstream
  `jpeg-decoder` refusals, met in a damaged JPEG-in-TIFF corpus, are now
  recovered the way libjpeg-turbo recovers them (regression streams in
  `tests/damaged_streams.rs`):
  - A **zero quantization-table entry** is accepted, and that coefficient
    dequantizes to 0. That is libjpeg-turbo's decoder behaviour (`get_dqt`
    stores it, the IDCT multiplies by it); the clamp to 1 is only in its
    encoder (`jpeg_add_quant_table`). Was "quantization table contains
    element with a zero value".
  - **Restart markers out of sequence** resynchronise as
    `jpeg_resync_to_restart` does: skip forward to the next marker, discard an
    RST more than two counts away, wait for one up to two counts ahead (the
    segments in between read as empty), and never read past a real non-RST
    marker such as EOI. Bytes before an RST are skipped. Was "found RSTn
    where RSTm was expected", "no marker found where RSTn was expected" and
    "found marker X inside scan where RSTn was expected".
  - **Corrupt entropy data posing as a marker** (`FF` followed by a byte below
    `C0`, which this decoder calls TEM/RES) ends the segment's data and is
    skipped, at a restart boundary or at the end of the scan. Was "RES marker
    found where not allowed". `FF FF .. FF 00` inside entropy data is one FF
    data byte, as libjpeg reads it; was "FF 00 found where marker was
    expected". A stray RST between marker segments is ignored, as
    `read_markers` does; was "RST found outside of entropy-coded data".
  - **Exhausted segments are grey, not decoded from the zero fill.** As
    libjpeg's `insufficient_data`: the MCU in which a segment's data runs out
    is finished from inserted zero bits, and the segment's remaining MCUs are
    left as zero blocks (uniform grey; untouched in a progressive
    refinement). Decoding the fill instead turned into arbitrary coefficients
    under the file's AC table. Valid streams never take this path; decoded
    output of valid files is unchanged (golden hashes and a full-content A/B
    on a 1080p photo, with and without restart intervals). The lossless
    (SOF3) path gets the resynchronisation but still decodes an emptied
    segment from the zero fill.
- **No panic arms left behind the component-count check.** `Decoder::info()`
  returns `None` and the colour-converter selection an
  `Unsupported(ComponentCount)` error, rather than `panic!()`, for a layout
  other than 1, 3 or 4 components. Neither is reachable today (the frame
  header is rejected first, `tests/damaged_streams.rs` pins every entry point
  on 2-component baseline, extended, progressive and lossless frames), but
  both would become panics the moment a 2-component layout is admitted.
- **`rust-version` is 1.87, not 1.85.** The x86 AVX2 kernels call intrinsics
  as safe functions inside `#[target_feature]` functions, which 1.86 rejects
  (E0133). CI now checks the library on 1.87. Raising it enabled clippy's
  `manual_is_multiple_of`, fixed at its six sites.
- **Test fixture provenance (#6).** `tests/fixtures/progressive_libjpeg.jpg`
  is now a synthetic 32x32 gradient generated by
  `tools/generate_progressive_libjpeg.py` (Pillow/libjpeg, progressive), so
  its origin is on record. It keeps the old file's exact marker layout: a
  DC-only first scan naming AC table 0 before any DHT defines it.
- **Correction to the 0.4.0 note below.** On x86, a `std` build dispatches
  the decoder's YCbCr->RGB conversion to the SSSE3/AVX2 kernel whether or not
  `simd` is on, and that kernel rounds differently from the scalar converter
  (±2 on some pixels; the IDCT and grayscale output are bit-identical). The
  old fixture happened not to show it, but the new one does. So a chip's
  decoded bytes match the host's `platform_independent` (or `no_std`) build,
  not `std` without `simd`, and the golden test now pins that arm's decoded
  row separately.

## 0.4.0

The ESP32 release: `no_std` + `alloc`, and the input/output shapes a camera
pipeline on an ESP32-class part needs — the crate now builds for the RISC-V
ESP32 parts (C6, P4 classes, checked in CI) and, as the same `no_std` code,
for the Xtensa ESP32-S3 with the esp toolchain. Coded bytes are unchanged for every
build. What is new is that the SIMD/scalar difference is now pinned:
`tests/no_std_surface.rs` carries one golden row for the scalar kernels (every
`no_std` build, `platform_independent`, and `std` without `simd`) and one for
the x86-64 SIMD kernels, which round differently (the AVX2 forward DCT and the
SSSE3 inverse DCT; ±1 LSB). A chip's bytes match the host's **scalar** build,
and that is the build to use as its oracle.

- **`no_std` + `alloc`** with `--no-default-features`; builds for
  `riscv32imac-unknown-none-elf` and `riscv32imafc-unknown-none-elf` in CI.
  `simd`, `rayon`, `profile` and `counters` now imply `std`. No `libm` is
  needed: the decoder's output-size rounding and the upsampler's row fraction
  were the only floats on the coding path and both are now exact integer
  arithmetic (identical results — the float forms were exact too).
- **`decode::Source`** replaces `std::io::Read` as the decoder's input bound.
  With `std` every `Read` is a `Source` (nothing changes for existing
  callers); without it `&[u8]` is. `Decoder::new(&bytes[..])` works on both.
- **`decode::Error::UnexpectedEof`** is raised for truncated data on every
  path — where it used to be `Io(UnexpectedEof)` — so a receiver can tell a
  short frame from a corrupt one; `Error::Io` remains for genuine reader
  errors and exists only with `std`.
- **`encode::SliceWriter`**: a caller-owned output buffer with a cursor
  (`written()`), the same on both sides of `std`; overflow is the new
  `EncodingError::BufferTooSmall`. Without `std`, `&mut [u8]` is also a
  `JfifWrite` sink with the same error.
- **`encode::YuyvImage` and `ColorType::Yuyv`**: packed 4:2:2 `YUYV` input,
  encoded without an RGB conversion; byte-identical to the planar 4:2:2 path
  on the same samples. (Planar 4:2:0 was already `PlanarYcbcrImage`.)
- **Fixed: optimized Huffman tables with a restart interval wrote a corrupt
  stream** on the progressive path and on the per-component sequential path
  (a sampling factor that cannot be interleaved). The statistics pass never
  reset the DC predictor at restart markers, so the large "raw DC" categories
  a restart produces had no code; in a release build that emitted zero-length
  codes (the decoder fails with "failed to decode huffman code"), in a debug
  build the `get_for_value` assert fired. Found by the golden test's
  progressive + optimized + `DRI` row. The interleaved baseline path already
  counted restarts correctly and is unchanged.
- The `RUSTY_JPEG_TRELLIS_LAMBDA` / `RUSTY_JPEG_TRELLIS_MAG` knobs go through
  a `std`-only shim and read as their defaults without `std`.
- The examples declare `required-features = ["std"]`; they are host tools.

## 0.3.2

Cleanup release. No behaviour change — output is byte-identical across default,
`-optimize_huffman`, `-progressive` and `-trellis`.

- **Removes the measurement scaffolding** built during the optimization campaign:
  the `RUSTY_JPEG_ABLATE` stage-ablation knobs, the `RUSTY_JPEG_DOUBLE`
  stage-pricing probes, the `RUSTY_JPEG_ARM` A/B arms for work that has landed,
  and the campaign-only counters. The findings are recorded in `WHYS.md`; the
  switches were only ever there to produce them.
- **Keeps every scalar twin.** Those are the correctness oracles the SIMD tests
  assert against, and the fallbacks for non-x86 targets — they stay in the tree.
- **README rebuilt** around what the crate does now: performance, the compression
  options and their real costs, and how correctness is gated. The per-kernel
  performance narrative is gone; it documented the journey rather than the
  product.

## 0.3.1

README only — no code change. crates.io bakes the README into the published
version, so 0.3.0 shipped a page that described the wrong measurement method and
had two sections missing.

- The methodology prose said "best-of-N with the arms alternated". These are
  **paired win-rates with z-scores at N >= 31**, which is a different estimator —
  and best-of-N is precisely the one that produced the retracted 1.19-1.45x
  claims. Now stated correctly, with the N-trend that shows why it matters.
- The content description applied the decode fixture to both halves. Encode is
  measured on a 40-frame 1080p clip at ~680 KB/frame; decode on a 1/f-fractal
  still stream-copied to 300 frames. Two fixtures on purpose — and mislabelling
  them is the exact error that let a trellis cost figure ship 46x wrong.
- **Restores the "Compression, not just speed" and speed-provenance sections**,
  lost to a regex edit in the 0.2.x series. The compression story — chroma
  box-averaging at -17.12% BD-rate, and the two opt-in size/speed trades — is
  arguably this crate's better claim, and it had silently vanished from the
  front page.

## 0.3.0

Two byte-identical encoder wins — and a corrected standing that is the reason
for the minor bump.

- **AC coefficients are found with a SIMD mask, not a branch per coefficient.**
  Counts showed the loop visiting all 63 AC positions to locate the ~16% that
  are non-zero, and that scan alone measured ~12-13% of whole encode — about a
  third of all entropy cost. `write_ac_block` now builds a 64-bit non-zero mask
  with one AVX2 compare and steps the set bits with `trailing_zeros`.
  **1.28x faster whole encode (25 pairs, z 3.36).**

- **SIMD block extraction.** `get_block` was the #2 stage at ~12%. The luma path
  (two thirds of 4:2:0 blocks) is now one 8-byte load + widen + subtract per row;
  the 4:2:0 chroma path uses `maddubs` for the box filter's horizontal sums.
  **1.25x faster whole encode (25 pairs, z 4.20)**, and the stage's own share
  fell to the null floor.

  Both gated byte-for-byte against their scalar oracles — 81 encodes across 9
  geometries, 3 subsamplings and 3 qualities for the block extractor; baseline,
  progressive and both Huffman modes for the AC scan.

- **The FFmpeg comparison is corrected to PARITY.** Encode median **0.96x**
  (paired interleaved, N=41, z -3.59, matched output size with ours 3.1%
  smaller); decode median **1.02x** (N=31, z -0.18, inside noise).

  0.1.x through 0.2.x claimed 1.19-1.45x faster. Those were small-N artifacts:
  the same comparison read 1.45x at N=15, 1.03x at N=21 and 0.96x at N=41. The
  codec genuinely improved — the two wins above are same-binary, byte-identical
  and high-z — but it sits at parity with FFmpeg rather than ahead, and that is
  what the README now says.

## 0.2.3

**Trellis quantization is now OFF by default.** It shipped on in 0.1.7 through
0.2.2, and that was a mistake built on a bad measurement.

The published cost was "+3.1% encode time". Measured on real 1080p footage it is
**+144%** — 781 → 2062 ms pinned CPU over 40 frames. The +3.1% figure came from
this crate's own synthetic corpus at ~223 KB/frame; trellis work is
O(non-zero coefficients) per block in f64 arithmetic, so material with real
detail (~700 KB/frame here) costs vastly more. The corpus was chosen to exercise
chroma QUALITY and was never re-validated for COST.

That single default is the whole reason the crate's "1.19x faster than FFmpeg"
claim stopped holding: at matched output size with trellis on, encode was ~3.2x
SLOWER than FFmpeg rather than faster.

With it off, and with the `get_block` interior fast path added since:

| arm | pinned CPU (40f, 1080p) | output |
|---|---:|---:|
| **rusty_jpeg (default)** | **781 ms** | 27,171,752 B |
| FFmpeg 8.1.2 `-threads 1` | 953 ms | 28,040,482 B |

**1.22× faster at matched output size, with our output 3.1% smaller** — so the
size match slightly favours FFmpeg. Better than the original 1.19x, because the
`get_block` fast path landed in between.

Trellis remains available and unchanged — `Encoder::set_trellis(true)`, or
`-trellis 1` on the CLI (which also fixes the flag never having been routed
through the CLI's option allowlist, so it had no effect there at all). Its
-2.51% BD-rate benefit comes from the same synthetic corpus whose cost figure was
46x off, so treat it as unverified on real footage until re-measured.

Both READMEs corrected. The old claim stated the pre-trellis SPEED alongside the
post-trellis QUALITY, a combination that was never true at once.

## 0.2.2

Completes the 0.2.1 fix and adds the corpus that should have caught it. Anyone
decoding untrusted or progressive JPEGs should take this over 0.2.1.

- **Undefined Huffman tables are now validated at SCAN-HEADER time**, once per
  scan, instead of being discovered three levels down mid-MCU. Which tables a
  scan needs depends on what it codes — a progressive DC-only scan needs no AC
  table, and a DC *refinement* scan reads raw bits and needs neither — so the
  check applies exactly the conditions under which each table is used. The error
  now names the offending table index instead of surfacing as a panic.

  This is **not progressive-specific**. `decode_block` is shared with the
  baseline path, so any scan that names a table slot no DHT defined could reach
  it; progressive merely makes that common, because progressive scans
  legitimately declare only DC or only AC. The three deep guards from 0.2.1 stay
  as defence in depth.

- **A malformed progressive frame header can no longer size an unbounded
  allocation.** Progressive keeps every coefficient of the image resident, so
  that buffer is sized straight from the SOF — and `decoding_buffer_size_limit`
  was only enforced in `decode_planes`, which runs *after* every scan, long
  after the allocation it is meant to bound. A fuzzer reached
  `malloc(8589934592)` — 8 GiB — from a small input. The limit is now applied
  before allocating, with checked arithmetic so the product cannot wrap.

**Measured, not asserted.** A 960-file corpus from libjpeg (progressive and
baseline, 4:4:4/4:2:2/4:2:0, greyscale, optimized and not, restart intervals,
sizes from 1x1 to 255x127), each decoded through both `decode()` and
`decode_planar()`:

| build | result |
|---|---|
| shipped 0.2.0 | **960 of 1920 decodes PANICKED** — every progressive file |
| this release | 1920 decoded, 0 panics |

With 60 mutations per file: 117,120 decodes, 31,276 successful, 85,844 cleanly
rejected, **0 panics**. The sweep ships as `examples/corpus_sweep.rs`.

Both new tests were verified to FAIL against the shipped source before being
kept.

## 0.2.1

**Fixes a panic on most real progressive JPEGs.** Present in 0.1.6, 0.1.7 and
0.2.0; anyone decoding progressive files should upgrade.

libjpeg, mozjpeg and Photoshop emit DHT segments **per scan**, so a progressive
file opens with a DC-only scan (`Ss=0, Se=0`) that names an AC table slot which
is not defined until later. An optimization had hoisted `ac_table.unwrap()` out
of the AC coefficient loop — and for a DC-only scan that loop never runs, so the
unwrap had never been reached before it was moved in front of it. Result:
`called Option::unwrap() on a None value` on the first scan.

The AC table is now resolved only when the scan actually codes AC coefficients,
and a file that genuinely codes AC without defining a table returns `Err` rather
than panicking. Two sibling `unwrap`s — the DC table, and the AC table in the
successive-approximation path — were the same hazard and are now errors too.

Why nothing caught it: **this crate cannot generate a file with the layout that
triggers it.** Our encoder writes all four Huffman tables up front and names an
AC table even on DC-only scans, so every fixture we produce has a defined table
there. The regression test therefore ships a real libjpeg-produced fixture, and
that fixture is now also a seed in both the robustness corpus and `fuzz/corpus/`
— its absence is precisely why 80,000 mutations over baseline-only seeds found
zero panics while this was live.

Verified: progressive decode is bit-for-bit as correct as baseline. Against
libjpeg on identical images, progressive and baseline agree to within 0.00 dB at
4:4:4, 4:2:2 and 4:2:0 — so the fix restores correctness, not merely silence.
(The absolute 25–27 dB figure at subsampled chroma is our box upsampler versus
libjpeg's triangular "fancy" upsampling; it affects baseline identically and is
unrelated.)

Reported from a document-processing workload, where progressive JPEGs are common
in scanned material.

## 0.2.0

**The first release in which every claim is verified by CI on every target it
claims.** No API change and no output change from 0.1.7 — decode hashes and
encoder RD curves are byte-identical — so this would be a patch release by
semver. It is a minor bump as a deliberate boundary: the 0.1.x line silently
changed encoder output twice (chroma box-averaging and trellis, both in 0.1.6),
and anyone pinned to `"0.1"` got different bytes from `cargo update` with no
signal. From here, output changes cross a version boundary users can see.

Fixes two build configurations that were broken in 0.1.6/0.1.7:

- **`--no-default-features --features std,platform_independent` did not
  compile.** The fused decode->IDCT path reached for `decode::arch` and an
  `unsafe` block, both of which that configuration removes — it drops the arch
  modules and `forbid(unsafe_code)`s. Guarding with a `None` was not enough:
  under that configuration the path must not EXIST, not merely be unreachable.

- **`cargo test` did not compile on aarch64.** `examples/entropy_probe.rs`
  defined `rdtsc()` behind `#[cfg(x86)]` and called it unconditionally, so the
  ARM job died building examples.

That second one matters more than it looks. The ARM CI job is the *only* thing
that certifies the NEON kernels, and it had never reached a single test — so
0.1.6 and 0.1.7 shipped NEON quantize and NEON forward DCT **enabled by default
on aarch64 with zero execution behind them**. They are now verified bit-exactly
against the scalar oracles on real ARM hardware:

```
test encode::fdct_simd::neon::tests::fdct_neon_matches_scalar ... ok
test encode::quantization::neon::tests::neon_matches_scalar   ... ok
```

Also clears the crate to `cargo clippy --all-targets -- -D warnings` and
`cargo fmt --check`. Where clippy was wrong for the context the allow is
documented rather than the code contorted — the worker enum's variants differ in
size by design, and the quantize/trellis loops index three arrays in lockstep.

All seven CI jobs green: Linux, Windows, macOS, aarch64 (NEON), aarch64
cross-compile, lint, and a short fuzz run.

## 0.1.7

The two items 0.1.6 deferred, both taken.

- **Per-coefficient magnitude lowering in the trellis.** Restricted to
  `|q| >= 2 -> |q| - 1`, which can never produce a zero — that restriction is
  what keeps every decision independent, since the set of non-zero positions is
  unchanged and no run-length moves. It matters most where EOB truncation was
  WORST: mean BD-rate **-1.88% -> -2.51%**, and the worst content (white noise)
  improves from **+3.83% to +1.40%**.

  | content   | EOB only | EOB+mag | mag alone |
  |-----------|---------:|--------:|----------:|
  | photo     |   -5.02% |  -5.70% |    -0.71% |
  | diagonal  |   -1.25% |  -0.58% |    +0.67% |
  | text      |   -0.49% |  -1.24% |    -0.75% |
  | noise     |   +3.83% |  +1.40% |    -2.39% |
  | gradient  |   -6.44% |  -6.41% |    +0.03% |

  A density-adaptive lambda was then built and **refuted in both directions**
  (tapering down: noise +1.40% -> +2.67%; tapering up: +12.07%). Flat lambda
  wins, so block density is not the axis that explains the noise loss. Removed
  rather than left switchable.

- **NEON forward DCT.** Not a transcription of the AVX2 kernel. The butterfly is
  written once over a five-method `Lanes` trait with two backends: a scalar
  model verified **bit-exactly on x86** against the reference DCT, and a NEON
  mapping of the same trait. The transform is verified on the machine it was
  written on; only fifteen one-line intrinsic bodies are certified by ARM CI.
  Ships with `RUSTY_JPEG_NEON_FDCT=0` as a runtime fallback.

The RD corpus grew from 3 content types to 6 (adds text, noise, gradient),
because a sign flip across two clips cannot support a dispatch rule.

## 0.1.6

Five codec improvements. The two bitstream-changing ones are gated on a corpus
BD-rate over 5 quality points and 3 content types, plus an ffmpeg round-trip.

- **Chroma is box-averaged when downsampling, not decimated.** `get_block` took
  only the top-left sample of each subsampling box and discarded the other
  three, aliasing every chroma frequency above the subsampled Nyquist into the
  baseband. The tell: on saturated chroma edges, PSNR sat FLAT at ~14.1 dB from
  quality 50 to 95 while the file grew 45 KB -> 83 KB. Error that does not
  respond to bitrate is not quantization error. **BD-rate -17.12% on chroma
  detail, -0.43% on photographic content, +2.30 dB on chroma edges** — better
  quality AND fewer bits, no content regressing.

- **Trellis quantization**, on by default. Chooses where each block's EOB falls
  using real Huffman code lengths and real squared error, instead of keeping
  every coefficient rounding produced. Lambda swept against the harness rather
  than asserted: **-3.14% BD-rate for +3.1% encode time**.

- **Interleaved scans with optimized Huffman tables.** Which encode route ran
  was decided purely on an internal memory budget, so `-optimize_huffman`
  emitted one scan PER COMPONENT at every practical resolution — a layout
  mainstream encoders never produce. Now always interleaved, without paying the
  streaming route's ~23% cost.

- **NEON quantize kernel for aarch64.** The encoder was AVX2-only, so ARM ran the
  scalar path and the crate's speed claim was silently x86-only. The forward DCT
  remains scalar on ARM — deliberately, rather than shipping a 500-line kernel
  that has never executed.

- **Fuzzing.** A `fuzz/` crate with three cargo-fuzz targets, plus deterministic
  robustness tests that run on stable in ordinary CI. Baseline: 80,000 malformed
  inputs, 38,192 decoded, 41,808 cleanly rejected, **zero panics**.

## 0.1.5

Housekeeping only, no behaviour change: drops the `Worker::fused_block` trait
method, which became dead when 0.1.4 started calling the concrete worker
directly. Internal — `Worker` is not public API. Kept as its own version so the
repository and the registry describe the same code.

## 0.1.4

- **The fused transform is reached through a concrete, inlinable call.** It was
  dispatched through `&mut dyn Worker` once per block — ~49k indirect calls per
  1080p frame, and an opaque boundary that stopped the DC-only test, the
  pair-holding logic and the IDCT dispatch from inlining into the decode loop.
  `Worker::as_immediate()` now resolves the synchronous worker **once per MCU**,
  so all six blocks of a 4:2:0 MCU reach the transform statically.

  Worth **5.4%** of whole-frame decode (18,296.9 → 17,312.5 ms over 3000 frames),
  the largest single decode win in this series. Output byte-identical.

Decode now measures **~1.04× faster than FFmpeg 8.1.2** (paired ABBA, N=15,
3000-frame arms, median 1.0390, byte-identical bitstream on both arms).

## 0.1.3

Decode plumbing. Output is byte-identical throughout — verified by whole-image
checksums on six fixtures (interleaved, non-interleaved, 4K, progressive, and
the multithreaded worker) plus the full suite.

- **Entropy decode is fused into the IDCT.** A baseline interleaved scan no
  longer accumulates a whole MCU row of coefficients before transforming it: each
  block is inverse-transformed the moment it is decoded, straight into the output
  plane, with one block held back so horizontally adjacent pairs still feed the
  two-block AVX2 kernel.

  The row buffer existed only so a row could be shipped to another *thread*. For
  a worker that consumes blocks synchronously it cost a full write → zero → read
  round trip of ~18.8 MB per 1080p frame, through a ~60 KB-per-row buffer too
  large for L1. The stage counters for that path now read **0 calls**.

  Progressive scans (which revisit blocks across scans) and non-interleaved
  streams (which index the buffer by position within a batch) keep the original
  path, and are verified by counter to fall back correctly.
- **The unused row buffer is no longer allocated** on a fused scan.
- No `Arc` refcount traffic on the per-block path: the quantization table is
  reached by a split borrow rather than a clone, which would otherwise put an
  atomic RMW on a path that runs ~49k times per 1080p frame.

Measured against FFmpeg 8.1.2, one pinned core, CPU time, 3000-frame arms at
matched work: **decode ~1.5–3% faster** (single-instrument ratio 1.032; paired
N=15 median 1.0148, inside noise — the effect is real but small enough that it
sits near this machine's resolution). Encode is unchanged at **1.19× faster** at
matched output size.

## 0.1.2

Performance and one real API defect. All changes gated on **unchanged decoded
output** (whole-image checksums on six fixtures) and the full suite.

- **AVX2 two-block IDCT.** The SSSE3 kernel widened to 256 bits, transforming
  two 8×8 blocks per instruction stream — block A in the low 128-bit lane, block
  B in the high one. Every operation involved is lane-independent (the
  arithmetic is elementwise; `unpack`/`packus` never cross the lane boundary, so
  the 8×8 transpose transposes each block separately), which makes the output
  **byte-identical to running the SSSE3 kernel twice** rather than merely close.
  A 64-round oracle test asserts exactly that, including a saturation round at
  `i16::MAX`/`i16::MIN`/`u16::MAX`. Worth **7.8%** of whole-frame decode; covers
  98.5% of blocks needing a full transform (the rest are DC-only and take a
  cheaper fill).
- **`set_single_threaded` actually works now.** It was a public API that did
  **nothing** on baseline JPEGs: the scan-loop call site hardcoded the
  multithreaded worker, and because the worker is cached on first use that site
  won. Nothing caught it because output is identical either way — only cost
  differs, and it differed a lot. The synchronous worker uses **~38% less CPU**,
  and enabling it also made `reclaim_buffer` live, so MCU-row coefficient
  buffers are recycled instead of reallocating ~6.3 MB per 1080p frame
  (`DecMcuRowAlloc` 5.82% → 1.57%). Regression-gated by
  `single_threaded_flag_selects_the_immediate_worker_on_baseline`, with the
  choice observable via `decode::last_worker_was_immediate()`.
- **DC-only fill split out** (`fill_dc_only`) so a caller that has already
  established a block has no AC energy takes the shortcut without rescanning all
  63 coefficients.
- Loop-invariant hoists on the fast-AC path (the `ac_lut` `Option` discriminant
  and `ac_table.unwrap()`), kept for being strictly less work — the speed effect
  measured inside the noise floor.
- New `counters` feature, split from `profile`: deterministic event counters
  (symbols, refills, LUT hits/misses, IDCT pairs). Separate on purpose —
  enabling both at once perturbed cycle counts 3×.

Measured against FFmpeg 8.1.2, one pinned core, CPU time, matched output size:
**encode 1.19× faster**, **decode at parity** (paired ABBA, N=21, inside noise).

## Vendoring (brick 1)

Mechanical only. **Gate: byte-identical encode and decode output vs the
pre-vendor build, verified on 4K and 8K frames.**

- `jpeg-decoder/src/` → `src/decode/`, `jpeg-encoder/src/` → `src/encode/`;
  each upstream `lib.rs` became the module's `mod.rs`.
- Intra-crate paths re-rooted (`crate::x` → `crate::decode::x` / `crate::encode::x`).
- Crate-level attributes moved to `src/lib.rs`. The encoder's `#![no_std]` was
  dropped (the merged crate is `std`); its `forbid(unsafe_code)`-unless-`simd`
  and the decoder's `deny(unsafe_code)` are preserved as module-level
  attributes, so the unsafe surface is unchanged.
- Upstream crate-level doc comments replaced with module docs (their doctests
  referenced test fixtures that were not vendored).
- The encoder's round-trip tests used `jpeg-decoder` as a dev-dependency; they
  now use `crate::decode`, making the round-trip oracle in-crate and permanent.
- Features renamed into one namespace. **`simd` is now ON by default** — this
  is the one behavioural change, and it is why encode output is byte-identical
  to the *simd-enabled* pre-vendor build rather than the workspace's previous
  scalar default.

## Planar Y'CbCr encode input (brick 2)

Added [`encode::PlanarYcbcrImage`] — an `ImageBuffer` over planar `yuv420p` /
`yuv422p` / `yuv444p` planes with per-plane strides.

JPEG *is* a Y'CbCr codec, so a planar video frame already sits in the right
colour space at the right chroma resolution. Encoding it via RGB, as callers
previously had to, converted colour twice and resampled chroma up and then back
down. Measured on a 4K frame: **488 ms → 245 ms** (2.0x) and the chroma
round-trip loss gone.

It is exactly lossless, and the reason is worth writing down: the encoder
subsamples in `get_block`, which **point-samples** — it takes every Nth sample
and does not average. So replicating each chroma sample `h`x`v` times in
`fill_buffers` is precisely undone. The one condition is that the encoder's
`SamplingFactor` matches the source layout, which is what
`PlanarYcbcrImage::sampling_factor()` returns.

> Note for future quality work: that point-sampling is also a real defect when
> the encoder genuinely has to downsample (a 4:4:4 source asked to emit 4:2:0).
> Dropping 3 of every 4 chroma samples without a low-pass aliases; libjpeg
> averages. Fixing it is a candidate for the chroma RD gap, but it changes
> output, so it needs the corpus gate.

Decode still returns interleaved RGB: the decoder runs its chroma upsampler
before colour conversion, so a planar decode path needs a tap ahead of the
upsampler. Not yet done.
