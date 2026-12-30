# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.3.3...v0.4.0) - 2026-09-02

The ESP32 release: `no_std` + `alloc`, a decoder that reads a slice, an
encoder that writes into a caller buffer (`SliceWriter`), packed YUYV
input, and a fix for optimized Huffman tables with restart intervals. The
full account is in [CHANGES.md](CHANGES.md#040).

## [Unreleased]

## [0.5.3](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.5.2...v0.5.3) - 2026-12-30

### Fixed

- *(decode)* do not overflow the row count above 65528 rows
- *(encode)* round the odd columns of rows 0 and 4 in the AVX2 forward DCT

### Other

- release v0.5.3
- satisfy clippy 1.101 (test module last, no needless as_slice)
- 15,547 active installs
- 15,325 active installs
- 8,644 active installs
- 8,587 active installs
- 7,703 active installs

## [0.5.3](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.5.2...v0.5.3) - 2026-12-30

### Fixed

- *(decode)* do not overflow the row count above 65528 rows
- *(encode)* round the odd columns of rows 0 and 4 in the AVX2 forward DCT

### Other

- satisfy clippy 1.101 (test module last, no needless as_slice)
- 15,547 active installs
- 15,325 active installs
- 8,644 active installs
- 8,587 active installs
- 7,703 active installs

## [0.5.2](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.5.1...v0.5.2) - 2026-11-28

### Added

- *(decode)* warning classes, is_complete/has_damage, and MissingEoi ([#51](https://github.com/Remade-With-Rust/rusty_jpeg/pull/51))

### Added

- *(decode)* `WarningClass` and `Warning::class` / `conceals_pixels` / `may_alter_pixels`: every warning is `Concealed` (some pixels are stand-ins), `Damaged` (decoded from data known damaged; may be wrong) or `Harmless` (irregular stream, pixels untouched). `Decoder::is_complete` and `Decoder::has_damage` sum up a decode.
- *(decode)* `Warning::MissingEoi`: the data ended after a complete image (only the end-of-image marker missing). It used to be reported as `Truncated`; strict mode still refuses it with `Error::UnexpectedEof`.

## [0.5.1](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.5.0...v0.5.1) - 2026-11-28

### Fixed

- *(decode)* recovering mode opens every damaged file zune-jpeg opened (Freehold corpora) ([#49](https://github.com/Remade-With-Rust/rusty_jpeg/pull/49))

### Added

- *(decode)* `Concealment` and `Decoder::set_concealment`: `CarryDc` fills the rest of a segment that ran out of data with each component's last good DC instead of libjpeg-turbo's mid-grey (opt-in; the default is unchanged).
- *(decode)* `Warning::InvalidScanParameters`, `Warning::UnknownMarker`, `Warning::InvalidCoefficient`, `Warning::DefaultHuffmanTable`.

### Fixed

- *(decode)* recovering mode opens damaged files it refused and zune-jpeg opened: a sequential scan with a spectral selection (read as 0..63, as libjpeg-turbo does), a reserved or hierarchical marker segment after the frame header (skipped by its length), a stream cut right after its first scan header (grey fill, as libjpeg-turbo), a scan naming a Huffman table no DHT defined (the standard table, as libjpeg-turbo). Strict mode refuses all of them, as before.
- *(decode)* an EOB-run symbol in a sequential scan is a plain end of block, as in libjpeg-turbo; it used to skip the following blocks.
- *(decode)* damaged entropy data that decoded `Ok` with no warning (an out-of-range DC or AC category, a run past the end of the block) now raises `Warning::InvalidCoefficient`.

## [0.5.0](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.15...v0.5.0) - 2026-11-28

### Changed

- **Decoded pixels change on x86 compared with 0.4.15.** The SSSE3/AVX2 IDCT and YCbCr→RGB kernels are now bit-exact twins of the scalar code, so every CPU (x86 with or without SIMD, aarch64, wasm, `platform_independent`) decodes a file to the same pixels. On x86, output moves by ±1–3 on about 2% of samples (±1 for 88% of them). Output on non-x86 targets and with `platform_independent` is unchanged. If you gate on decoded-pixel hashes (FFAI OCR diffs, Freehold old-vs-new gates, rusty_pdf corpus oracles), re-baseline once: this shift is expected.
- Decode is 0.5–8% slower than 0.4.15 (still faster than zune-jpeg 0.5.15 on every layout we measured). No API changes; this is a minor bump so the pixel change is opt-in.

### Fixed

- *(decode)* bit-exact SIMD IDCT and YCbCr kernels, same pixels on every CPU ([#47](https://github.com/Remade-With-Rust/rusty_jpeg/pull/47))

## [0.4.15](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.14...v0.4.15) - 2026-11-27

### Fixed

- *(decode)* report data that runs out inside a scan's last MCU ([#45](https://github.com/Remade-With-Rust/rusty_jpeg/pull/45))

## [0.4.14](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.13...v0.4.14) - 2026-11-25

### Added

- *(decode)* 12-bit DCT, arithmetic coding and two-component lossless

### Fixed

- *(decode)* lossless images with one scan per component decoded wrongly even when intact
- *(decode)* add Warning::BadArithmeticCode last, so no existing discriminant changes

## [0.4.13](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.12...v0.4.13) - 2026-11-23

### Fixed

- *(encode)* exact rounding in the reciprocal quantizer
- *(encode)* build optimized Huffman tables for any code depth
- *(encode)* clamp custom quantization values to the 8-bit DQT range
- *(encode)* rate trellis against fixed tables across streaming passes

### Other

- *(decode)* cover the extraneous-bytes and refinement bad-code warnings
- *(changes)* record the four encoder fixes and their upstream status
- *(encode)* note where Huffman symbol counters can overflow
- add property tests that pin four encoder defects
- add Kani proofs for entropy and geometry arithmetic

## [0.4.12](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.11...v0.4.12) - 2026-11-23

### Other

- bump rusty_alloc-api to 2.6.0 ([#36](https://github.com/Remade-With-Rust/rusty_jpeg/pull/36))

## [0.4.11](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.10...v0.4.11) - 2026-11-21

### Other

- 6,043 active installs

## [0.4.10](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.9...v0.4.10) - 2026-11-21

### Other

- *(readme)* decode speed vs 0.4.9 and zune-jpeg, and damaged-file recovery
- *(decode)* two 16-pair groups per step in the 4:2:0 upsampling kernel
- *(decode)* finish short 4:2:0 upsampling tails without the Vec
- *(decode)* borrow the waiting block for the pair IDCT
- *(decode)* resolve each component's Huffman tables once per scan
- *(decode)* AVX2 interior for 4:2:2 chroma upsampling
- *(decode)* track the pairing column instead of dividing for it
- *(decode)* make the point transform a constant in sequential scans
- *(decode)* keep the bit accumulator in registers through the AC loop
- *(decode)* convert 32 pixels per step in the AVX2 YCbCr kernel
- *(decode)* compile the scan body once per coding process
- *(decode)* inline the table hit of refinement symbol decodes
- *(decode)* transform finished progressive rows in place
- *(decode)* refill the bit reader from one 8-byte load
- *(decode)* resolve the pair IDCT kernel once per worker
- *(decode)* pair IDCT blocks per component in the fused path
- *(decode)* walk progressive refinement bands by a nonzero mask
- *(smoothing)* iterate the band instead of indexing it
- pin the smoothed row to djpeg; note the lossless point-transform fix
- WIP test: satisfy clippy in the lossless point-transform test
- WIP feat(decode): recover truncated and damaged streams as libjpeg-turbo does

## [0.4.9](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.8...v0.4.9) - 2026-11-20

### Fixed

- *(decode)* recover damaged streams as libjpeg-turbo does; rust-version 1.87

### Other

- 5,179 active installs

## [0.4.8](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.7...v0.4.8) - 2026-10-28

### Other

- no_std builds also decode with the scalar colour converter
- *(changes)* fixture provenance, and which host build is a chip's decode oracle
- regenerate progressive_libjpeg.jpg from a committed generator ([#6](https://github.com/Remade-With-Rust/rusty_jpeg/pull/6))
- 4,454 active installs
- Update README.md

## [0.4.7](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.6...v0.4.7) - 2026-10-24

### Fixed

- *(decode)* ColorTransform::None returns components interleaved, not per-row planes

## [0.4.6](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.5...v0.4.6) - 2026-10-23

### Other

- *(decode)* single-band output renders straight into a zeroed image

## [0.4.5](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.4...v0.4.5) - 2026-10-23

### Other

- *(decode)* reuse component planes across decodes on the same thread

## [0.4.4](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.3...v0.4.4) - 2026-10-22

### Fixed

- *(decode)* select_worker compared width x width, not width x height

### Other

- *(decode)* don't thread a decode the process can only run on one core
- *(decode)* one-lookup DC differences
- *(decode)* render the RGB image into uninitialised capacity instead of zero-filling it first
- *(decode)* 9-bit first-level Huffman lookup (was 8)
- *(decode)* end-of-block in the fast AC table, and carry "DC only" from the entropy decoder
- *(decode)* AVX2 4:2:0 fancy upsampling, 16 sample pairs per step
- *(decode)* run the RGB output stage in row bands across threads in the default (threaded) mode
- *(decode)* AVX2 YCbCr->RGB, 16 pixels per step, bit-identical to SSSE3
- *(decode)* row-band RGB output stage — static upsampler dispatch, one set of line buffers, luma read in place, vectorizable H2V2/H2V1
- satisfy clippy 1.99 (div_ceil, single-element loop)
- 3,686 active installs

## [0.4.3](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.2...v0.4.3) - 2026-10-17

### Other

- bump rusty_alloc-api to =2.2.6 ([#11](https://github.com/Remade-With-Rust/rusty_jpeg/pull/11))
- Merge pull request #7 from Remade-With-Rust/chore/release-plz-0-5-139
- 3,262 active installs

## [0.4.2](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.1...v0.4.2) - 2026-10-08

### Other

- bump rusty_alloc-api to =2.2.5 ([#9](https://github.com/Remade-With-Rust/rusty_jpeg/pull/9))
- 2,784 active installs
- 1,439 active installs
- 1,435 active installs
- 1,168 active installs

## [0.4.1](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.4.0...v0.4.1) - 2026-09-03

### Other

- the PSNR floor is 20 dB; the synthetic picture is deliberately harsh (24.7 dB at q75, both paths equal)
- YUYV input keeps the RGB path's PSNR (decode-encode-decode, corpus + synthetic)
- Merge origin/main (release-plz, v0.3.3, In-the-wild block) into 0.4.0

## [0.3.3](https://github.com/Remade-With-Rust/rusty_jpeg/compare/v0.3.2...v0.3.3) - 2026-08-28

### Other

- add release-plz so merged dependency bumps actually reach crates.io ([#1](https://github.com/Remade-With-Rust/rusty_jpeg/pull/1))
- Sync rusty_jpeg 0.3.2 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.3.1 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.3.0 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.2.3 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.2.2 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.2.1 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.2.0 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.7 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.7 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.7 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.6 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.5 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.5 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.4 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.3 from remade_ffmpeg_rs
- Sync rusty_jpeg 0.1.2 from remade_ffmpeg_rs
- Build warning-free
- rusty_jpeg 0.1.2 — pure-Rust JPEG/MJPEG decoder + encoder
