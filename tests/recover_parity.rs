//! Damaged streams the recovering decoder now opens where it used to refuse
//! them, and the warnings it raises for each: the classes zune-jpeg opened
//! and rusty_jpeg did not (Freehold's migration findings), plus the
//! `Concealment::CarryDc` fill.
//!
//! - A sequential scan whose Ss/Se/Ah/Al are not 0/63/0/0: libjpeg-turbo
//!   reads it as if they were and warns `JWRN_NOT_SEQUENTIAL`.
//! - A marker segment no supported process defines (RESn, JPGn, JPG, a DHP or
//!   EXP after a non-hierarchical frame): skipped by its length, as zune-jpeg
//!   does (libjpeg-turbo refuses the image).
//! - A stream cut right after its first scan header: libjpeg-turbo outputs
//!   uniform grey with "premature end of data segment" and "premature end of
//!   JPEG file".
//! - A value the precision does not allow in the entropy-coded data:
//!   decoded as libjpeg-turbo decodes it, and reported.
//!
//! Strict mode refuses every one of them, as before.

mod stream_builder;

use rusty_jpeg::decode::{Concealment, Decoder, Error, UnsupportedFeature, Warning};
use stream_builder::*;

fn decode_with(
    data: &[u8],
    strict: bool,
    concealment: Concealment,
) -> (Result<Vec<u8>, Error>, Vec<Warning>) {
    let mut d = Decoder::new(data);
    d.set_strict(strict);
    d.set_concealment(concealment);
    d.set_single_threaded(true);
    let r = d.decode();
    (r, d.warnings().to_vec())
}

fn recover(data: &[u8]) -> (Vec<u8>, Vec<Warning>) {
    let (r, w) = decode_with(data, false, Concealment::Grey);
    (
        r.unwrap_or_else(|e| panic!("recover mode refused it: {e}")),
        w,
    )
}

fn strict_error(data: &[u8]) -> Error {
    match decode_with(data, true, Concealment::Grey).0 {
        Ok(_) => panic!("strict mode accepted a damaged stream"),
        Err(e) => e,
    }
}

/// An 8x8-MCU grey image with `mcus` MCUs in one row, scan header `sos`.
fn image_with_scan_header(mcus: usize, sos: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let w = (mcus * 8) as u16;
    let mut clean = frame(0xC0, w, 8, 1, 0, &dqt8(&qtable()));
    let mut damaged = clean.clone();
    clean.extend(scan_header(&[1], 0, 63, 0));
    damaged.extend_from_slice(sos);
    let mut bw = BitWriter::new();
    put_mcus(&mut bw, 0..mcus, 1);
    let data = bw.finish();
    for v in [&mut clean, &mut damaged] {
        v.extend_from_slice(&data);
        v.extend_from_slice(&[0xFF, 0xD9]);
    }
    (clean, damaged)
}

// ---------------------------------------------------------------------------
// 1. Spectral selection / successive approximation in a sequential scan.
// ---------------------------------------------------------------------------

#[test]
fn sequential_scan_parameters_are_read_as_libjpeg_reads_them() {
    for (ss, se, ah_al) in [
        (0u8, 31u8, 0u8),
        (1, 63, 0),
        (0, 63, 0x10),
        (0, 63, 0x01),
        (5, 2, 0x33),
    ] {
        let (clean, damaged) = image_with_scan_header(4, &scan_header(&[1], ss, se, ah_al));
        let (want, w) = recover(&clean);
        assert!(w.is_empty());
        let (got, w) = recover(&damaged);
        assert_eq!(
            got, want,
            "Ss={ss} Se={se} AhAl={ah_al:#x}: not decoded as 0/63/0/0"
        );
        assert_eq!(w, [Warning::InvalidScanParameters]);
        match strict_error(&damaged) {
            Error::Format(m) => assert!(m.contains("non-progressive scan"), "{m}"),
            e => panic!("{e:?}"),
        }
    }
    // Se = 0 has always been read as 63, silently; that does not change.
    let (clean, zero_se) = image_with_scan_header(4, &scan_header(&[1], 0, 0, 0));
    assert_eq!(recover(&zero_se), (recover(&clean).0, vec![]));
}

// ---------------------------------------------------------------------------
// 2. Marker segments no supported process defines.
// ---------------------------------------------------------------------------

/// The 4-MCU clean image with a `marker` segment (`len` bytes of body)
/// inserted after the frame header.
fn with_segment_after_frame(marker: u8, len: usize) -> (Vec<u8>, Vec<u8>) {
    let (clean, _) = image_with_scan_header(4, &[]);
    let sos = clean.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    let mut damaged = clean[..sos].to_vec();
    segment(&mut damaged, marker, &vec![0x5A; len]);
    damaged.extend_from_slice(&clean[sos..]);
    (clean, damaged)
}

#[test]
fn unknown_marker_segments_are_skipped_with_a_warning() {
    // RESn, JPGn, JPG, and DHP / EXP after a non-hierarchical frame header.
    for marker in [0x02u8, 0x9B, 0xBF, 0xF0, 0xFD, 0xC8, 0xDE, 0xDF] {
        let (clean, damaged) = with_segment_after_frame(marker, 6);
        let (want, _) = recover(&clean);
        let (got, w) = recover(&damaged);
        assert_eq!(got, want, "marker {marker:#x}");
        assert_eq!(w, [Warning::UnknownMarker], "marker {marker:#x}");
        let _ = strict_error(&damaged);
    }
}

/// Freehold's `035-flip1`: one bit turned APP0 (`FF E0`) into JPG0 (`FF F0`)
/// right after SOI. The segment is an unknown one now, and it is skipped.
#[test]
fn damaged_app0_marker_before_the_frame_is_skipped() {
    let (clean, _) = image_with_scan_header(4, &[]);
    let mut damaged = vec![0xFF, 0xD8];
    segment(&mut damaged, 0xF0, b"JFIF\0\x01\x02\0\0\x01\0\x01\0\0");
    damaged.extend_from_slice(&clean[2..]);
    let (got, w) = recover(&damaged);
    assert_eq!(got, recover(&clean).0);
    assert_eq!(w, [Warning::UnknownMarker]);
}

/// A real hierarchical file opens with DHP before any frame header: that is
/// still the unsupported feature it always was, in both modes.
#[test]
fn hierarchical_file_is_still_unsupported() {
    let (clean, _) = image_with_scan_header(4, &[]);
    let mut data = vec![0xFF, 0xD8];
    segment(&mut data, 0xDE, &[8, 0, 8, 0, 32, 1, 1, 0x11, 0]);
    data.extend_from_slice(&clean[2..]);
    for strict in [false, true] {
        match decode_with(&data, strict, Concealment::Grey).0 {
            Err(Error::Unsupported(UnsupportedFeature::Hierarchical)) => {}
            other => panic!("strict={strict}: {:?}", other.map(|p| p.len())),
        }
    }
}

/// A TEM byte pair between segments is skipped, and reported.
#[test]
fn tem_marker_between_segments_is_reported() {
    let (clean, _) = image_with_scan_header(4, &[]);
    let sos = clean.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    let mut damaged = clean[..sos].to_vec();
    damaged.extend_from_slice(&[0xFF, 0x01]);
    damaged.extend_from_slice(&clean[sos..]);
    let (got, w) = recover(&damaged);
    assert_eq!(got, recover(&clean).0);
    assert_eq!(w, [Warning::UnknownMarker]);
    let _ = strict_error(&damaged);
}

// ---------------------------------------------------------------------------
// 3. A stream cut right after the first scan header.
// ---------------------------------------------------------------------------

///
/// As in libjpeg-turbo, the first MCU is decoded from the zero bits inserted
/// at the end of the data (with this stream's tables they are not an empty
/// block); every later one is left grey.
#[test]
fn stream_cut_right_after_the_scan_header_is_grey() {
    for l in layouts(0) {
        let cut = l.hdr.clone();
        let (px, w) = decode_with(&cut, false, Concealment::Grey);
        px.unwrap_or_else(|e| panic!("ncomp={}: {e}", l.ncomp));
        assert_eq!(w, [Warning::Truncated, Warning::SegmentEndedEarly]);
        assert!(matches!(strict_error(&cut), Error::UnexpectedEof));
        // Both threading modes, every plane: grey from MCU 1 on.
        let (planes, w2) = planes(&cut).unwrap();
        assert_eq!(w, w2);
        for plane in &planes {
            for k in 1..l.mcus {
                assert!(
                    block(plane, k).iter().all(|&s| s == 128),
                    "ncomp={} MCU {k}",
                    l.ncomp
                );
            }
        }
    }
}

/// Before the first scan header there is still nothing to show.
#[test]
fn stream_cut_inside_the_scan_header_is_still_an_error() {
    let l = Layout::new(1, 0);
    let cut = &l.hdr[..l.hdr.len() - 3];
    assert!(matches!(
        decode_with(cut, false, Concealment::Grey).0,
        Err(Error::UnexpectedEof)
    ));
}

// ---------------------------------------------------------------------------
// 4. Values the precision does not allow.
// ---------------------------------------------------------------------------

/// DC table with categories 0..=12: the Annex K.3 one plus one 9-bit code.
const DC12_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0];
const DC12_VALS: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

fn dht_dc12() -> Vec<u8> {
    let mut b = vec![0x00];
    b.extend_from_slice(&DC12_BITS);
    b.extend_from_slice(&DC12_VALS);
    b.push(0x10);
    b.extend_from_slice(&AC_BITS);
    b.extend_from_slice(&AC_VALS);
    b
}

#[test]
fn dc_category_above_the_precision_warns() {
    let mut v = frame_with(0xC0, 16, 8, 1, 0, &dqt8(&qtable()), &dht_dc12());
    v.extend(scan_header(&[1], 0, 63, 0));
    let mut bw = BitWriter::new();
    // A difference of 2100 (category 12), then back by 2100 + 10.
    put_diff_with(&mut bw, &DC12_BITS, &DC12_VALS, 2100);
    let (eob, eob_len) = code_for(&AC_BITS, &AC_VALS, 0x00);
    bw.put(eob, eob_len);
    put_diff_with(&mut bw, &DC12_BITS, &DC12_VALS, -2090);
    bw.put(eob, eob_len);
    v.extend(bw.finish());
    v.extend_from_slice(&[0xFF, 0xD9]);
    let (px, w) = recover(&v);
    assert_eq!(w, [Warning::InvalidCoefficient]);
    // Decoded as read: the second block is DC 10.
    assert!(px[8..16].iter().all(|&s| s == 138), "{:?}", &px[..16]);
    match strict_error(&v) {
        Error::Format(m) => assert!(m.contains("out of range"), "{m}"),
        e => panic!("{e:?}"),
    }
}

#[test]
fn ac_run_past_the_end_of_the_block_warns() {
    // AC symbols: 0x01 (a 1), EOB, and 0x21 (two zeros, then a 1).
    const AC3_BITS: [u8; 16] = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const AC3_VALS: [u8; 3] = [0x01, 0x00, 0x21];
    let mut dht_body = vec![0x00];
    dht_body.extend_from_slice(&DC_BITS);
    dht_body.extend_from_slice(&DC_VALS);
    dht_body.push(0x10);
    dht_body.extend_from_slice(&AC3_BITS);
    dht_body.extend_from_slice(&AC3_VALS);
    let mut v = frame_with(0xC0, 8, 8, 1, 0, &dqt8(&qtable()), &dht_body);
    v.extend(scan_header(&[1], 0, 63, 0));
    let mut bw = BitWriter::new();
    put_diff(&mut bw, 0);
    // Coefficients 1..=62, then a run of two zeros that ends past 63.
    let (one, one_len) = code_for(&AC3_BITS, &AC3_VALS, 0x01);
    for _ in 0..62 {
        bw.put(one, one_len);
        bw.put(1, 1);
    }
    let (run, run_len) = code_for(&AC3_BITS, &AC3_VALS, 0x21);
    bw.put(run, run_len);
    bw.put(1, 1);
    v.extend(bw.finish());
    v.extend_from_slice(&[0xFF, 0xD9]);
    let (_, w) = recover(&v);
    assert!(w.contains(&Warning::InvalidCoefficient), "{w:?}");
    let _ = strict_error(&v);
}

#[test]
fn valid_streams_raise_no_invalid_coefficient() {
    for l in layouts(4) {
        let (_, w) = recover(&l.clean());
        assert!(w.is_empty(), "{w:?}");
    }
}

// ---------------------------------------------------------------------------
// 5. Concealment::CarryDc.
// ---------------------------------------------------------------------------

fn luma_with(data: &[u8], concealment: Concealment, single: bool) -> (Plane, Vec<Warning>) {
    let mut d = Decoder::new(data);
    d.set_single_threaded(single);
    d.set_concealment(concealment);
    let p = d.decode_planar().unwrap();
    let c = &p.components[0];
    let mut out = Vec::new();
    for y in 0..c.height {
        out.extend_from_slice(&c.data[y * c.stride..y * c.stride + c.width]);
    }
    ((out, c.width), d.warnings().to_vec())
}

#[test]
fn carry_dc_changes_nothing_on_a_valid_stream() {
    for dri in [0, 4] {
        for l in layouts(dri) {
            let data = l.clean();
            for single in [true, false] {
                assert_eq!(
                    luma_with(&data, Concealment::CarryDc, single),
                    luma_with(&data, Concealment::Grey, single)
                );
            }
            let (a, _) = decode_with(&data, false, Concealment::CarryDc);
            let (b, _) = decode_with(&data, false, Concealment::Grey);
            assert_eq!(a.unwrap(), b.unwrap());
        }
    }
    for f in [
        "tests/fixtures/progressive_libjpeg.jpg",
        "tests/fixtures/solid_cmyk_adobe.jpg",
    ] {
        let data = std::fs::read(f).unwrap();
        let (a, wa) = decode_with(&data, false, Concealment::CarryDc);
        let (b, wb) = decode_with(&data, false, Concealment::Grey);
        assert_eq!((a.unwrap(), wa), (b.unwrap(), wb), "{f}");
    }
}

/// A stream cut in the middle of its only segment. `Grey` decodes the MCU in
/// which the data ran out from the zero fill and leaves the rest mid-grey, as
/// libjpeg-turbo does. `CarryDc` keeps what the real bits of that MCU gave
/// (here, with DC-only blocks, its DC if the whole DC code arrived) and fills
/// the rest of the segment flat at the last good DC.
#[test]
fn carry_dc_fills_a_truncated_segment_with_the_last_good_dc() {
    for l in layouts(0) {
        let data = l.clean();
        let clean = l.decode(&data);
        let cut = &data[..l.hdr.len() + l.segs[0].len() / 2];
        for single in [true, false] {
            let (grey, wg) = luma_with(cut, Concealment::Grey, single);
            let (carry, wc) = luma_with(cut, Concealment::CarryDc, single);
            assert_eq!(wg, wc, "same warnings either way");
            let first_grey = (0..l.mcus)
                .find(|&k| block(&grey, k).iter().all(|&s| s == 128))
                .expect("a grey MCU");
            let failing = first_grey - 1;
            for k in 0..failing {
                assert_eq!(block(&carry, k), block(&clean, k), "MCU {k} before the cut");
            }
            // Flat at the failing MCU's own DC, or at the one before it.
            let fill = block(&carry, failing)[0];
            assert!(
                [luma_dc(failing), luma_dc(failing - 1)]
                    .map(|d| (128 + d) as u8)
                    .contains(&fill),
                "ncomp={} MCU {failing}: {:?}",
                l.ncomp,
                block(&carry, failing)
            );
            for k in failing..l.mcus {
                assert!(
                    block(&carry, k).iter().all(|&s| s == fill),
                    "ncomp={} MCU {k}: want flat {fill}, got {:?}",
                    l.ncomp,
                    block(&carry, k)
                );
            }
        }
    }
}

/// A bad Huffman code is read as libjpeg-turbo reads it under either
/// concealment: symbol 0, then on. (Ending the segment at a bad code instead,
/// as zune-jpeg does, was measured and dropped: some encoders emit a benign
/// one that libjpeg-turbo decodes straight through.) With seventeen 1-bits
/// where an EOB belongs, both decode the clean picture.
#[test]
fn carry_dc_reads_a_bad_code_as_libjpeg_does() {
    for l in layouts(4) {
        let clean = l.decode(&l.clean());
        let mut segs = l.segs.clone();
        // Segment 20 (MCUs 80..84): MCU 81's luma EOB replaced by a bad code.
        let (eob, eob_len) = code_for(&AC_BITS, &AC_VALS, 0x00);
        let mut bw = BitWriter::new();
        let mut pred = 0;
        for m in 80..84 {
            put_diff(&mut bw, luma_dc(m) - pred);
            pred = luma_dc(m);
            if m == 81 {
                bw.put(0x1FFFF, 17);
            } else {
                bw.put(eob, eob_len);
            }
            for _ in 1..l.ncomp {
                put_block(&mut bw, 0);
            }
        }
        segs[20] = bw.finish();
        let data = assemble(&l.hdr, &segs, rst);
        for single in [true, false] {
            let (carry, w) = luma_with(&data, Concealment::CarryDc, single);
            let (grey, wg) = luma_with(&data, Concealment::Grey, single);
            assert_eq!(w, [Warning::BadHuffmanCode], "ncomp={}", l.ncomp);
            assert_eq!((&carry, &w), (&grey, &wg));
            assert_eq!(carry, clean);
        }
    }
}

/// Concealment never makes strict mode accept anything.
#[test]
fn strict_mode_ignores_concealment() {
    let l = Layout::new(3, 0);
    let data = l.clean();
    let cut = &data[..l.hdr.len() + l.segs[0].len() / 2];
    assert!(matches!(
        decode_with(cut, true, Concealment::CarryDc).0,
        Err(Error::UnexpectedEof)
    ));
}

/// Truncated progressive file: `CarryDc` opens what `Grey` opens, with the
/// same warnings, at every cut.
#[test]
fn carry_dc_on_truncated_progressive_streams() {
    let data = std::fs::read("tests/fixtures/progressive_libjpeg.jpg").unwrap();
    for pct in [20, 35, 50, 65, 80, 95] {
        let cut = &data[..data.len() * pct / 100];
        let (a, wa) = decode_with(cut, false, Concealment::CarryDc);
        let (b, wb) = decode_with(cut, false, Concealment::Grey);
        assert_eq!(a.is_ok(), b.is_ok(), "{pct}%");
        assert_eq!(wa, wb, "{pct}%");
    }
}

/// Freehold's `033-flip1`: a bit flip in the DHT turned the AC symbol of the
/// end-of-block code from 0x00 into 0x40, an EOB run, which only progressive
/// AC scans may use. libjpeg-turbo's sequential decoder reads any such symbol
/// as a plain end of block (no run bits), so the picture is unharmed; this
/// decoder used to read four run bits and skip the next blocks.
#[test]
fn eob_run_symbol_in_a_sequential_scan_is_a_plain_end_of_block() {
    let l = Layout::new(3, 0);
    let clean = l.clean();
    let dht_at = clean.windows(2).position(|w| w == [0xFF, 0xC4]).unwrap();
    // The AC table's two values follow its 16 counts: [0x01, 0x00].
    let ac_vals = dht_at + 4 + 1 + 16 + DC_VALS.len() + 1 + 16;
    assert_eq!(&clean[ac_vals..ac_vals + 2], &AC_VALS);
    let mut damaged = clean.clone();
    damaged[ac_vals + 1] = 0x40;
    let (want, w) = recover(&clean);
    assert!(w.is_empty());
    let (got, w) = recover(&damaged);
    assert_eq!(got, want);
    assert_eq!(w, [Warning::InvalidCoefficient]);
    let _ = strict_error(&damaged);
}

/// Freehold's `015-flip4`: a bit flip turned the chroma AC table's DHT marker
/// into data, so its segment was skipped as extraneous bytes and the scan
/// names a table no DHT defined. libjpeg-turbo falls back to the Annex K.3
/// standard table for slots 0 and 1, as Motion-JPEG frames need; so does the
/// recovering decoder, and says so. (This stream was coded with its own AC
/// table, so the data decodes out of step under the standard one; the point
/// is that the image opens, and that the substitution is reported.)
#[test]
fn missing_huffman_table_falls_back_to_the_standard_one() {
    let l = Layout::new(1, 0);
    let clean = l.clean();
    let dht_at = clean.windows(2).position(|w| w == [0xFF, 0xC4]).unwrap();
    let len = usize::from(u16::from_be_bytes([clean[dht_at + 2], clean[dht_at + 3]]));
    let mut damaged = clean[..dht_at].to_vec();
    damaged.extend_from_slice(&clean[dht_at + 2 + len..]);
    let (_, w) = recover(&damaged);
    assert_eq!(w.first(), Some(&Warning::DefaultHuffmanTable), "{w:?}");
    match strict_error(&damaged) {
        Error::Format(m) => assert!(m.contains("no DHT defines"), "{m}"),
        e => panic!("{e:?}"),
    }
}
