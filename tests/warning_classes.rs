//! The class of every warning kind, and what `Decoder::is_complete` and
//! `Decoder::has_damage` report for a stream of each class.

mod stream_builder;

use rusty_jpeg::decode::{Decoder, Warning, WarningClass};
use stream_builder::*;

/// The table in the `WarningClass` docs, kind by kind.
const TABLE: [(Warning, WarningClass); 12] = [
    (Warning::Truncated, WarningClass::Concealed),
    (Warning::SegmentEndedEarly, WarningClass::Concealed),
    (Warning::BadHuffmanCode, WarningClass::Concealed),
    (Warning::BadArithmeticCode, WarningClass::Concealed),
    (Warning::RestartMarkerMismatch, WarningClass::Concealed),
    (Warning::MissingScan, WarningClass::Concealed),
    (Warning::InvalidCoefficient, WarningClass::Damaged),
    (Warning::DefaultHuffmanTable, WarningClass::Damaged),
    (Warning::UnknownMarker, WarningClass::Damaged),
    (Warning::ExtraneousBytes, WarningClass::Harmless),
    (Warning::InvalidScanParameters, WarningClass::Harmless),
    (Warning::MissingEoi, WarningClass::Harmless),
];

#[test]
fn every_warning_kind_has_its_documented_class() {
    for (warning, class) in TABLE {
        assert_eq!(warning.class(), class, "{warning:?}");
        assert_eq!(
            warning.conceals_pixels(),
            class == WarningClass::Concealed,
            "{warning:?}"
        );
        assert_eq!(
            warning.may_alter_pixels(),
            class != WarningClass::Harmless,
            "{warning:?}"
        );
    }
}

fn decoded(data: &[u8]) -> Decoder<&[u8]> {
    let mut d = Decoder::new(data);
    d.set_single_threaded(true);
    d.decode().unwrap();
    d
}

/// (is_complete, has_damage) after decoding `data`, and its warnings.
fn state(data: &[u8]) -> ((bool, bool), Vec<Warning>) {
    let d = decoded(data);
    ((d.is_complete(), d.has_damage()), d.warnings().to_vec())
}

#[test]
fn complete_and_damage_follow_the_classes() {
    let l = Layout::new(1, 0);
    let clean = l.clean();

    // No warning: complete, undamaged.
    assert_eq!(state(&clean), ((true, false), vec![]));

    // Only the EOI missing: harmless.
    assert_eq!(
        state(&clean[..clean.len() - 2]),
        ((true, false), vec![Warning::MissingEoi])
    );

    // Stray bytes between segments: harmless.
    let sos = clean.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    let mut stray = clean[..sos].to_vec();
    stray.extend_from_slice(&[0x12, 0x34, 0x56]);
    stray.extend_from_slice(&clean[sos..]);
    assert_eq!(
        state(&stray),
        ((true, false), vec![Warning::ExtraneousBytes])
    );

    // A reserved marker segment, skipped: decoded, but damaged.
    let mut reserved = clean[..sos].to_vec();
    segment(&mut reserved, 0x9B, &[0; 4]);
    reserved.extend_from_slice(&clean[sos..]);
    assert_eq!(
        state(&reserved),
        ((true, true), vec![Warning::UnknownMarker])
    );

    // Cut inside the scan: stand-in fill.
    let cut = &clean[..l.hdr.len() + l.segs[0].len() / 2];
    let ((complete, damage), w) = state(cut);
    assert!(!complete && damage, "{w:?}");
    assert!(w.contains(&Warning::Truncated));
    assert!(decoded(cut).is_truncated());
}

/// `MissingEoi` with all of `FF D9` gone or only its `D9`; a cut that
/// reaches the scan's data is `Truncated`.
#[test]
fn eoi_only_is_told_apart_from_a_cut() {
    for l in [Layout::new(1, 4), Layout::new(3, 0)] {
        let clean = l.clean();
        for missing in [1, 2] {
            let (s, w) = state(&clean[..clean.len() - missing]);
            assert_eq!((s, w), ((true, false), vec![Warning::MissingEoi]));
        }
        let half = &clean[..clean.len() / 2 + l.hdr.len() / 2];
        let (s, w) = state(half);
        assert!(w.contains(&Warning::Truncated) && !s.0, "{w:?}");
    }
}
