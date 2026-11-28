use alloc::boxed::Box;
use alloc::fmt;
use alloc::string::String;
use alloc::vec::Vec;
use core::error::Error as CoreError;
use core::result;
#[cfg(feature = "std")]
use std::io::Error as IoError;

use crate::decode::ColorTransform;

pub type Result<T> = result::Result<T, Error>;

/// An enumeration over JPEG features (currently) unsupported by this library.
///
/// Support for features listed here may be included in future versions of this library.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum UnsupportedFeature {
    /// Hierarchical JPEG.
    Hierarchical,
    /// Lossless JPEG using arithmetic entropy coding (SOF11). Arithmetic-coded
    /// DCT frames (SOF9, SOF10) are supported.
    ArithmeticEntropyCoding,
    /// Sample precision in bits. 8 and 12 bits are supported in DCT frames, 2 to 16 in lossless ones;
    /// [`Decoder::decode_planar`](crate::decode::Decoder::decode_planar) returns 8-bit planes only.
    SamplePrecision(u8),
    /// Number of components in an image. 1, 3 and 4 components are currently supported, and 2 in
    /// lossless frames.
    ComponentCount(u8),
    /// An image can specify a zero height in the frame header and use the DNL (Define Number of
    /// Lines) marker at the end of the first scan to define the number of lines in the frame.
    DNL,
    /// Subsampling ratio.
    SubsamplingRatio,
    /// A subsampling ratio not representable as an integer.
    NonIntegerSubsamplingRatio,
    /// Colour transform
    ColorTransform(ColorTransform),
}

/// Errors that can occur while decoding a JPEG image.
#[derive(Debug)]
pub enum Error {
    /// The image is not formatted properly. The string contains detailed information about the
    /// error.
    Format(String),
    /// The image makes use of a JPEG feature not (currently) supported by this library.
    Unsupported(UnsupportedFeature),
    /// An I/O error occurred while decoding the image.
    #[cfg(feature = "std")]
    Io(IoError),
    /// The data ended before there was an image to show: inside the headers,
    /// or before the first scan had any data. Raised in place of an
    /// `Io(UnexpectedEof)` on every path, with or without `std`, so a
    /// receiver can tell a truncated frame from a corrupt one.
    ///
    /// Data that ends later than that is decoded as far as it goes and
    /// reported as [`Warning::Truncated`] -- unless the decoder is strict
    /// ([`Decoder::set_strict`](crate::decode::Decoder::set_strict)), in which
    /// case it is this error wherever the data ends short of the
    /// end-of-image marker.
    UnexpectedEof,
    /// An internal error occurred while decoding the image.
    Internal(Box<dyn CoreError + Send + Sync + 'static>), //TODO: not used, can be removed with the next version bump
}

/// A defect the decoder recovered from instead of refusing the image.
///
/// By default the decoder recovers a damaged or incomplete JPEG the way
/// libjpeg-turbo does: it decodes what is there, fills what is not, and goes
/// on. libjpeg-turbo reports each such recovery as a warning; so does this
/// decoder, through [`Decoder::warnings`](crate::decode::Decoder::warnings).
/// A decode that returns `Ok` with no warnings read a complete, well-formed
/// stream. [`Decoder::set_strict`](crate::decode::Decoder::set_strict) turns
/// every one of these into an [`Error`] instead.
///
/// Each kind is reported at most once per decode, however often it occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Warning {
    /// The data ended before the image was complete: a download cut short, a
    /// crashed write. (Data that ends after a complete image, missing only
    /// its end-of-image marker, is [`Warning::MissingEoi`] since 0.5.2.) The
    /// image is decoded as if an EOI followed the last byte, and whatever was
    /// not reached is filled (see
    /// [`Decoder::warnings`](crate::decode::Decoder::warnings) for how).
    /// libjpeg-turbo: "Premature end of JPEG file".
    Truncated,
    /// An entropy-coded segment ran out of data (it ended at a marker, or at
    /// the end of the data) before all of its MCUs were decoded. The rest of
    /// the segment is uniform grey, or left as earlier scans had it in a
    /// progressive image. Also raised when only the scan's last MCU is short:
    /// that MCU is finished from zero bits, as in libjpeg-turbo, so nothing
    /// else changes. libjpeg-turbo: "Corrupt JPEG data: premature end of data
    /// segment".
    SegmentEndedEarly,
    /// A bit sequence that is no code of the scan's Huffman table. It reads as
    /// symbol 0 and decoding continues, out of step until the next restart
    /// marker (or the end of the scan). libjpeg-turbo: "Corrupt JPEG data:
    /// bad Huffman code".
    BadHuffmanCode,
    /// The marker at a restart boundary was not the restart marker due there;
    /// the decoder resynchronised as libjpeg-turbo's `jpeg_resync_to_restart`
    /// does. libjpeg-turbo: "Corrupt JPEG data: found marker 0x.. instead of
    /// RSTn".
    RestartMarkerMismatch,
    /// Bytes that belong to no marker segment and no scan were skipped while
    /// looking for a marker. libjpeg-turbo: "Corrupt JPEG data: N extraneous
    /// bytes before marker 0x..".
    ExtraneousBytes,
    /// The image ended with no scan data at all for a component. Its plane is
    /// uniform mid-grey, which is what libjpeg-turbo outputs for it.
    MissingScan,
    /// An arithmetic-coded coefficient ran past the end of its block or out of
    /// range. Nothing more of the segment is decoded, up to the next restart
    /// marker (or the end of the scan). libjpeg-turbo: "Corrupt JPEG data: bad
    /// arithmetic code".
    BadArithmeticCode,
    /// A sequential scan's header gave a spectral selection or successive
    /// approximation (Ss, Se, Ah, Al) other than the 0, 63, 0, 0 a sequential
    /// scan must have. The scan is decoded as if it had them, as libjpeg-turbo
    /// does. libjpeg-turbo: "Invalid SOS parameters for sequential JPEG".
    InvalidScanParameters,
    /// A marker segment of a kind no baseline, extended, progressive or
    /// lossless process uses (RESn, JPGn, or a hierarchical DHP/EXP after a
    /// non-hierarchical frame header) was skipped by its declared length.
    /// Such a marker is almost always a damaged byte of a known one.
    /// libjpeg-turbo refuses the image instead ("Unsupported marker type");
    /// zune-jpeg skips the segment, and so does this decoder.
    UnknownMarker,
    /// The entropy-coded data held a value no valid stream of the image's
    /// precision can hold: a magnitude category above 11 (15 for 12-bit
    /// samples), a run of zeros past the end of the block, or an end-of-band
    /// run in a sequential scan. The value is decoded as read, as
    /// libjpeg-turbo does (it does not warn): the data is damaged, and nothing
    /// else would reveal it.
    InvalidCoefficient,
    /// A scan used a Huffman table (slot 0 or 1) that no DHT segment defined,
    /// and the decoder used the standard table of Annex K.3 in its place, as
    /// libjpeg-turbo does without a word (Motion-JPEG frames omit their
    /// tables). Outside an AVI1 Motion-JPEG stream, where it is not reported,
    /// the table was most likely lost to damage.
    DefaultHuffmanTable,
    /// The data ended after the image was complete: every scan the image
    /// needs was decoded in full from real data, and only what follows it --
    /// the end-of-image marker, perhaps trailing segments -- is missing. Every
    /// pixel is decoded. Raised in place of [`Warning::Truncated`], which
    /// libjpeg-turbo reports for this too ("Premature end of JPEG file"), and
    /// an error ([`Error::UnexpectedEof`]) in strict mode, as before. An
    /// arithmetic-coded image, whose decoder cannot tell the end of its data
    /// from coded zeros, still reports `Truncated`.
    MissingEoi,
}

/// What a [`Warning`] says about the pixels a decode returned. See
/// [`Warning::class`].
///
/// The three classes and the warnings in each:
///
/// | class | meaning | warnings |
/// |---|---|---|
/// | [`Concealed`](Self::Concealed) | some pixels are stand-ins, not decoded from coded data | `Truncated`, `SegmentEndedEarly`, `BadHuffmanCode`, `BadArithmeticCode`, `RestartMarkerMismatch`, `MissingScan` |
/// | [`Damaged`](Self::Damaged) | every pixel is decoded from coded data, but data or a table it was decoded with is known to be damaged or substituted, so pixels may be wrong | `InvalidCoefficient`, `DefaultHuffmanTable`, `UnknownMarker` |
/// | [`Harmless`](Self::Harmless) | the stream broke the format, but nothing the pixels are decoded from was changed | `ExtraneousBytes`, `InvalidScanParameters`, `MissingEoi` |
///
/// [`Decoder::is_complete`](crate::decode::Decoder::is_complete) is false
/// exactly when a `Concealed` warning was raised;
/// [`Decoder::has_damage`](crate::decode::Decoder::has_damage) when a
/// `Concealed` or `Damaged` one was. A warning kind added in a later version
/// is classified when it is added; a caller that classifies kinds itself
/// should treat one it does not know as `Concealed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WarningClass {
    /// Some pixels did not come from coded data: the fill below a cut, the
    /// rest of a segment whose data ran out, a symbol substituted for a bad
    /// code (and what decodes out of step after it), a segment lost at a
    /// restart boundary, a component with no scan.
    Concealed,
    /// Every pixel came from coded data, but that data is known to be damaged
    /// (a value no valid stream holds), or was decoded with a table the stream
    /// did not define (the standard one, in place of a lost DHT), or a marker
    /// segment was lost (skipped as an unknown marker). The pixels may differ
    /// from those of the undamaged file.
    Damaged,
    /// The stream is irregular, but nothing the pixels are decoded from was
    /// changed: bytes between segments that belong to none (a scan's own data
    /// is never counted here), scan header fields a sequential scan does not
    /// use, a missing end-of-image marker. Every pixel is what an intact file
    /// gives. (One limit, met only with damage: a progressive scan whose
    /// marker was destroyed outright leaves nothing but stray bytes behind,
    /// and its refinement is then missing without anything else to say so.)
    Harmless,
}

impl Warning {
    /// The class of this warning: whether pixels are stand-ins, decoded from
    /// damaged data, or untouched. See [`WarningClass`] for the table.
    pub fn class(&self) -> WarningClass {
        // No wildcard: a new kind must be classified when it is added.
        match self {
            Warning::Truncated
            | Warning::SegmentEndedEarly
            | Warning::BadHuffmanCode
            | Warning::BadArithmeticCode
            | Warning::RestartMarkerMismatch
            | Warning::MissingScan => WarningClass::Concealed,
            Warning::InvalidCoefficient | Warning::DefaultHuffmanTable | Warning::UnknownMarker => {
                WarningClass::Damaged
            }
            Warning::ExtraneousBytes | Warning::InvalidScanParameters | Warning::MissingEoi => {
                WarningClass::Harmless
            }
        }
    }

    /// Whether some pixels are stand-ins, not decoded from coded data:
    /// `class() == WarningClass::Concealed`.
    pub fn conceals_pixels(&self) -> bool {
        self.class() == WarningClass::Concealed
    }

    /// Whether the pixels may differ from those of the undamaged file: the
    /// class is `Concealed` or `Damaged`.
    pub fn may_alter_pixels(&self) -> bool {
        self.class() != WarningClass::Harmless
    }
}

impl Warning {
    /// The error this warning is in strict mode. A truncated stream is
    /// [`Error::UnexpectedEof`], as it was before the decoder could recover
    /// one, so a receiver can still tell "more data may come" from "corrupt".
    pub(crate) fn into_error(self) -> Error {
        match self {
            Warning::Truncated | Warning::MissingEoi => Error::UnexpectedEof,
            Warning::BadHuffmanCode => Error::Format("failed to decode huffman code".into()),
            other => Error::Format(alloc::format!("{}", other)),
        }
    }
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match *self {
            Warning::Truncated => "premature end of JPEG data",
            Warning::SegmentEndedEarly => "premature end of data segment",
            Warning::BadHuffmanCode => "bad Huffman code",
            Warning::BadArithmeticCode => "bad arithmetic code",
            Warning::RestartMarkerMismatch => "restart marker missing or out of sequence",
            Warning::ExtraneousBytes => "extraneous bytes before marker",
            Warning::MissingScan => "no scan data for a component",
            Warning::InvalidScanParameters => "invalid SOS parameters for sequential JPEG",
            Warning::UnknownMarker => "unsupported marker segment skipped",
            Warning::InvalidCoefficient => "coefficient out of range for the sample precision",
            Warning::DefaultHuffmanTable => "undefined Huffman table replaced by the standard one",
            Warning::MissingEoi => "end-of-image marker missing after a complete image",
        })
    }
}

/// The warnings of one decode, and whether they are errors instead.
#[derive(Debug, Default)]
pub(crate) struct Warnings {
    list: Vec<Warning>,
    pub(crate) strict: bool,
}

impl Warnings {
    /// Record `warning` (once per kind), or fail with it in strict mode.
    #[cold]
    pub(crate) fn raise(&mut self, warning: Warning) -> Result<()> {
        if self.strict {
            return Err(warning.into_error());
        }
        if !self.list.contains(&warning) {
            self.list.push(warning);
        }
        Ok(())
    }

    pub(crate) fn as_slice(&self) -> &[Warning] {
        &self.list
    }

    pub(crate) fn clear(&mut self) {
        self.list.clear();
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            Error::Format(ref desc) => write!(f, "invalid JPEG format: {}", desc),
            Error::Unsupported(ref feat) => write!(f, "unsupported JPEG feature: {:?}", feat),
            #[cfg(feature = "std")]
            Error::Io(ref err) => err.fmt(f),
            Error::UnexpectedEof => write!(f, "unexpected end of JPEG data"),
            Error::Internal(ref err) => err.fmt(f),
        }
    }
}

impl CoreError for Error {
    fn source(&self) -> Option<&(dyn CoreError + 'static)> {
        match *self {
            #[cfg(feature = "std")]
            Error::Io(ref err) => Some(err),
            Error::Internal(ref err) => Some(&**err),
            _ => None,
        }
    }
}

#[cfg(feature = "std")]
impl From<IoError> for Error {
    fn from(err: IoError) -> Error {
        Error::Io(err)
    }
}
