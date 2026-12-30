use crate::decode::arith::Conditioning;
use crate::decode::error::{Error, Result, UnsupportedFeature, Warning, Warnings};
use crate::decode::huffman::{
    fill_default_mjpeg_tables, HuffmanDecoder, HuffmanTable, AC_EOB, FAST_BITS,
};
use crate::decode::marker::Marker;
use crate::decode::parser::{
    parse_app, parse_com, parse_dac, parse_dht, parse_dqt, parse_dri, parse_sof, parse_sos,
    skip_segment, AdobeColorTransform, AppData, CodingProcess, Component, Dimensions,
    EntropyCoding, FrameInfo, IccChunk, ScanInfo,
};
use crate::decode::read_u8;
use crate::decode::upsampler::Upsampler;
use crate::decode::worker::{
    compute_image_parallel, PreferWorkerKind, RowData, Worker, WorkerScope,
};
use crate::decode::Source;
use alloc::borrow::ToOwned;
use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec::Vec;
use alloc::{format, vec};
use core::cmp;
use core::mem;
use core::ops::Range;

pub const MAX_COMPONENTS: usize = 4;

mod arithmetic;
mod lossless;
mod smoothing;
mod twelve;
use self::lossless::{compute_image_lossless, convert_to_u8};
use self::smoothing::{Grid, Progression};

#[rustfmt::skip]
pub(crate) static UNZIGZAG: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// An enumeration over combinations of color spaces and bit depths a pixel can have.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PixelFormat {
    /// Luminance (grayscale), 8 bits
    L8,
    /// Luminance (grayscale), 16 bits
    L16,
    /// RGB, 8 bits per channel
    RGB24,
    /// CMYK, 8 bits per channel
    CMYK32,
}

impl PixelFormat {
    /// Determine the size in bytes of each pixel in this format
    pub fn pixel_bytes(&self) -> usize {
        match self {
            PixelFormat::L8 => 1,
            PixelFormat::L16 => 2,
            PixelFormat::RGB24 => 3,
            PixelFormat::CMYK32 => 4,
        }
    }
}

/// How the recovering decoder fills the undecodable rest of a damaged
/// entropy-coded segment. See [`Decoder::set_concealment`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Concealment {
    /// libjpeg-turbo's: the rest of the segment is left as zero coefficients,
    /// uniform mid-grey in a sequential image (or unchanged from earlier
    /// scans in a progressive one).
    #[default]
    Grey,
    /// Each block of the rest of the segment is flat, at the DC value its
    /// component last decoded before the data ran out: the colour of the
    /// last good block instead of mid-grey, as a decoder that carries its DC
    /// predictor on through the missing data shows it. Not what libjpeg-turbo
    /// outputs. It helps most where the missing part continues the colours
    /// above it (a stray marker inside a flat area: Freehold's `030-flip4`,
    /// 20.6 dB grey, 36.5 dB carried) and can be worse than grey where it does
    /// not, so it is opt-in. Only Huffman-coded DCT scans are affected:
    /// arithmetic-coded and lossless ones fill as `Grey` does.
    CarryDc,
}

/// Represents metadata of an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageInfo {
    /// The width of the image, in pixels.
    pub width: u16,
    /// The height of the image, in pixels.
    pub height: u16,
    /// The pixel format of the image.
    pub pixel_format: PixelFormat,
    /// The coding process of the image.
    pub coding_process: CodingProcess,
}

/// The frame header of an image: what [`ImageInfo`] says, for every layout the
/// decoder reads, and how its samples are output.
///
/// [`ImageInfo`] cannot say that samples are wider than 8 bits (its
/// [`PixelFormat`] only does for one component) and has no format at all for
/// the two components of a lossless DNG tile.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FrameHeader {
    /// The width of the output, in pixels.
    pub width: u16,
    /// The height of the output, in pixels.
    pub height: u16,
    /// Components per pixel, interleaved in the output: 1, 3 or 4, or 2 in a
    /// lossless image.
    pub components: u8,
    /// Bits per sample. Samples are output unscaled, in `0..2^precision`.
    pub precision: u8,
    /// The coding process of the image.
    pub coding_process: CodingProcess,
    /// Arithmetic rather than Huffman entropy coding.
    pub arithmetic_coding: bool,
}

impl FrameHeader {
    /// Bytes per sample in what [`Decoder::decode`] returns: 1 for 8-bit
    /// images, otherwise 2, in native byte order.
    pub fn bytes_per_sample(&self) -> usize {
        if self.precision == 8 {
            1
        } else {
            2
        }
    }
}

/// Describes the colour transform to apply before binary data is returned
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorTransform {
    /// No transform should be applied and the data is returned as-is.
    None,
    /// Unknown colour transformation
    Unknown,
    /// Grayscale transform should be applied (expects 1 channel)
    Grayscale,
    /// RGB transform should be applied.
    RGB,
    /// YCbCr transform should be applied.
    YCbCr,
    /// CMYK transform should be applied.
    CMYK,
    /// YCCK transform should be applied.
    YCCK,
    /// big gamut Y/Cb/Cr, bg-sYCC
    JcsBgYcc,
    /// big gamut red/green/blue, bg-sRGB
    JcsBgRgb,
}

/// What a scan leaves: the marker that ended it, and the planes of the
/// components it finished.
type ScanResult = Result<(Option<Marker>, Option<Vec<Vec<u8>>>)>;

/// JPEG decoder
pub struct Decoder<R> {
    reader: crate::decode::Buffered<R>,

    frame: Option<FrameInfo>,
    dc_huffman_tables: Vec<Option<HuffmanTable>>,
    ac_huffman_tables: Vec<Option<HuffmanTable>>,
    quantization_tables: [Option<Arc<[u16; 64]>>; 4],

    restart_interval: u16,

    adobe_color_transform: Option<AdobeColorTransform>,
    color_transform: Option<ColorTransform>,

    is_jfif: bool,
    is_mjpeg: bool,

    icc_markers: Vec<IccChunk>,

    exif_data: Option<Vec<u8>>,
    xmp_data: Option<Vec<u8>>,
    psir_data: Option<Vec<u8>>,

    // Used for progressive JPEGs.
    coefficients: Vec<Vec<i16>>,
    /// Per block of `coefficients`, which AC coefficients are non-zero: bit
    /// `k` is set exactly when the coefficient at ZIGZAG position `k` (1..=63)
    /// is non-zero. A refinement scan corrects every non-zero coefficient of
    /// its band and places each new one on the n-th ZERO after a run, so it
    /// needs both sets; with them it visits only the non-zero coefficients
    /// instead of walking every position of the band. (Bit 0, the DC, is
    /// never set: no AC band includes it.)
    nonzero: Vec<Vec<u64>>,
    // Bitmask of which coefficients has been completely decoded.
    coefficients_finished: [u64; MAX_COMPONENTS],
    // How precisely each component's low coefficients are known so far, for
    // smoothing a progressive image whose data ends early.
    progression: Progression,
    /// Per component: the zigzag positions some scan has coded to full
    /// precision (every scan's band, cleared again by a first scan with a
    /// point transform until a refinement brings it to `Al` = 0). All ones
    /// for every component means the image needs no further scan.
    coverage: [u64; MAX_COMPONENTS],

    // Maximum allowed size of decoded image buffer
    decoding_buffer_size_limit: usize,

    // Planar output (see `decode_planar`): a request flag and the place the
    // decode leaves its result, since the decode path itself returns Vec<u8>.
    planar_output: bool,
    planar_result: Option<PlanarImage>,

    // The same for `decode_u16`, for images whose samples are wider than 8 bits.
    u16_output: bool,
    u16_result: Option<Vec<u16>>,

    /// Arithmetic conditioning parameters (DAC).
    conditioning: Conditioning,
    /// For a frame that `renders_late`: the quantization table each component's
    /// first scan found (libjpeg's `latch_quant_tables`). A DQT between scans
    /// may replace it afterwards.
    latched_tables: [Option<Arc<[u16; 64]>>; MAX_COMPONENTS],

    /// Decode on the calling thread only. See [`set_single_threaded`].
    single_threaded: bool,

    /// How a damaged segment's undecodable remainder is filled. See
    /// [`set_concealment`](Self::set_concealment).
    concealment: Concealment,

    /// Output-plane allocations handed back by a previous decode.
    plane_pool: Vec<Vec<u8>>,

    /// What this decode recovered from, and whether to refuse instead. See
    /// [`warnings`](Self::warnings) and [`set_strict`](Self::set_strict).
    warnings: Warnings,
}

/// One decoded component plane, at its own (possibly subsampled) resolution.
///
/// `data` is block-aligned, so rows are `stride` bytes apart while only the
/// first `width` of each row are image samples. Reading it as
/// `data[y * stride .. y * stride + width]` avoids a repack copy.
#[derive(Debug, Clone)]
pub struct PlanarComponent {
    pub data: Vec<u8>,
    /// Distance between row starts, in bytes. `>= width`.
    pub stride: usize,
    pub width: usize,
    pub height: usize,
    /// This component's sampling factors as coded in the JPEG frame header.
    pub horizontal_sampling_factor: u8,
    pub vertical_sampling_factor: u8,
}

/// A decoded image as separate component planes — the output of
/// [`Decoder::decode_planar`].
#[derive(Debug, Clone)]
pub struct PlanarImage {
    /// One per component: 1 = grayscale, 3 = Y'CbCr, 4 = CMYK/YCCK.
    pub components: Vec<PlanarComponent>,
    pub width: u16,
    pub height: u16,
}

impl PlanarImage {
    fn from_components(
        components: &[Component],
        planes: Vec<Vec<u8>>,
        output_size: Dimensions,
    ) -> Result<PlanarImage> {
        if components.len() != planes.len() {
            return Err(Error::Format("component/plane count mismatch".to_owned()));
        }
        let out = components
            .iter()
            .zip(planes)
            .map(|(c, data)| PlanarComponent {
                // Same stride the interleaved path computes before it repacks.
                stride: usize::from(c.block_size.width) * c.dct_scale,
                width: usize::from(c.size.width),
                height: usize::from(c.size.height),
                horizontal_sampling_factor: c.horizontal_sampling_factor,
                vertical_sampling_factor: c.vertical_sampling_factor,
                data,
            })
            .collect::<Vec<_>>();

        for c in &out {
            // A short final row is fine (the last row needs only `width`), but
            // anything less than that is a malformed plane, not a crop.
            let need = c.stride * c.height.saturating_sub(1) + c.width;
            if c.height == 0 || c.width == 0 || c.data.len() < need {
                return Err(Error::Format(
                    "component plane smaller than its geometry".to_owned(),
                ));
            }
        }

        Ok(PlanarImage {
            components: out,
            width: output_size.width,
            height: output_size.height,
        })
    }

    /// Take the plane allocations back out, to feed
    /// [`Decoder::recycle_planes`]. Consumes the image.
    pub fn into_planes(self) -> Vec<Vec<u8>> {
        self.components.into_iter().map(|c| c.data).collect()
    }

    /// Chroma subsampling as `(horizontal, vertical)` luma samples per chroma
    /// sample — `(1,1)` 4:4:4, `(2,1)` 4:2:2, `(2,2)` 4:2:0 — or `None` when the
    /// image is not 3-component Y'CbCr.
    pub fn chroma_subsampling(&self) -> Option<(usize, usize)> {
        if self.components.len() != 3 {
            return None;
        }
        let maxh = self
            .components
            .iter()
            .map(|c| c.horizontal_sampling_factor)
            .max()?;
        let maxv = self
            .components
            .iter()
            .map(|c| c.vertical_sampling_factor)
            .max()?;
        let (cb, cr) = (&self.components[1], &self.components[2]);
        // Both chroma planes must agree, else it is not a layout we can name.
        if cb.horizontal_sampling_factor != cr.horizontal_sampling_factor
            || cb.vertical_sampling_factor != cr.vertical_sampling_factor
        {
            return None;
        }
        Some((
            usize::from(maxh / cb.horizontal_sampling_factor.max(1)),
            usize::from(maxv / cb.vertical_sampling_factor.max(1)),
        ))
    }
}

impl<R: Source> Decoder<R> {
    /// Creates a new `Decoder` using the reader `reader`.
    pub fn new(reader: R) -> Decoder<R> {
        Decoder {
            reader: crate::decode::Buffered::new(reader),
            frame: None,
            dc_huffman_tables: vec![None, None, None, None],
            ac_huffman_tables: vec![None, None, None, None],
            quantization_tables: [None, None, None, None],
            restart_interval: 0,
            adobe_color_transform: None,
            color_transform: None,
            is_jfif: false,
            is_mjpeg: false,
            icc_markers: Vec::new(),
            exif_data: None,
            xmp_data: None,
            psir_data: None,
            coefficients: Vec::new(),
            nonzero: Vec::new(),
            coefficients_finished: [0; MAX_COMPONENTS],
            progression: Progression::default(),
            coverage: [0; MAX_COMPONENTS],
            decoding_buffer_size_limit: usize::MAX,
            planar_output: false,
            planar_result: None,
            u16_output: false,
            u16_result: None,
            conditioning: Conditioning::default(),
            latched_tables: [None, None, None, None],
            single_threaded: false,
            concealment: Concealment::Grey,
            plane_pool: Vec::new(),
            warnings: Warnings::default(),
        }
    }

    /// What the last decode recovered from instead of refusing the image.
    ///
    /// Empty after a decode of a complete, well-formed stream. Otherwise the
    /// pixels returned are the decoder's best effort, built the way
    /// libjpeg-turbo builds them, and each [`Warning`] names one kind of
    /// repair (each kind is listed once, in the order first met):
    ///
    /// - [`Warning::Truncated`]: the data ended before the image was
    ///   complete. A baseline image is complete down to the MCU the data ran
    ///   out in and uniform grey below; a progressive image shows every block
    ///   at the precision the scans that did arrive gave it.
    ///   A stream cut right after its first scan header is all fill.
    /// - [`Warning::MissingEoi`]: the data ended after a complete image; only
    ///   the end-of-image marker (or what followed the last scan) is missing.
    ///
    /// Each kind has a [`WarningClass`](crate::decode::WarningClass): whether pixels are stand-ins,
    /// decoded from damaged data, or untouched.
    /// [`is_complete`](Self::is_complete) and [`has_damage`](Self::has_damage)
    /// sum them up.
    /// - [`Warning::SegmentEndedEarly`], [`Warning::BadHuffmanCode`],
    ///   [`Warning::BadArithmeticCode`], [`Warning::RestartMarkerMismatch`],
    ///   [`Warning::ExtraneousBytes`], [`Warning::MissingScan`],
    ///   [`Warning::InvalidCoefficient`]: damage inside the stream. How the
    ///   undecodable part of a segment is filled is
    ///   [`set_concealment`](Self::set_concealment)'s choice.
    /// - [`Warning::InvalidScanParameters`], [`Warning::UnknownMarker`],
    ///   [`Warning::DefaultHuffmanTable`]: damage in the headers, read past
    ///   as libjpeg-turbo (or, for an unknown marker, zune-jpeg) reads past
    ///   it.
    ///
    /// Arithmetic coding allows a segment to stop before its last MCU (the
    /// decoder supplies zero bytes), so a segment that a marker cuts short is
    /// not reported as [`Warning::SegmentEndedEarly`]: its remaining MCUs
    /// decode from those zeros, as in libjpeg-turbo.
    ///
    /// ```no_run
    /// # use rusty_jpeg::decode::{Decoder, Warning};
    /// # fn f(bytes: &[u8]) -> Result<(), rusty_jpeg::decode::Error> {
    /// let mut decoder = Decoder::new(bytes);
    /// let pixels = decoder.decode()?;
    /// if decoder.is_truncated() {
    ///     // the bottom of `pixels` is grey fill; the file was cut short
    /// } else if !decoder.warnings().is_empty() {
    ///     // decoded, but the stream was damaged
    /// }
    /// # Ok(()) }
    /// ```
    pub fn warnings(&self) -> &[Warning] {
        self.warnings.as_slice()
    }

    /// Whether the last decode reached the end of the data before the image
    /// was complete ([`Warning::Truncated`]), so part of it was filled rather
    /// than decoded. A file missing only what follows a complete image (its
    /// final `FF D9`, say) reports [`Warning::MissingEoi`] instead, and is
    /// not truncated in this sense (until 0.5.1 it was).
    pub fn is_truncated(&self) -> bool {
        self.warnings.as_slice().contains(&Warning::Truncated)
    }

    /// Whether every pixel of the last decode came from coded data: no
    /// warning of class [`WarningClass::Concealed`](crate::decode::WarningClass::Concealed) was raised. The stream
    /// may still have been irregular, or damaged in a way the pixels show
    /// ([`has_damage`](Self::has_damage)). With no warnings at all this is
    /// true, as it is for a strict decode that returned `Ok`.
    ///
    /// | `is_complete()` | `has_damage()` | the pixels |
    /// |---|---|---|
    /// | true | false | what the undamaged file gives (no warning, or only [`Harmless`](crate::decode::WarningClass::Harmless) ones) |
    /// | true | true | all decoded from coded data, some of it known damaged: may be wrong |
    /// | false | true | some are stand-ins (fill, or decoded out of step) |
    pub fn is_complete(&self) -> bool {
        !self
            .warnings
            .as_slice()
            .iter()
            .any(Warning::conceals_pixels)
    }

    /// Whether the pixels of the last decode may differ from those of the
    /// undamaged file: some warning is of class
    /// [`Concealed`](crate::decode::WarningClass::Concealed) or
    /// [`Damaged`](crate::decode::WarningClass::Damaged). See
    /// [`is_complete`](Self::is_complete) for how the two combine.
    pub fn has_damage(&self) -> bool {
        self.warnings
            .as_slice()
            .iter()
            .any(Warning::may_alter_pixels)
    }

    /// The warning for data that ended outside a scan's MCUs: `MissingEoi`
    /// when the image is complete -- every component has every coefficient
    /// at full precision from the scans decoded -- `Truncated` when a scan it
    /// still needs may have been cut off.
    fn end_of_data_warning(&self) -> Warning {
        let complete = self.frame.as_ref().is_some_and(|frame| {
            frame.entropy_coding == EntropyCoding::Huffman
                && (0..frame.components.len()).all(|i| self.coverage[i] == !0)
        });
        if complete {
            Warning::MissingEoi
        } else {
            Warning::Truncated
        }
    }

    /// Refuse a damaged or incomplete stream instead of recovering it.
    ///
    /// Off by default: the decoder then returns the pixels it could recover
    /// and lists what it repaired in [`warnings`](Self::warnings), as
    /// libjpeg-turbo returns an image and emits warnings. In strict mode every
    /// such [`Warning`] is an error at the point it would have been raised: a
    /// truncated stream is [`Error::UnexpectedEof`], anything else an
    /// [`Error::Format`]. `decode` returning `Ok` in strict mode therefore
    /// means the same as `Ok` with no warnings in the default mode.
    pub fn set_strict(&mut self, strict: bool) {
        self.warnings.strict = strict;
    }

    /// Choose how the recovering decoder fills the part of an entropy-coded
    /// segment it cannot decode: what follows the end of its data, up to the
    /// next restart marker or the end of the scan
    /// ([`Warning::SegmentEndedEarly`]).
    ///
    /// The default, [`Concealment::Grey`], is libjpeg-turbo's. The choice
    /// changes pixels only where that warning is raised: a complete,
    /// well-formed stream decodes the same either way, and so does a bad
    /// Huffman code, which both read as libjpeg-turbo does. Strict mode never
    /// fills anything.
    pub fn set_concealment(&mut self, concealment: Concealment) {
        self.concealment = concealment;
    }

    /// Colour transform to use when decoding the image. App segments relating to colour transforms
    /// will be ignored.
    pub fn set_color_transform(&mut self, transform: ColorTransform) {
        self.color_transform = Some(transform);
    }

    /// Set maximum buffer size allowed for decoded images
    pub fn set_max_decoding_buffer_size(&mut self, max: usize) {
        self.decoding_buffer_size_limit = max;
    }

    /// Returns metadata about the image.
    ///
    /// The returned value will be `None` until a call to either `read_info` or `decode` has
    /// returned `Ok`, and for a lossless image of two components, which no [`PixelFormat`]
    /// describes: see [`frame_header`](Self::frame_header), which also tells the sample precision.
    /// ([`PixelFormat::RGB24`] and [`PixelFormat::CMYK32`] name the components only: with more
    /// than 8 bits per sample the output has two bytes for each.)
    pub fn info(&self) -> Option<ImageInfo> {
        match self.frame {
            Some(ref frame) => {
                // The frame header is validated (1 to 4 components, precision
                // 2..=16) before a frame is stored.
                let pixel_format = match frame.components.len() {
                    1 => match frame.precision {
                        2..=8 => PixelFormat::L8,
                        9..=16 => PixelFormat::L16,
                        _ => return None,
                    },
                    3 => PixelFormat::RGB24,
                    4 => PixelFormat::CMYK32,
                    _ => return None,
                };

                Some(ImageInfo {
                    width: frame.output_size.width,
                    height: frame.output_size.height,
                    pixel_format,
                    coding_process: frame.coding_process,
                })
            }
            None => None,
        }
    }

    /// The frame header, for every image the decoder reads.
    ///
    /// The returned value will be `None` until a call to either `read_info` or `decode` has
    /// returned `Ok`.
    pub fn frame_header(&self) -> Option<FrameHeader> {
        self.frame.as_ref().map(|frame| FrameHeader {
            width: frame.output_size.width,
            height: frame.output_size.height,
            components: frame.components.len() as u8,
            precision: frame.precision,
            coding_process: frame.coding_process,
            arithmetic_coding: frame.entropy_coding == EntropyCoding::Arithmetic,
        })
    }

    /// Returns raw exif data, starting at the TIFF header, if the image contains any.
    ///
    /// The returned value will be `None` until a call to `decode` has returned `Ok`.    
    pub fn exif_data(&self) -> Option<&[u8]> {
        self.exif_data.as_deref()
    }

    /// Returns the raw XMP packet if there is any.
    ///
    /// The returned value will be `None` until a call to `decode` has returned `Ok`.
    pub fn xmp_data(&self) -> Option<&[u8]> {
        self.xmp_data.as_deref()
    }

    /// Returns the embeded icc profile if the image contains one.
    pub fn icc_profile(&self) -> Option<Vec<u8>> {
        let mut marker_present: [Option<&IccChunk>; 256] = [None; 256];
        let num_markers = self.icc_markers.len();
        if num_markers == 0 || num_markers >= 255 {
            return None;
        }
        // check the validity of the markers
        for chunk in &self.icc_markers {
            if usize::from(chunk.num_markers) != num_markers {
                // all the lengths must match
                return None;
            }
            if chunk.seq_no == 0 {
                return None;
            }
            if marker_present[usize::from(chunk.seq_no)].is_some() {
                // duplicate seq_no
                return None;
            } else {
                marker_present[usize::from(chunk.seq_no)] = Some(chunk);
            }
        }

        // assemble them together by seq_no failing if any are missing
        let mut data = Vec::new();
        // seq_no's start at 1
        for &chunk in marker_present.get(1..=num_markers)? {
            data.extend_from_slice(&chunk?.data);
        }
        Some(data)
    }

    /// Heuristic to avoid starting thread, synchronization if we expect a small amount of
    /// parallelism to be utilized.
    fn select_worker(frame: &FrameInfo, worker_preference: PreferWorkerKind) -> PreferWorkerKind {
        const PARALLELISM_THRESHOLD: u64 = 128 * 128;

        match worker_preference {
            PreferWorkerKind::Immediate => PreferWorkerKind::Immediate,
            // With one usable core, the worker thread only time-slices it
            // (see `usable_cores`).
            PreferWorkerKind::Multithreaded if crate::decode::worker::usable_cores() < 2 => {
                PreferWorkerKind::Immediate
            }
            PreferWorkerKind::Multithreaded => {
                let width: u64 = frame.output_size.width.into();
                let height: u64 = frame.output_size.height.into();
                if width * height > PARALLELISM_THRESHOLD {
                    PreferWorkerKind::Multithreaded
                } else {
                    PreferWorkerKind::Immediate
                }
            }
        }
    }

    /// Tries to read metadata from the image without decoding it.
    ///
    /// If successful, the metadata can be obtained using the `info` method.
    pub fn read_info(&mut self) -> Result<()> {
        WorkerScope::with(|worker| self.decode_internal(true, worker)).map(|_| ())
    }

    /// Configure the decoder to scale the image during decoding.
    ///
    /// This efficiently scales the image by the smallest supported scale
    /// factor that produces an image larger than or equal to the requested
    /// size in at least one axis. The currently implemented scale factors
    /// are 1/8, 1/4, 1/2 and 1.
    ///
    /// To generate a thumbnail of an exact size, pass the desired size and
    /// then scale to the final size using a traditional resampling algorithm.
    pub fn scale(&mut self, requested_width: u16, requested_height: u16) -> Result<(u16, u16)> {
        self.read_info()?;
        let frame = self.frame.as_mut().unwrap();
        let idct_size = crate::decode::idct::choose_idct_size(
            frame.image_size,
            Dimensions {
                width: requested_width,
                height: requested_height,
            },
        );
        frame.update_idct_size(idct_size)?;
        Ok((frame.output_size.width, frame.output_size.height))
    }

    /// Decodes the image and returns the decoded pixels if successful.
    ///
    /// A stream that is damaged, or ends early, is decoded as far as it can
    /// be, as libjpeg-turbo decodes it: `Ok` then means "these are the pixels
    /// that could be recovered", and [`warnings`](Self::warnings) says what
    /// was repaired ([`is_truncated`](Self::is_truncated) for the common
    /// case, a file cut short). Call [`set_strict`](Self::set_strict) first to
    /// have such a stream refused instead. The same holds for
    /// [`decode_planar`](Self::decode_planar).
    ///
    /// Samples are interleaved. At 8 bits each is a byte. An image of any other
    /// precision -- 12-bit DCT, lossless up to 16 bits -- has two bytes per
    /// sample in **native byte order**, unscaled: a 12-bit sample is in
    /// `0..=4095`. [`frame_header`](Self::frame_header) tells which, and
    /// [`decode_u16`](Self::decode_u16) returns them as `u16`.
    pub fn decode(&mut self) -> Result<Vec<u8>> {
        WorkerScope::with(|worker| self.decode_internal(false, worker))
    }

    /// [`decode`](Self::decode), with the samples as `u16`.
    ///
    /// Samples are not scaled: they are in `0..2^precision` (see
    /// [`FrameHeader::precision`]), `0..=4095` for a 12-bit image. An 8-bit
    /// image is widened.
    ///
    /// A lossless image may have two components. That is how DNG codes a tile
    /// of CFA data, whose neighbouring columns are different colours: the two
    /// components are the even and the odd columns, so the interleaved samples
    /// returned here are the tile's samples in order (and the tile has twice
    /// as many per JPEG row as the JPEG has pixels).
    pub fn decode_u16(&mut self) -> Result<Vec<u16>> {
        self.u16_output = true;
        let result = self.decode();
        self.u16_output = false;
        let bytes = result?;
        Ok(match self.u16_result.take() {
            Some(samples) => samples,
            None => bytes.iter().map(|&sample| u16::from(sample)).collect(),
        })
    }

    /// Hand plane allocations from a previous decode back for reuse.
    ///
    /// Sizing fresh output planes is **66.7% of whole-frame decode** here — 3.1
    /// MB per 1080p frame, dominated by first-touch page faults rather than the
    /// zeroing (writing the same pages a second time costs 1.2%). Recycling the
    /// allocation skips the faults entirely; it is the same trick FFmpeg plays
    /// with `AVBufferPool`, and it is why a decoder that is constructed per
    /// frame otherwise pays this on every frame.
    ///
    /// Buffers are refilled, not trusted: every byte is overwritten before it is
    /// read, so recycling cannot leak one image into the next.
    ///
    /// ```no_run
    /// # use rusty_jpeg::decode::Decoder;
    /// # fn f(frames: Vec<Vec<u8>>) -> Result<(), rusty_jpeg::decode::Error> {
    /// let mut pool = Vec::new();
    /// for bytes in frames {
    ///     let mut d = Decoder::new(&bytes[..]);
    ///     d.recycle_planes(core::mem::take(&mut pool));
    ///     let image = d.decode_planar()?;
    ///     // ... use `image` ...
    ///     pool = image.into_planes();
    /// }
    /// # Ok(()) }
    /// ```
    pub fn recycle_planes(&mut self, planes: Vec<Vec<u8>>) {
        self.plane_pool = planes;
    }

    /// Decode entirely on the calling thread.
    ///
    /// By default any image larger than 128x128 is handed to a worker thread and
    /// its rows shipped over an mpsc channel. That is a poor trade for a single
    /// frame: the handoff is per row-batch, and when the process is confined to
    /// one core it is pure overhead. Measured on 1080p 4:2:0, pinned to one core
    /// (CPU time, 300 decodes), the threaded path costs more than it earns.
    ///
    /// Set this when decoding many images concurrently — where parallelism
    /// belongs at the image level, not inside one image — or when benchmarking
    /// against a single-threaded reference.
    pub fn set_single_threaded(&mut self, single: bool) {
        self.single_threaded = single;
    }

    /// Decode to **planar** component planes, at each component's own
    /// resolution — no chroma upsampling, no colour conversion.
    ///
    /// [`decode`](Self::decode) always returns interleaved RGB, which for a
    /// 4:2:0 image means upsampling chroma to full resolution and converting
    /// colour. A video pipeline then immediately undoes both. This returns the
    /// planes as the entropy decoder produced them, which is what such a
    /// pipeline actually wants.
    ///
    /// Not supported for lossless JPEG (which has its own 16-bit path), nor for
    /// 12-bit images.
    pub fn decode_planar(&mut self) -> Result<PlanarImage> {
        let _t = crate::prof::scope(crate::prof::Stage::Total);
        self.planar_output = true;
        let result = WorkerScope::with(|worker| self.decode_internal(false, worker));
        self.planar_output = false;
        result?;
        self.planar_result.take().ok_or(Error::Unsupported(
            UnsupportedFeature::SubsamplingRatio, // lossless took the other branch
        ))
    }

    fn decode_internal(
        &mut self,
        stop_after_metadata: bool,
        worker_scope: &WorkerScope,
    ) -> Result<Vec<u8>> {
        if stop_after_metadata && self.frame.is_some() {
            // The metadata has already been read.
            return Ok(Vec::new());
        }
        if self.frame.is_none() {
            self.warnings.clear();
            if read_u8(&mut self.reader)? != 0xFF
                || Marker::from_u8(read_u8(&mut self.reader)?) != Some(Marker::SOI)
            {
                return Err(Error::Format(
                    "first two bytes are not an SOI marker".to_owned(),
                ));
            }
        }

        let mut previous_marker = Marker::SOI;
        let mut pending_marker = None;
        let mut scans_processed = 0;
        let mut planes = vec![
            Vec::<u8>::new();
            self.frame
                .as_ref()
                .map_or(0, |frame| frame.components.len())
        ];
        let mut planes_u16 = vec![
            Vec::<u16>::new();
            self.frame
                .as_ref()
                .map_or(0, |frame| frame.components.len())
        ];

        // The end of the data where a marker, or the rest of a marker segment,
        // should be. Once a scan has been decoded there is an image to show,
        // and the stream is read as if an EOI stood where the data stops:
        // libjpeg-turbo's data source inserts one (`fill_input_buffer`,
        // jdatasrc.c, "Premature end of JPEG file"). A segment cut in two is
        // dropped whole. (libjpeg-turbo reads its inserted `FF D9` bytes as
        // the missing part of the segment, which either changes nothing, the
        // EOI being next, or is a fatal error; taking the first outcome every
        // time is the one deliberate difference.) Before the first scan there
        // is nothing to show, and it stays `Error::UnexpectedEof`, as
        // libjpeg-turbo fails with "JPEG datastream contains no image".
        macro_rules! or_end_of_image {
            ($result:expr) => {
                match $result {
                    Err(Error::UnexpectedEof) if scans_processed > 0 => {
                        let warning = self.end_of_data_warning();
                        self.warnings.raise(warning)?;
                        break;
                    }
                    other => other?,
                }
            };
        }

        loop {
            let marker = match pending_marker.take() {
                Some(m) => m,
                None => or_end_of_image!(self.read_marker()),
            };

            match marker {
                // Frame header
                Marker::SOF(..) => {
                    // Section 4.10
                    // "An image contains only one frame in the cases of sequential and
                    //  progressive coding processes; an image contains multiple frames for the
                    //  hierarchical mode."
                    if self.frame.is_some() {
                        return Err(Error::Unsupported(UnsupportedFeature::Hierarchical));
                    }

                    let frame = parse_sof(&mut self.reader, marker)?;
                    let component_count = frame.components.len();

                    if frame.is_differential {
                        return Err(Error::Unsupported(UnsupportedFeature::Hierarchical));
                    }
                    if frame.entropy_coding == EntropyCoding::Arithmetic
                        && frame.coding_process == CodingProcess::Lossless
                    {
                        return Err(Error::Unsupported(
                            UnsupportedFeature::ArithmeticEntropyCoding,
                        ));
                    }
                    if !(2..=16).contains(&frame.precision) {
                        return Err(Error::Unsupported(UnsupportedFeature::SamplePrecision(
                            frame.precision,
                        )));
                    }
                    // Two components are the columns of a DNG lossless tile,
                    // and only make sense as full-size planes.
                    let lossless_pair = component_count == 2
                        && frame.coding_process == CodingProcess::Lossless
                        && frame.components.iter().all(|c| {
                            (c.horizontal_sampling_factor, c.vertical_sampling_factor) == (1, 1)
                        });
                    if !lossless_pair
                        && component_count != 1
                        && component_count != 3
                        && component_count != 4
                    {
                        return Err(Error::Unsupported(UnsupportedFeature::ComponentCount(
                            component_count as u8,
                        )));
                    }

                    // Make sure we support the subsampling ratios used.
                    let _ = Upsampler::new(
                        &frame.components,
                        frame.image_size.width,
                        frame.image_size.height,
                    )?;

                    self.frame = Some(frame);

                    if stop_after_metadata {
                        return Ok(Vec::new());
                    }

                    planes = vec![Vec::new(); component_count];
                    planes_u16 = vec![Vec::new(); component_count];
                }

                // Scan header
                Marker::SOS => {
                    if self.frame.is_none() {
                        return Err(Error::Format("scan encountered before frame".to_owned()));
                    }

                    let frame = self.frame.clone().unwrap();
                    let (scan, repaired) = or_end_of_image!(parse_sos(
                        &mut self.reader,
                        &frame,
                        !self.warnings.strict
                    ));
                    if repaired {
                        self.warnings.raise(Warning::InvalidScanParameters)?;
                    }
                    let band = if frame.coding_process == CodingProcess::Lossless {
                        !0
                    } else {
                        band_mask(scan.spectral_selection.start, scan.spectral_selection.end)
                    };
                    for &i in &scan.component_indices {
                        if scan.successive_approximation_low == 0
                            || frame.coding_process == CodingProcess::Lossless
                        {
                            self.coverage[i] |= band;
                        } else {
                            self.coverage[i] &= !band;
                        }
                    }

                    // Validate the scan's Huffman table references ONCE, here,
                    // rather than discovering a missing table three levels down
                    // in the middle of an MCU.
                    //
                    // Which tables a scan needs depends on what it codes, and
                    // progressive scans legitimately declare only one kind: a
                    // DC-only scan (Ss=0, Se=0) needs no AC table, and a DC
                    // REFINEMENT scan reads raw bits and needs no table at all.
                    // Demanding both unconditionally is what broke progressive
                    // files; demanding neither is what let a panic reach the
                    // block loop. The checks below are the exact conditions
                    // under which `decode_block` will actually use each table.
                    // (An arithmetic scan needs none: its tables have defaults.)
                    //
                    // This is not progressive-specific: any scan, baseline
                    // included, can name a table slot no DHT ever defined.
                    // Progressive merely makes it common.
                    if frame.entropy_coding == EntropyCoding::Huffman {
                        let needs_dc = scan.spectral_selection.start == 0
                            && scan.successive_approximation_high == 0;
                        let needs_ac = scan.spectral_selection.end > 1;
                        // A table no DHT defined, in slot 0 or 1: libjpeg-turbo
                        // takes the Annex K.3 standard one (`jpeg_std_huff_table`
                        // in jdhuff.c), which Motion-JPEG frames rely on. So
                        // does the recovering decoder, and says so -- outside
                        // an AVI1 Motion-JPEG stream the table was most likely
                        // lost to damage (Freehold's `015-flip4`: a DHT marker
                        // hit by a bit flip, its segment skipped as extraneous
                        // bytes). Strict mode refuses, as before.
                        if !self.warnings.strict || self.is_mjpeg {
                            let dc: Vec<usize> = scan
                                .dc_table_indices
                                .iter()
                                .copied()
                                .filter(|&t| needs_dc && self.dc_huffman_tables[t].is_none())
                                .collect();
                            let ac: Vec<usize> = scan
                                .ac_table_indices
                                .iter()
                                .copied()
                                .filter(|&t| needs_ac && self.ac_huffman_tables[t].is_none())
                                .collect();
                            if dc.iter().chain(&ac).any(|&t| t <= 1) {
                                fill_default_mjpeg_tables(
                                    &dc,
                                    &ac,
                                    &mut self.dc_huffman_tables,
                                    &mut self.ac_huffman_tables,
                                );
                                if !self.is_mjpeg {
                                    self.warnings.raise(Warning::DefaultHuffmanTable)?;
                                }
                            }
                        }
                        for i in 0..scan.component_indices.len() {
                            if needs_dc
                                && self.dc_huffman_tables[scan.dc_table_indices[i]].is_none()
                            {
                                return Err(Error::Format(format!(
                                    "scan references DC Huffman table {} which no DHT defines",
                                    scan.dc_table_indices[i]
                                )));
                            }
                            if needs_ac
                                && self.ac_huffman_tables[scan.ac_table_indices[i]].is_none()
                            {
                                return Err(Error::Format(format!(
                                    "scan references AC Huffman table {} which no DHT defines",
                                    scan.ac_table_indices[i]
                                )));
                            }
                        }
                    }

                    // `decoding_buffer_size_limit` bounds the output, and it
                    // has to do so HERE, before the scan sizes its planes from
                    // the frame header -- not only in `decode_planes`, after
                    // every scan has run. A stream may now end anywhere and
                    // still decode, so a header and a few bytes of scan data
                    // are all it takes to reach those allocations.
                    if frame
                        .components
                        .len()
                        .checked_mul(frame.output_size.width.into())
                        .and_then(|m| m.checked_mul(frame.output_size.height.into()))
                        .and_then(|m| m.checked_mul(1 + usize::from(frame.is_twelve_bit())))
                        .is_none_or(|m| self.decoding_buffer_size_limit < m)
                    {
                        return Err(Error::Format(
                            "size of decoded image exceeds maximum allowed size".to_owned(),
                        ));
                    }

                    // A first scan with no entropy-coded data at all: the
                    // stream was cut right after the scan header. libjpeg-turbo
                    // outputs the fill -- uniform grey -- with "premature end
                    // of data segment" and "premature end of JPEG file", and in
                    // recovering mode so does this decoder: the scan below
                    // meets the end of the data at its first MCU and reports
                    // exactly those two warnings. The image it allocates is
                    // bounded by `decoding_buffer_size_limit` (checked above),
                    // as it is for a stream with a single byte of data. Strict
                    // mode refuses it here, before allocating anything.
                    if self.warnings.strict && scans_processed == 0 && self.reader.at_end()? {
                        return Err(Error::UnexpectedEof);
                    }

                    if frame.is_twelve_bit() && self.planar_output {
                        return Err(Error::Unsupported(UnsupportedFeature::SamplePrecision(
                            frame.precision,
                        )));
                    }

                    if frame.stores_coefficients() && self.coefficients.is_empty() {
                        // Progressive keeps every coefficient of the whole image
                        // resident, because later scans revisit the same blocks.
                        // That buffer is sized straight from the frame header,
                        // so a malformed SOF sizes it directly: a fuzzer reached
                        // `malloc(8589934592)` — 8 GiB — from a 906-byte input.
                        //
                        // `decoding_buffer_size_limit` existed but was only
                        // enforced in `decode_planes`, which runs after every
                        // scan has been decoded — far too late to prevent the
                        // allocation it is meant to bound. Check it here, with
                        // checked arithmetic so the product cannot wrap.
                        let mut total = 0usize;
                        for c in &frame.components {
                            let n = (c.block_size.width as usize)
                                .checked_mul(c.block_size.height as usize)
                                .and_then(|b| b.checked_mul(64))
                                .ok_or_else(|| {
                                    Error::Format(
                                        "progressive coefficient buffer size overflows".to_owned(),
                                    )
                                })?;
                            total = total.checked_add(n).ok_or_else(|| {
                                Error::Format(
                                    "progressive coefficient buffer size overflows".to_owned(),
                                )
                            })?;
                        }
                        if total > self.decoding_buffer_size_limit {
                            return Err(Error::Format(
                                "progressive coefficient buffer exceeds maximum allowed size"
                                    .to_owned(),
                            ));
                        }

                        self.coefficients = frame
                            .components
                            .iter()
                            .map(|c| {
                                let block_count =
                                    c.block_size.width as usize * c.block_size.height as usize;
                                vec![0; block_count * 64]
                            })
                            .collect();
                        self.nonzero = frame
                            .components
                            .iter()
                            .map(|c| {
                                vec![0; c.block_size.width as usize * c.block_size.height as usize]
                            })
                            .collect();
                    }

                    if frame.coding_process == CodingProcess::Lossless {
                        let (marker, data) = self.decode_scan_lossless(&frame, &scan)?;

                        // In scan order, which is not the frame's when a scan
                        // codes one component of several.
                        for (&i, plane) in scan.component_indices.iter().zip(data) {
                            planes_u16[i] = plane;
                        }
                        pending_marker = marker;
                    } else if frame.renders_late() {
                        if frame.coding_process == CodingProcess::DctProgressive {
                            self.progression.start_scan(&scan);
                        }
                        for &i in &scan.component_indices {
                            let table = frame.components[i].quantization_table_index;
                            if self.latched_tables[i].is_none() {
                                self.latched_tables[i] = self.quantization_tables[table].clone();
                            }
                        }

                        pending_marker = if frame.entropy_coding == EntropyCoding::Arithmetic {
                            self.decode_scan_arithmetic(&frame, &scan)?
                        } else {
                            // The progressive block loop, which stores what it
                            // decodes. It codes a whole block at full precision
                            // when the scan says so, as a sequential one does.
                            // No component is "finished" by it, so it never
                            // hands the worker anything.
                            let (marker, _) = worker_scope.get_or_init_worker(
                                PreferWorkerKind::Immediate,
                                |worker| {
                                    self.decode_scan(
                                        &frame,
                                        &scan,
                                        worker,
                                        &[false; MAX_COMPONENTS],
                                    )
                                },
                            )?;
                            marker
                        };
                    } else {
                        // This was previously buggy, so let's explain the log here a bit. When a
                        // progressive frame is encoded then the coefficients (DC, AC) of each
                        // component (=color plane) can be split amongst scans. In particular it can
                        // happen or at least occurs in the wild that a scan contains coefficient 0 of
                        // all components. If now one but not all components had all other coefficients
                        // delivered in previous scans then such a scan contains all components but
                        // completes only some of them! (This is technically NOT permitted for all
                        // other coefficients as the standard dictates that scans with coefficients
                        // other than the 0th must only contain ONE component so we would either
                        // complete it or not. We may want to detect and error in case more component
                        // are part of a scan than allowed.) What a weird edge case.
                        //
                        // But this means we track precisely which components get completed here.
                        let mut finished = [false; MAX_COMPONENTS];

                        if frame.coding_process == CodingProcess::DctProgressive {
                            self.progression.start_scan(&scan);
                        }

                        if scan.successive_approximation_low == 0 {
                            for (&i, component_finished) in
                                scan.component_indices.iter().zip(&mut finished)
                            {
                                if self.coefficients_finished[i] == !0 {
                                    continue;
                                }
                                for j in scan.spectral_selection.clone() {
                                    self.coefficients_finished[i] |= 1 << j;
                                }
                                if self.coefficients_finished[i] == !0 {
                                    *component_finished = true;
                                }
                            }
                        }

                        // Must honour `single_threaded` here, not just in
                        // `decode_planes`. `get_or_init_worker` CACHES the
                        // worker on first use, and for a baseline image this
                        // site runs first — so hardcoding Multithreaded made
                        // `set_single_threaded` silently do nothing, and left
                        // `reclaim_buffer` (which only the immediate worker
                        // implements) dead in the path that allocates 6.3 MB
                        // of MCU-row buffers per 1080p frame.
                        let preference = Self::select_worker(
                            &frame,
                            if self.single_threaded {
                                PreferWorkerKind::Immediate
                            } else {
                                PreferWorkerKind::Multithreaded
                            },
                        );

                        let (marker, data) = worker_scope
                            .get_or_init_worker(preference, |worker| {
                                self.decode_scan(&frame, &scan, worker, &finished)
                            })?;

                        if let Some(data) = data {
                            for (i, plane) in data
                                .into_iter()
                                .enumerate()
                                .filter(|(_, plane)| !plane.is_empty())
                            {
                                if self.coefficients_finished[i] == !0 {
                                    planes[i] = plane;
                                }
                            }
                        }

                        pending_marker = marker;
                    }

                    scans_processed += 1;
                }

                // Table-specification and miscellaneous markers
                // Quantization table-specification
                Marker::DQT => {
                    let tables = or_end_of_image!(parse_dqt(&mut self.reader));

                    for (i, &table) in tables.iter().enumerate() {
                        if let Some(table) = table {
                            let mut unzigzagged_table = [0u16; 64];

                            for j in 0..64 {
                                unzigzagged_table[UNZIGZAG[j] as usize] = table[j];
                            }

                            self.quantization_tables[i] = Some(Arc::new(unzigzagged_table));
                        }
                    }
                }
                // Huffman table-specification
                Marker::DHT => {
                    let is_baseline = self.frame.as_ref().map(|frame| frame.is_baseline);
                    let (dc_tables, ac_tables) =
                        or_end_of_image!(parse_dht(&mut self.reader, is_baseline));

                    let current_dc_tables = mem::take(&mut self.dc_huffman_tables);
                    self.dc_huffman_tables = dc_tables
                        .into_iter()
                        .zip(current_dc_tables)
                        .map(|(a, b)| a.or(b))
                        .collect();

                    let current_ac_tables = mem::take(&mut self.ac_huffman_tables);
                    self.ac_huffman_tables = ac_tables
                        .into_iter()
                        .zip(current_ac_tables)
                        .map(|(a, b)| a.or(b))
                        .collect();
                }
                // Arithmetic conditioning table-specification
                Marker::DAC => {
                    or_end_of_image!(parse_dac(&mut self.reader, &mut self.conditioning))
                }
                // Restart interval definition
                Marker::DRI => {
                    self.restart_interval = or_end_of_image!(parse_dri(&mut self.reader))
                }
                // Comment
                Marker::COM => {
                    let _comment = or_end_of_image!(parse_com(&mut self.reader));
                }
                // Application data
                Marker::APP(..) => {
                    if let Some(data) = or_end_of_image!(parse_app(&mut self.reader, marker)) {
                        match data {
                            AppData::Adobe(color_transform) => {
                                self.adobe_color_transform = Some(color_transform)
                            }
                            AppData::Jfif => {
                                // From the JFIF spec:
                                // "The APP0 marker is used to identify a JPEG FIF file.
                                //     The JPEG FIF APP0 marker is mandatory right after the SOI marker."
                                // Some JPEGs in the wild does not follow this though, so we allow
                                // JFIF headers anywhere APP0 markers are allowed.
                                /*
                                if previous_marker != Marker::SOI {
                                    return Err(Error::Format("the JFIF APP0 marker must come right after the SOI marker".to_owned()));
                                }
                                */

                                self.is_jfif = true;
                            }
                            AppData::Avi1 => self.is_mjpeg = true,
                            AppData::Icc(icc) => self.icc_markers.push(icc),
                            AppData::Exif(data) => self.exif_data = Some(data),
                            AppData::Xmp(data) => self.xmp_data = Some(data),
                            AppData::Psir(data) => self.psir_data = Some(data),
                        }
                    }
                }
                // Restart
                Marker::RST(..) => {
                    // A stray RST between marker segments carries no data and
                    // no parameters. libjpeg-turbo's `read_markers` ignores it
                    // wherever it appears, so do we, rather than refusing the
                    // image. It does not count as the previous marker.
                    continue;
                }

                // Define number of lines
                Marker::DNL => {
                    // Section B.2.1
                    // "If a DNL segment (see B.2.5) is present, it shall immediately follow the first scan."
                    if previous_marker != Marker::SOS || scans_processed != 1 {
                        return Err(Error::Format(
                            "DNL is only allowed immediately after the first scan".to_owned(),
                        ));
                    }

                    return Err(Error::Unsupported(UnsupportedFeature::DNL));
                }

                // Hierarchical mode markers. After a frame header that is not
                // hierarchical (a hierarchical file opens with DHP, before any
                // frame), one is a damaged byte of another marker, usually
                // SOS: see the arm below.
                Marker::DHP | Marker::EXP if self.frame.is_none() || self.warnings.strict => {
                    return Err(Error::Unsupported(UnsupportedFeature::Hierarchical))
                }

                // Markers no supported process defines. In recovering mode the
                // segment is skipped by its declared length, as zune-jpeg does,
                // and reported; whatever it displaced is then decoded or
                // reported on its own terms (a lost table is an error, a lost
                // scan header leaves its data as extraneous bytes).
                // libjpeg-turbo refuses the image ("Unsupported marker type").
                Marker::RES | Marker::JPGn(_) | Marker::JPG | Marker::DHP | Marker::EXP
                    if !self.warnings.strict =>
                {
                    self.warnings.raise(Warning::UnknownMarker)?;
                    or_end_of_image!(skip_segment(&mut self.reader, marker));
                    continue;
                }
                // A parameterless marker no process uses: a byte of
                // arithmetic-coded data that leaked out. libjpeg-turbo skips it
                // silently; it is damage, so it is reported here.
                Marker::TEM if !self.warnings.strict => {
                    self.warnings.raise(Warning::UnknownMarker)?;
                    continue;
                }

                // End of image
                Marker::EOI => break,

                _ => {
                    return Err(Error::Format(format!(
                        "{:?} marker found where not allowed",
                        marker
                    )))
                }
            }

            previous_marker = marker;
        }

        if self.frame.is_none() {
            return Err(Error::Format(
                "end of image encountered before frame".to_owned(),
            ));
        }

        let frame = self.frame.as_ref().unwrap();
        let preference = Self::select_worker(
            frame,
            if self.single_threaded {
                PreferWorkerKind::Immediate
            } else {
                PreferWorkerKind::Multithreaded
            },
        );

        worker_scope.get_or_init_worker(preference, |worker| {
            self.decode_planes(worker, planes, planes_u16, scans_processed > 0)
        })
    }

    fn decode_planes(
        &mut self,
        worker: &mut dyn Worker,
        mut planes: Vec<Vec<u8>>,
        mut planes_u16: Vec<Vec<u16>>,
        any_scan: bool,
    ) -> Result<Vec<u8>> {
        if self.frame.is_none() {
            return Err(Error::Format(
                "end of image encountered before frame".to_owned(),
            ));
        }

        let frame = self.frame.as_ref().unwrap();

        if frame
            .components
            .len()
            .checked_mul(frame.output_size.width.into())
            .and_then(|m| m.checked_mul(frame.output_size.height.into()))
            .and_then(|m| m.checked_mul(1 + usize::from(frame.is_twelve_bit())))
            .is_none_or(|m| self.decoding_buffer_size_limit < m)
        {
            return Err(Error::Format(
                "size of decoded image exceeds maximum allowed size".to_owned(),
            ));
        }

        if frame.is_twelve_bit() {
            let samples = self.render_twelve_bit(any_scan)?;
            return Ok(self.output_wide(samples));
        }

        // If we're decoding a progressive jpeg and a component is unfinished, render what we've got
        if frame.stores_coefficients() && self.coefficients.len() == frame.components.len() {
            // A progressive image whose DATA ENDED EARLY is rendered with
            // libjpeg-turbo's interblock smoothing (see `smoothing`), which is
            // what makes a cut-short download look like a soft version of the
            // picture rather than a mosaic of blocks -- and what libjpeg-turbo
            // itself outputs for it. Smoothing touches every component, so
            // each is rendered again from the stored coefficients, including
            // one a scan had already finished.
            //
            // It is tied to truncation on purpose. libjpeg-turbo also smooths
            // a stream that ends with a proper EOI but whose scans never bring
            // the low coefficients to full precision; such a stream decodes
            // here today, and its output is left exactly as it was.
            // (`MissingEoi` leaves every coefficient exact, so smoothing would
            // find nothing to do; it is listed so that no output depends on
            // which of the two the end of the data was reported as.)
            let smoothing = if frame.coding_process == CodingProcess::DctProgressive
                && self
                    .warnings
                    .as_slice()
                    .iter()
                    .any(|w| matches!(w, Warning::Truncated | Warning::MissingEoi))
            {
                self.progression
                    .smoothing(&frame.components, |i| self.component_table(frame, i))
            } else {
                None
            };
            for (i, component) in frame.components.iter().enumerate() {
                // Only dealing with unfinished components
                if smoothing.is_none() && self.coefficients_finished[i] == !0 {
                    continue;
                }

                let quantization_table = match self.component_table(frame, i) {
                    Some(quantization_table) => quantization_table,
                    None => continue,
                };

                // Get the worker prepared
                let row_data = RowData {
                    index: i,
                    recycled: if planes[i].is_empty() {
                        Self::take_plane(&mut self.plane_pool, component)
                    } else {
                        Some(mem::take(&mut planes[i]))
                    },
                    component: component.clone(),
                    quantization_table: quantization_table.clone(),
                };
                worker.start(row_data)?;

                // Send the rows over to the worker and collect the result
                let coefficients_per_mcu_row = usize::from(component.block_size.width)
                    * usize::from(component.vertical_sampling_factor)
                    * 64;

                let grid = self.grid(frame, i);

                let mut tasks = (0..frame.mcu_size.height).map(|mcu_y| {
                    let offset = usize::from(mcu_y) * coefficients_per_mcu_row;
                    let mut row_coefficients =
                        self.coefficients[i][offset..offset + coefficients_per_mcu_row].to_vec();
                    if let Some(smoothing) = &smoothing {
                        smoothing.smooth_mcu_row(
                            i,
                            &grid,
                            &quantization_table,
                            usize::from(mcu_y),
                            &mut row_coefficients,
                        );
                    }
                    (i, row_coefficients)
                });

                // FIXME: additional potential work stealing opportunities for rayon case if we
                // also internally can parallelize over components.
                worker.append_rows(&mut tasks)?;
                planes[i] = worker.get_result(i)?;
            }
        }

        // A component no scan ever coded, in an image that has at least one
        // scan: the stream ended first (or never carried it). libjpeg-turbo
        // keeps such a component's coefficients at zero and outputs it, so it
        // is uniform mid-grey; refusing the whole image for it ("not all
        // components have data") was the stricter choice.
        if any_scan {
            if frame.coding_process == CodingProcess::Lossless {
                let samples =
                    usize::from(frame.image_size.width) * usize::from(frame.image_size.height);
                let grey = 1u16 << (frame.precision - 1);
                for plane in planes_u16.iter_mut().filter(|plane| plane.is_empty()) {
                    self.warnings.raise(Warning::MissingScan)?;
                    *plane = vec![grey; samples];
                }
            } else {
                for (plane, component) in planes.iter_mut().zip(&frame.components) {
                    if plane.is_empty() {
                        self.warnings.raise(Warning::MissingScan)?;
                        let needed = component.block_size.width as usize
                            * component.block_size.height as usize
                            * component.dct_scale
                            * component.dct_scale;
                        let mut grey =
                            Self::take_plane(&mut self.plane_pool, component).unwrap_or_default();
                        grey.clear();
                        grey.resize(needed, 128);
                        *plane = grey;
                    }
                }
            }
        }

        let _s = crate::prof::scope(crate::prof::Stage::DecOutput);
        if frame.coding_process == CodingProcess::Lossless {
            let samples = compute_image_lossless(frame, planes_u16)?;
            return Ok(self.output_wide(samples));
        }

        // Clone the little bits we need so the borrow of `self.frame` ends here
        // and the planar branch can write back to `self`.
        let components = frame.components.clone();
        let output_size = frame.output_size;
        let color_transform = self.determine_color_transform();

        if self.planar_output {
            self.planar_result = Some(PlanarImage::from_components(
                &components,
                planes,
                output_size,
            )?);
            return Ok(Vec::new());
        }

        compute_image(
            &components,
            planes,
            output_size,
            color_transform,
            !self.single_threaded,
        )
    }

    /// The quantization table component `i` is rendered with.
    fn component_table(&self, frame: &FrameInfo, i: usize) -> Option<Arc<[u16; 64]>> {
        if frame.renders_late() {
            self.latched_tables[i].clone()
        } else {
            self.quantization_tables[frame.components[i].quantization_table_index].clone()
        }
    }

    /// The block grid of component `i`, for smoothing.
    fn grid(&self, frame: &FrameInfo, i: usize) -> Grid<'_> {
        let component = &frame.components[i];
        let (width_in_blocks, height_in_blocks) = frame.image_blocks(i);
        Grid {
            coefficients: &self.coefficients[i],
            blocks_wide: usize::from(component.block_size.width),
            width_in_blocks: usize::from(width_in_blocks),
            height_in_blocks: usize::from(height_in_blocks),
            v_samp: usize::from(component.vertical_sampling_factor),
            mcu_rows: usize::from(frame.mcu_size.height),
        }
    }

    /// Hand out samples decoded as `u16`, as the caller asked for them.
    fn output_wide(&mut self, samples: Vec<u16>) -> Vec<u8> {
        if self.u16_output {
            self.u16_result = Some(samples);
            return Vec::new();
        }
        convert_to_u8(self.frame.as_ref().unwrap(), samples)
    }

    /// Render a 12-bit frame from its stored coefficients.
    fn render_twelve_bit(&mut self, any_scan: bool) -> Result<Vec<u16>> {
        let frame = self.frame.as_ref().unwrap();
        if !any_scan {
            return Err(Error::Format("not all components have data".to_owned()));
        }
        // As for 8 bits (see `decode_planes`).
        let smoothing = if frame.coding_process == CodingProcess::DctProgressive
            && self
                .warnings
                .as_slice()
                .iter()
                .any(|w| matches!(w, Warning::Truncated | Warning::MissingEoi))
        {
            self.progression
                .smoothing(&frame.components, |i| self.component_table(frame, i))
        } else {
            None
        };

        let mut planes = Vec::with_capacity(frame.components.len());
        for (i, component) in frame.components.iter().enumerate() {
            let blocks_per_row = usize::from(component.block_size.width)
                * usize::from(component.vertical_sampling_factor);
            let samples_per_row = blocks_per_row * component.dct_scale * component.dct_scale;
            let mut plane = vec![0u16; samples_per_row * usize::from(frame.mcu_size.height)];
            let table = match self.component_table(frame, i) {
                Some(table) => table,
                None => {
                    self.warnings.raise(Warning::MissingScan)?;
                    plane.fill(1 << (frame.precision - 1));
                    planes.push(plane);
                    continue;
                }
            };
            let rows = self.coefficients[i].chunks_exact(blocks_per_row * 64);
            let masks = self.nonzero[i].chunks_exact(blocks_per_row);
            let grid = self.grid(frame, i);
            let mut smoothed = Vec::new();
            for (mcu_y, ((row, masks), output)) in rows
                .zip(masks)
                .zip(plane.chunks_exact_mut(samples_per_row))
                .enumerate()
            {
                if let Some(smoothing) = &smoothing {
                    smoothed.clear();
                    smoothed.extend_from_slice(row);
                    smoothing.smooth_mcu_row(i, &grid, &table, mcu_y, &mut smoothed);
                    twelve::render_rows(component, &smoothed, None, &table, output);
                } else {
                    twelve::render_rows(component, row, Some(masks), &table, output);
                }
            }
            planes.push(plane);
        }
        twelve::compute_image(
            &frame.components,
            planes,
            frame.output_size,
            self.determine_color_transform(),
        )
    }

    /// A plane to refill for `component`: the caller's (`recycle_planes`)
    /// first, else one from this thread's pool (see `plane_pool`).
    fn take_plane(pool: &mut Vec<Vec<u8>>, component: &Component) -> Option<Vec<u8>> {
        if let Some(plane) = pool.pop() {
            return Some(plane);
        }
        let needed = component.block_size.width as usize
            * component.block_size.height as usize
            * component.dct_scale
            * component.dct_scale;
        crate::decode::plane_pool::take(needed)
    }

    fn determine_color_transform(&self) -> ColorTransform {
        if let Some(color_transform) = self.color_transform {
            return color_transform;
        }

        let frame = self.frame.as_ref().unwrap();

        if frame.components.len() == 1 {
            return ColorTransform::Grayscale;
        }

        // Using logic for determining colour as described here: https://entropymine.wordpress.com/2018/10/22/how-is-a-jpeg-images-color-type-determined/

        if frame.components.len() == 3 {
            match (
                frame.components[0].identifier,
                frame.components[1].identifier,
                frame.components[2].identifier,
            ) {
                (1, 2, 3) => {
                    return ColorTransform::YCbCr;
                }
                (1, 34, 35) => {
                    return ColorTransform::JcsBgYcc;
                }
                (82, 71, 66) => {
                    return ColorTransform::RGB;
                }
                (114, 103, 98) => {
                    return ColorTransform::JcsBgRgb;
                }
                _ => {}
            }

            if self.is_jfif {
                return ColorTransform::YCbCr;
            }
        }

        if let Some(colour_transform) = self.adobe_color_transform {
            match colour_transform {
                AdobeColorTransform::Unknown => {
                    if frame.components.len() == 3 {
                        return ColorTransform::RGB;
                    } else if frame.components.len() == 4 {
                        return ColorTransform::CMYK;
                    }
                }
                AdobeColorTransform::YCbCr => {
                    return ColorTransform::YCbCr;
                }
                AdobeColorTransform::YCCK => {
                    return ColorTransform::YCCK;
                }
            }
        } else if frame.components.len() == 4 {
            return ColorTransform::CMYK;
        }

        if frame.components.len() == 4 {
            ColorTransform::YCCK
        } else if frame.components.len() == 3 {
            ColorTransform::YCbCr
        } else {
            ColorTransform::Unknown
        }
    }

    pub(crate) fn read_marker(&mut self) -> Result<Marker> {
        let mut skipped = false;
        let marker = next_marker(&mut self.reader, &mut skipped)?;
        if skipped {
            self.warnings.raise(Warning::ExtraneousBytes)?;
        }
        Ok(marker)
    }

    #[allow(clippy::type_complexity)]
    #[allow(clippy::too_many_arguments)]
    fn decode_scan(
        &mut self,
        frame: &FrameInfo,
        scan: &ScanInfo,
        worker: &mut dyn Worker,
        finished: &[bool; MAX_COMPONENTS],
    ) -> ScanResult {
        // One body per coding process. The block loop serves the fused,
        // row-buffered and progressive paths; compiled once for all three,
        // every progressive addition re-rolled the sequential loop's
        // registers (+0.7% Ir on a sequential 4:4:4 decode after the
        // `nonzero` refinement and the in-place row hand-off). With the
        // process a constant, each copy carries only its own paths. The same
        // for `Concealment::CarryDc`: its fill and careful decode sat in the
        // shared block loop for +17.6% Ir in `decode_scan` (+1.8% for the
        // whole decode of a 4:2:0 baseline file) with the default
        // concealment, which never runs them. As a constant they cost the
        // default path nothing.
        //
        // Only a scan that codes DC first has anything for `CarryDc` to do,
        // so only such a scan takes the `CarryDc` copy. In that copy a stored
        // (progressive or 12-bit) scan decodes every block with
        // `decode_block_careful`, which leaves `decode_block::<&mut u64>` and
        // the refinement decoder with the one call site each that lets them
        // be inlined into the default copy, as they were before.
        let carry = self.concealment == Concealment::CarryDc
            && scan.spectral_selection.start == 0
            && scan.successive_approximation_high == 0;
        match (frame.stores_coefficients(), carry) {
            (true, false) => self.decode_scan_for::<true, false>(frame, scan, worker, finished),
            (false, false) => self.decode_scan_for::<false, false>(frame, scan, worker, finished),
            (true, true) => self.decode_scan_for::<true, true>(frame, scan, worker, finished),
            (false, true) => self.decode_scan_for::<false, true>(frame, scan, worker, finished),
        }
    }

    fn decode_scan_for<const PROGRESSIVE: bool, const CARRY_DC: bool>(
        &mut self,
        frame: &FrameInfo,
        scan: &ScanInfo,
        worker: &mut dyn Worker,
        finished: &[bool; MAX_COMPONENTS],
    ) -> ScanResult {
        let _s = crate::prof::scope(crate::prof::Stage::DecScan);
        assert!(scan.component_indices.len() <= MAX_COMPONENTS);

        let components: Vec<Component> = scan
            .component_indices
            .iter()
            .map(|&i| frame.components[i].clone())
            .collect();

        // Verify that all required quantization tables has been set.
        if components
            .iter()
            .any(|component| self.quantization_tables[component.quantization_table_index].is_none())
        {
            return Err(Error::Format("use of unset quantization table".to_owned()));
        }

        if self.is_mjpeg {
            fill_default_mjpeg_tables(
                &scan.dc_table_indices,
                &scan.ac_table_indices,
                &mut self.dc_huffman_tables,
                &mut self.ac_huffman_tables,
            );
        }

        // Verify that all required huffman tables has been set.
        if scan.spectral_selection.start == 0
            && scan
                .dc_table_indices
                .iter()
                .any(|&i| self.dc_huffman_tables[i].is_none())
        {
            return Err(Error::Format(
                "scan makes use of unset dc huffman table".to_owned(),
            ));
        }
        if scan.spectral_selection.end > 1
            && scan
                .ac_table_indices
                .iter()
                .any(|&i| self.ac_huffman_tables[i].is_none())
        {
            return Err(Error::Format(
                "scan makes use of unset ac huffman table".to_owned(),
            ));
        }

        // Prepare the worker thread for the work to come.
        for (i, component) in components.iter().enumerate() {
            if finished[i] {
                let row_data = RowData {
                    index: i,
                    recycled: Self::take_plane(&mut self.plane_pool, component),
                    component: component.clone(),
                    quantization_table: self.quantization_tables
                        [component.quantization_table_index]
                        .clone()
                        .unwrap(),
                };

                worker.start(row_data)?;
            }
        }

        // `PROGRESSIVE` also decodes sequential frames whose coefficients are
        // stored, with no component to hand to the worker.
        debug_assert_eq!(PROGRESSIVE, frame.stores_coefficients());
        let is_progressive = PROGRESSIVE;
        let is_interleaved = components.len() > 1;
        // Fuse entropy decode straight into the IDCT when the worker consumes
        // blocks synchronously. That removes the write -> zero -> read round trip
        // through the per-MCU-row coefficient buffer -- 18.8 MB per 1080p frame
        // through a ~60 KB buffer that does not fit in L1 -- and keeps each block
        // in L1 from the symbol loop through the transform.
        //
        // Restricted to baseline interleaved scans: progressive revisits blocks
        // across scans and non-interleaved streams index the row buffer by their
        // position WITHIN a batch, so both still need the buffer.
        let fused_eligible = worker.supports_fused()
            && !is_progressive
            && is_interleaved
            && scan.successive_approximation_high == 0;
        // `supports_fused` is true for exactly the worker `as_immediate`
        // resolves, so this bool decides both paths.
        let use_fused = fused_eligible;
        let mut dummy_block = [0i16; 64];
        let mut huffman = HuffmanDecoder::new(self.warnings.strict);
        huffman.set_twelve_bit(frame.is_twelve_bit());
        let mut dc_predictors = [0i16; MAX_COMPONENTS];
        let mut mcus_left_until_restart = self.restart_interval;
        let mut expected_rst_num = 0;
        // libjpeg's `insufficient_data`: once the segment's data is exhausted
        // (a marker came early, or a restart left one unread), the rest of the
        // segment is NOT decoded from the inserted zero bits, which would turn
        // into arbitrary coefficients under the file's Huffman tables. Its
        // blocks are left zero instead -- uniform grey, as libjpeg-turbo
        // renders them -- or, in a progressive refinement, unchanged.
        let mut insufficient = false;
        // `Concealment::CarryDc`: the DC predictors as they stood at the start
        // of the current MCU (after the last MCU decoded wholly from real
        // data), and the values the rest of a failed segment is filled with.
        let carry_dc = CARRY_DC;
        // `decode_scan` takes this copy for scans that code DC first only.
        let fills_dc = CARRY_DC;
        let mut good_predictors = [0i16; MAX_COMPONENTS];
        let mut fill_predictors = [0i16; MAX_COMPONENTS];
        // libjpeg's `last_good_iMCU_row`: the row of the last MCU that began
        // with data still to read. Smoothing a truncated progressive image
        // needs to know where this scan stopped.
        let mut last_good_row = 0;
        let mut eob_run = 0;
        let mut mcu_row_coefficients = vec![vec![]; components.len()];

        // A fused scan never touches this buffer -- allocating and zeroing it
        // would be pure waste.
        if !is_progressive && !use_fused {
            for (i, component) in components.iter().enumerate().filter(|&(i, _)| finished[i]) {
                let coefficients_per_mcu_row = component.block_size.width as usize
                    * component.vertical_sampling_factor as usize
                    * 64;
                mcu_row_coefficients[i] = vec![0i16; coefficients_per_mcu_row];
            }
        }

        // 4.8.2
        // When reading from the stream, if the data is non-interleaved then an MCU consists of
        // exactly one block (effectively a 1x1 sample).
        let (mcu_horizontal_samples, mcu_vertical_samples) = if is_interleaved {
            let horizontal = components
                .iter()
                .map(|component| component.horizontal_sampling_factor as u16)
                .collect::<Vec<_>>();
            let vertical = components
                .iter()
                .map(|component| component.vertical_sampling_factor as u16)
                .collect::<Vec<_>>();
            (horizontal, vertical)
        } else {
            (vec![1], vec![1])
        };

        // This also affects how many MCU values we read from stream. If it's a non-interleaved stream,
        // the MCUs will be exactly the block count.
        let (max_mcu_x, max_mcu_y) = if is_interleaved {
            (frame.mcu_size.width, frame.mcu_size.height)
        } else if PROGRESSIVE && frame.renders_late() {
            frame.image_blocks(scan.component_indices[0])
        } else {
            (
                components[0].block_size.width,
                components[0].block_size.height,
            )
        };

        // Each component's tables, resolved once for the scan. They are fixed
        // for the whole scan, but were looked up for every MCU -- two double
        // indirections through the scan's table indices and the table `Vec`s,
        // each bounds-checked -- and in a progressive AC scan an MCU is ONE
        // block, so that was per block (~400k times per 2000x1250 decode).
        let tables: [(Option<&HuffmanTable>, Option<&HuffmanTable>); MAX_COMPONENTS] =
            core::array::from_fn(|i| {
                if i < components.len() {
                    (
                        self.dc_huffman_tables[scan.dc_table_indices[i]].as_ref(),
                        self.ac_huffman_tables[scan.ac_table_indices[i]].as_ref(),
                    )
                } else {
                    (None, None)
                }
            });

        for mcu_y in 0..max_mcu_y {
            if mcu_y * 8 >= frame.image_size.height {
                break;
            }

            for mcu_x in 0..max_mcu_x {
                if mcu_x * 8 >= frame.image_size.width {
                    break;
                }

                // Checked before the restart below resets the bit reader.
                if huffman.ran_out() && !insufficient {
                    insufficient = true;
                    segment_ended_early(&mut self.warnings, &huffman)?;
                    // The MCU that ran out was finished from zero bits: its
                    // predictors are not to be trusted, those it started from
                    // are.
                    fill_predictors = good_predictors;
                }
                if !insufficient {
                    last_good_row = mcu_y;
                    if carry_dc {
                        good_predictors = dc_predictors;
                    }
                }

                if self.restart_interval > 0 {
                    if mcus_left_until_restart == 0 {
                        let consumed = process_restart(
                            &mut self.reader,
                            &mut huffman,
                            expected_rst_num,
                            &mut self.warnings,
                        )?;
                        // Section F.2.1.3.1
                        dc_predictors = [0i16; MAX_COMPONENTS];
                        // Section G.1.2.2
                        eob_run = 0;

                        expected_rst_num = (expected_rst_num + 1) % 8;
                        mcus_left_until_restart = self.restart_interval;
                        // A fresh segment has data again -- unless the marker
                        // was left unread, in which case it is empty.
                        if consumed {
                            insufficient = false;
                        }
                    }

                    mcus_left_until_restart -= 1;
                }

                let _bl = crate::prof::scope(crate::prof::Stage::DecBlockLoop);
                // Resolved once per MCU rather than once per block: all six
                // blocks of a 4:2:0 MCU then reach the transform through a
                // STATIC call the optimizer can inline, instead of six indirect
                // ones through `&mut dyn Worker`. The borrow is scoped to this
                // loop so the row-dispatch code below can still use `worker`.
                let mut fused_worker = if use_fused {
                    worker.as_immediate()
                } else {
                    None
                };
                for (i, component) in components.iter().enumerate() {
                    // Hoisted out of the per-BLOCK loops below. All of this is
                    // fixed for the whole component, but it used to be
                    // re-derived ~49k times per 1080p frame: two double
                    // indirections through the scan's table indices plus an
                    // `Option::as_ref`, and a `Range` clone, per block.
                    let (dc_table, ac_table) = tables[i];
                    let spectral_selection = scan.spectral_selection.clone();
                    let blocks_wide = component.block_size.width as usize;
                    let fused = use_fused && finished[i];
                    for v_pos in 0..mcu_vertical_samples[i] {
                        for h_pos in 0..mcu_horizontal_samples[i] {
                            if insufficient {
                                // Leave the block as it is: zero in a fresh row
                                // buffer, untouched in progressive storage. The
                                // fused path has no buffer, so hand the
                                // transform an all-zero block itself. With
                                // `CarryDc`, a scan that codes DC gives the
                                // block its component's last good DC instead.
                                let dc = if fills_dc {
                                    fill_predictors[i] << scan.successive_approximation_low
                                } else {
                                    0
                                };
                                let by = (mcu_y * mcu_vertical_samples[i] + v_pos) as usize;
                                let bx = (mcu_x * mcu_horizontal_samples[i] + h_pos) as usize;
                                if fused {
                                    let mut block = [0i16; 64];
                                    block[0] = dc;
                                    fused_worker
                                        .as_mut()
                                        .unwrap()
                                        .fused_block_inner(i, by, bx, &block, true);
                                } else if fills_dc && is_progressive {
                                    let block = by * blocks_wide + bx;
                                    self.coefficients[scan.component_indices[i]][block * 64] = dc;
                                } else if fills_dc && finished[i] {
                                    let row = if is_interleaved {
                                        0
                                    } else {
                                        mcu_y % component.vertical_sampling_factor as u16
                                    };
                                    let block_y = (row * mcu_vertical_samples[i] + v_pos) as usize;
                                    mcu_row_coefficients[i][(block_y * blocks_wide + bx) * 64] = dc;
                                }
                                continue;
                            }
                            if fills_dc
                                && (PROGRESSIVE
                                    || huffman.at_marker()
                                    || self.reader.buffered().len() < CAREFUL_TAIL)
                            {
                                // `CarryDc`, near the end of the segment's data
                                // (or of the read buffer, which may be it):
                                // decode symbol by symbol and stop where the
                                // real bits do (see `decode_block_careful`).
                                let mut block = [0i16; 64];
                                let (wrote_ac, ran_out) = decode_block_careful(
                                    &mut self.reader,
                                    &mut block,
                                    &mut huffman,
                                    dc_table,
                                    ac_table,
                                    spectral_selection.clone(),
                                    scan.successive_approximation_low,
                                    &mut dc_predictors[i],
                                )?;
                                if ran_out {
                                    insufficient = true;
                                    fill_predictors = dc_predictors;
                                    segment_ended_early(&mut self.warnings, &huffman)?;
                                }
                                let by = (mcu_y * mcu_vertical_samples[i] + v_pos) as usize;
                                let bx = (mcu_x * mcu_horizontal_samples[i] + h_pos) as usize;
                                if fused {
                                    fused_worker
                                        .as_mut()
                                        .unwrap()
                                        .fused_block_inner(i, by, bx, &block, !wrote_ac);
                                } else if is_progressive {
                                    // Coefficient storage: a DC-first scan
                                    // writes the DC alone; a sequential scan
                                    // the frame stores (12-bit, say) writes the
                                    // block, which no scan has touched before,
                                    // and its nonzero mask.
                                    let b = by * blocks_wide + bx;
                                    let c = scan.component_indices[i];
                                    if spectral_selection.end > 1 {
                                        self.coefficients[c][b * 64..b * 64 + 64]
                                            .copy_from_slice(&block);
                                        let mut mask = 0u64;
                                        for zz in 1..64 {
                                            let v = block[UNZIGZAG[zz] as usize & 63];
                                            mask |= u64::from(v != 0) << zz;
                                        }
                                        self.nonzero[c][b] = mask;
                                    } else {
                                        self.coefficients[c][b * 64] = block[0];
                                    }
                                } else if finished[i] {
                                    let row = if is_interleaved {
                                        0
                                    } else {
                                        mcu_y % component.vertical_sampling_factor as u16
                                    };
                                    let block_y = (row * mcu_vertical_samples[i] + v_pos) as usize;
                                    let o = (block_y * blocks_wide + bx) * 64;
                                    mcu_row_coefficients[i][o..o + 64].copy_from_slice(&block);
                                }
                                continue;
                            }
                            if fused {
                                // Stack-local, so it never leaves L1.
                                let mut block = [0i16; 64];
                                let wrote_ac = decode_block(
                                    &mut self.reader,
                                    &mut block,
                                    &mut huffman,
                                    dc_table,
                                    ac_table,
                                    spectral_selection.clone(),
                                    scan.successive_approximation_low,
                                    &mut eob_run,
                                    &mut dc_predictors[i],
                                    NoTrack,
                                )?;
                                let by = (mcu_y * mcu_vertical_samples[i] + v_pos) as usize;
                                let bx = (mcu_x * mcu_horizontal_samples[i] + h_pos) as usize;
                                fused_worker
                                    .as_mut()
                                    .unwrap()
                                    .fused_block_inner(i, by, bx, &block, !wrote_ac);
                                continue;
                            }
                            if is_progressive {
                                let block_y = (mcu_y * mcu_vertical_samples[i] + v_pos) as usize;
                                let block_x = (mcu_x * mcu_horizontal_samples[i] + h_pos) as usize;
                                let block = block_y * blocks_wide + block_x;
                                let component_index = scan.component_indices[i];
                                let coefficients: &mut [i16; 64] = (&mut self.coefficients
                                    [component_index][block * 64..block * 64 + 64])
                                    .try_into()
                                    .unwrap();
                                let nonzero = &mut self.nonzero[component_index][block];
                                if scan.successive_approximation_high == 0 {
                                    decode_block(
                                        &mut self.reader,
                                        coefficients,
                                        &mut huffman,
                                        dc_table,
                                        ac_table,
                                        spectral_selection.clone(),
                                        scan.successive_approximation_low,
                                        &mut eob_run,
                                        &mut dc_predictors[i],
                                        nonzero,
                                    )?;
                                } else {
                                    decode_block_successive_approximation(
                                        &mut self.reader,
                                        coefficients,
                                        nonzero,
                                        &mut huffman,
                                        ac_table,
                                        spectral_selection.clone(),
                                        scan.successive_approximation_low,
                                        &mut eob_run,
                                    )?;
                                }
                                continue;
                            }
                            let coefficients = if finished[i] {
                                // Because the worker thread operates in batches as if we were always interleaved, we
                                // need to distinguish between a single-shot buffer and one that's currently in process
                                // (for a non-interleaved) stream
                                let mcu_batch_current_row = if is_interleaved {
                                    0
                                } else {
                                    mcu_y % component.vertical_sampling_factor as u16
                                };

                                let block_y = (mcu_batch_current_row * mcu_vertical_samples[i]
                                    + v_pos) as usize;
                                let block_x = (mcu_x * mcu_horizontal_samples[i] + h_pos) as usize;
                                let block_offset = (block_y * blocks_wide + block_x) * 64;
                                &mut mcu_row_coefficients[i][block_offset..block_offset + 64]
                            } else {
                                &mut dummy_block[..64]
                            }
                            .try_into()
                            .unwrap();

                            // Not progressive, so not a refinement scan either:
                            // the parser refuses successive approximation in a
                            // sequential scan.
                            decode_block(
                                &mut self.reader,
                                coefficients,
                                &mut huffman,
                                dc_table,
                                ac_table,
                                spectral_selection.clone(),
                                scan.successive_approximation_low,
                                &mut eob_run,
                                &mut dc_predictors[i],
                                NoTrack,
                            )?;
                        }
                    }
                }
            }

            // Send the coefficients from this MCU row to the worker thread for dequantization and idct.
            for (i, component) in components.iter().enumerate() {
                if finished[i] {
                    if use_fused {
                        // Already transformed block-by-block; nothing buffered.
                        continue;
                    }
                    // In the event of non-interleaved streams, if we're still building the buffer out,
                    // keep going; don't send it yet. We also need to ensure we don't skip over the last
                    // row(s) of the image.
                    if !is_interleaved
                        && (u32::from(mcu_y) + 1) * 8 < u32::from(frame.image_size.height)
                        && (mcu_y + 1) % component.vertical_sampling_factor as u16 > 0
                    {
                        continue;
                    }

                    let coefficients_per_mcu_row = component.block_size.width as usize
                        * component.vertical_sampling_factor as usize
                        * 64;

                    // A synchronous worker transforms the row where it lies:
                    // no copy of it, and each block's DC-only test comes from
                    // its `nonzero` mask instead of a scan of 63 coefficients.
                    if is_progressive {
                        if let Some(immediate) = worker.as_immediate() {
                            let worker_mcu_y = if is_interleaved {
                                mcu_y
                            } else {
                                mcu_y / component.vertical_sampling_factor as u16
                            };
                            let offset = worker_mcu_y as usize * coefficients_per_mcu_row;
                            let component_index = scan.component_indices[i];
                            let _d = crate::prof::scope(crate::prof::Stage::DecRowDispatch);
                            immediate.transform_row(
                                i,
                                &self.coefficients[component_index]
                                    [offset..offset + coefficients_per_mcu_row],
                                Some(
                                    &self.nonzero[component_index]
                                        [offset / 64..(offset + coefficients_per_mcu_row) / 64],
                                ),
                            );
                            continue;
                        }
                    }

                    let row_coefficients = if is_progressive {
                        // Because non-interleaved streams will have multiple MCU rows concatenated together,
                        // the row for calculating the offset is different.
                        let worker_mcu_y = if is_interleaved {
                            mcu_y
                        } else {
                            // Explicitly doing floor-division here
                            mcu_y / component.vertical_sampling_factor as u16
                        };

                        let offset = worker_mcu_y as usize * coefficients_per_mcu_row;
                        self.coefficients[scan.component_indices[i]]
                            [offset..offset + coefficients_per_mcu_row]
                            .to_vec()
                    } else {
                        // Refill a buffer the worker has finished with when it
                        // offers one, instead of allocating and zeroing a fresh
                        // Vec for every MCU row of every component (~6.3 MB per
                        // 1080p frame). Workers that ship rows to another thread
                        // cannot return them, and fall back to allocating.
                        let _a = crate::prof::scope(crate::prof::Stage::DecMcuRowAlloc);
                        let replacement = match worker.reclaim_buffer() {
                            Some(mut buf) => {
                                buf.clear();
                                buf.resize(coefficients_per_mcu_row, 0);
                                buf
                            }
                            None => vec![0i16; coefficients_per_mcu_row],
                        };
                        mem::replace(&mut mcu_row_coefficients[i], replacement)
                    };

                    // FIXME: additional potential work stealing opportunities for rayon case if we
                    // also internally can parallelize over components.
                    let _d = crate::prof::scope(crate::prof::Stage::DecRowDispatch);
                    worker.append_row((i, row_coefficients))?;
                }
            }
        }

        let marker = self.finish_scan(&mut huffman)?;
        // In MCU rows of the image: a scan of one component counts its own
        // block rows.
        self.progression.last_good_row = if is_interleaved {
            last_good_row
        } else {
            last_good_row / u16::from(components[0].vertical_sampling_factor)
        };

        if finished.iter().any(|&c| c) {
            // Retrieve all the data from the worker thread.
            let mut data = vec![Vec::new(); frame.components.len()];

            for (i, &component_index) in scan.component_indices.iter().enumerate() {
                if finished[i] {
                    data[component_index] = worker.get_result(i)?;
                }
            }

            Ok((marker, Some(data)))
        } else {
            Ok((marker, None))
        }
    }

    /// A segment's data ran out before its MCUs did: because the whole stream
    /// ended there, or at a marker that came early.
    pub(crate) fn segment_ended_early(&mut self, huffman: &HuffmanDecoder) -> Result<()> {
        segment_ended_early(&mut self.warnings, huffman)
    }

    /// The marker that ends a scan whose MCUs have all been decoded, and the
    /// warnings the scan's bit reader collected along the way.
    pub(crate) fn finish_scan(&mut self, huffman: &mut HuffmanDecoder) -> Result<Option<Marker>> {
        // The scan loops look for exhausted data at the START of each MCU
        // (row, in a lossless scan), so data that ran out inside the scan's
        // LAST one is caught only here. libjpeg-turbo warns the moment the
        // decode needs a bit that is not there (`jpeg_fill_bit_buffer`), last
        // MCU or not, whether a real EOI or the end of the file follows. The
        // pixels are unaffected: that MCU was finished from the zero fill
        // either way. A segment already reported has nothing new to add.
        if huffman.ran_out() {
            segment_ended_early(&mut self.warnings, huffman)?;
        }
        // Whole bytes of the scan's data that no MCU used, here or (below)
        // beyond what the bit reader can hold before it meets a marker.
        let mut extraneous = huffman.unread_bytes() > 0;
        let marker = huffman.take_marker(&mut self.reader)?;
        extraneous |= marker.is_none();
        if extraneous {
            self.warnings.raise(Warning::ExtraneousBytes)?;
        }
        let marker = self.skip_stray_markers(marker)?;
        if huffman.saw_bad_code() {
            self.warnings.raise(Warning::BadHuffmanCode)?;
        }
        if huffman.saw_invalid_value() {
            self.warnings.raise(Warning::InvalidCoefficient)?;
        }
        if huffman.hit_end_of_data() {
            // Data that ran out while MCUs remained has raised `Truncated`
            // already (`segment_ended_early`). Otherwise every MCU of this
            // scan was decoded from real data, and the end was met looking
            // for the marker after it.
            let warning = if self.warnings.as_slice().contains(&Warning::Truncated) {
                Warning::Truncated
            } else {
                self.end_of_data_warning()
            };
            self.warnings.raise(warning)?;
        }
        Ok(marker)
    }

    /// The marker after a scan's data, given the one found there.
    fn skip_stray_markers(&mut self, mut marker: Option<Marker>) -> Result<Option<Marker>> {
        // Some encoders emit a final RST after the entropy-coded data; skip it.
        // A TEM or RES code here is corrupt entropy data that merely looked
        // like a marker (FF followed by a byte below SOF0): skip to the next
        // real marker rather than fail an image whose scan has been decoded --
        // libjpeg-turbo has already output those rows by the time it complains.
        while let Some(Marker::RST(_) | Marker::TEM | Marker::RES) = marker {
            marker = match self.read_marker() {
                Ok(marker) => Some(marker),
                // The marker loop meets the end of the data again, and decides.
                Err(Error::UnexpectedEof) => None,
                Err(error) => return Err(error),
            };
        }
        Ok(marker)
    }
}

/// Skip to the next marker and return it: libjpeg's `next_marker`.
///
/// This should be an error as the JPEG spec doesn't allow extraneous data
/// between marker segments. libjpeg allows it though (with a warning), and there
/// are images in the wild relying on it; the Sony Ericsson P990i is one device
/// that produces them. A stuffed `FF 00` is data, not a marker, and is skipped
/// like any other byte.
///
/// `skipped` is set when anything was skipped (libjpeg's `discarded_bytes`).
/// `Decoder::segment_ended_early` on the warnings alone, for a caller that
/// holds other borrows of the decoder (the scan loop's tables).
#[cold]
fn segment_ended_early(warnings: &mut Warnings, huffman: &HuffmanDecoder) -> Result<()> {
    if huffman.hit_end_of_data() {
        warnings.raise(Warning::Truncated)?;
    }
    warnings.raise(Warning::SegmentEndedEarly)
}

fn next_marker<R: Source>(reader: &mut R, skipped: &mut bool) -> Result<Marker> {
    loop {
        while read_u8(reader)? != 0xFF {
            *skipped = true;
        }

        // Section B.1.1.2
        // All markers are assigned two-byte codes: an X'FF' byte followed by a
        // byte which is not equal to 0 or X'FF' (see Table B.1). Any marker may
        // optionally be preceded by any number of fill bytes, which are bytes
        // assigned code X'FF'.
        let mut byte = read_u8(reader)?;
        while byte == 0xFF {
            byte = read_u8(reader)?;
        }

        if byte != 0x00 {
            return Ok(Marker::from_u8(byte).unwrap());
        }
        *skipped = true;
    }
}

/// [`next_marker`] inside a scan: the end of the data reads as an EOI (see
/// `HuffmanDecoder::end_of_data`), and skipped bytes are a warning.
fn next_marker_in_scan<R: Source>(
    reader: &mut crate::decode::Buffered<R>,
    huffman: &mut HuffmanDecoder,
    warnings: &mut Warnings,
) -> Result<Marker> {
    let mut skipped = false;
    let marker = match next_marker(reader, &mut skipped) {
        Ok(marker) => marker,
        Err(error) => {
            huffman.end_of_data(error)?;
            // `end_of_data` left the EOI pending; it is taken here instead.
            huffman.take_pending_marker();
            Marker::EOI
        }
    };
    if skipped {
        warnings.raise(Warning::ExtraneousBytes)?;
    }
    Ok(marker)
}

/// Cross a restart boundary the way libjpeg-turbo does, instead of failing the
/// image when the marker found there is not the `RST{expected}` due: the
/// equivalent of `process_restart` (jdhuff.c), `read_restart_marker` and
/// `jpeg_resync_to_restart` (jdmarker.c).
///
/// The caller resets its DC predictions and EOB run, advances the expected
/// restart number and reloads the restart counter whatever this returns, as
/// libjpeg does. Returns whether the marker was consumed. `false` means it was
/// left unread in `huffman` (libjpeg's "action 3"): the next segment then reads
/// as empty, and the caller must keep treating its data as exhausted.
pub(crate) fn process_restart<R: Source>(
    reader: &mut crate::decode::Buffered<R>,
    huffman: &mut HuffmanDecoder,
    expected: u8,
    warnings: &mut Warnings,
) -> Result<bool> {
    // Whatever bits remain belong to the segment just finished (padding, or
    // data an over-long segment carried); libjpeg discards them too. Then take
    // the marker the bit reader already ran into, or scan forward to the next
    // one, skipping anything that is not a marker.
    if huffman.unread_bytes() > 0 {
        warnings.raise(Warning::ExtraneousBytes)?;
    }
    let mut marker = match huffman.take_pending_marker() {
        Some(marker) => marker,
        None => next_marker_in_scan(reader, huffman, warnings)?,
    };
    huffman.reset();

    if marker == Marker::RST(expected) {
        return Ok(true);
    }
    // The data ending is what put an EOI where the RST should be, and
    // libjpeg-turbo reports it first: its data source warns "Premature end of
    // JPEG file" as it runs dry, before `read_restart_marker` looks at the
    // marker. Raised here so `warnings()` lists the two in that order.
    if huffman.hit_end_of_data() {
        warnings.raise(Warning::Truncated)?;
    }
    warnings.raise(Warning::RestartMarkerMismatch)?;

    // The restart markers are out of step: a corrupted RST, a dropped segment,
    // or the end of the scan data arriving early. libjpeg cannot back up in
    // the stream, and neither can we, so the choice is made from the marker
    // found:
    //   1. discard it and resume decoding right after it;
    //   2. scan forward to the next marker and decide again;
    //   3. leave it unread, so the coming segment decodes as empty.
    // An RST one or two counts ahead means the expected one was lost: wait for
    // it (3). One or two behind means this segment ran over: advance (2). One
    // further away than that is not trusted for resynchronising at all (1).
    // A code below SOF0 (TEM, RES) cannot be a real marker here and is skipped
    // (2); any other real marker (EOI, SOS, DHT, ...) must not be read past, or
    // the scan would run over its end (3).
    loop {
        let action = match marker {
            Marker::RST(n) => {
                if n == (expected + 1) & 7 || n == (expected + 2) & 7 {
                    3
                } else if n == expected.wrapping_sub(1) & 7 || n == expected.wrapping_sub(2) & 7 {
                    2
                } else {
                    1
                }
            }
            Marker::TEM | Marker::RES => 2,
            _ => 3,
        };
        match action {
            1 => return Ok(true),
            2 => marker = next_marker_in_scan(reader, huffman, warnings)?,
            _ => {
                huffman.set_pending_marker(marker);
                return Ok(false);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
/// What `decode_block` records about the AC coefficients it writes.
trait Track {
    /// The scan is sequential, so its point transform `Al` is zero: the
    /// parser refuses successive approximation outside a progressive frame.
    /// With that a constant, the AC loop drops a shift and the register that
    /// held `Al` (it was reloaded from the stack for every coefficient).
    const SEQUENTIAL: bool;

    /// The coefficient at zigzag position `zz` (1..=63) now holds `v`.
    fn write(&mut self, zz: u8, v: i16);
}

/// Sequential scans: nothing. A zero-sized type, so the sequential
/// `decode_block` has exactly the signature it had before tracking existed (an
/// unused `&mut u64` argument measured +0.5% Ir on sequential decodes).
struct NoTrack;

impl Track for NoTrack {
    const SEQUENTIAL: bool = true;

    #[inline(always)]
    fn write(&mut self, _zz: u8, _v: i16) {}
}

/// Progressive storage: keep the block's `nonzero` mask (see
/// `Decoder::nonzero`) exact.
impl Track for &mut u64 {
    const SEQUENTIAL: bool = false;

    #[inline(always)]
    fn write(&mut self, zz: u8, v: i16) {
        let bit = 1u64 << zz;
        **self = (**self & !bit) | (u64::from(v != 0) << zz);
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_block<R: Source, T: Track>(
    reader: &mut crate::decode::Buffered<R>,
    coefficients: &mut [i16; 64],
    huffman: &mut HuffmanDecoder,
    dc_table: Option<&HuffmanTable>,
    ac_table: Option<&HuffmanTable>,
    spectral_selection: Range<u8>,
    successive_approximation_low: u8,
    eob_run: &mut u16,
    dc_predictor: &mut i16,
    mut track: T,
) -> Result<bool> {
    debug_assert!(!T::SEQUENTIAL || successive_approximation_low == 0);
    let successive_approximation_low = if T::SEQUENTIAL {
        0
    } else {
        successive_approximation_low
    };
    let _s = crate::prof::scope(crate::prof::Stage::DecEntropy);
    // Whether any AC coefficient was written. A written coefficient is never
    // zero (receive_extend of a non-zero magnitude, or an `ac_lut` value), so
    // `false` means exactly "DC only" -- which the IDCT stage otherwise
    // re-derives by scanning all 63 AC positions of every block.
    let mut wrote_ac = false;
    debug_assert_eq!(coefficients.len(), 64);

    if spectral_selection.start == 0 {
        // Section F.2.2.1
        // Figure F.12
        //
        // A scan that codes DC must define a DC table. A file that names one it
        // never defined is malformed, and malformed input is an error, not a
        // panic — this is a decoder for bytes it did not produce.
        let dc_table = match dc_table {
            Some(table) => table,
            None => {
                return Err(Error::Format(
                    "scan codes DC coefficients but defines no DC Huffman table".to_owned(),
                ))
            }
        };
        let diff = match huffman.decode_fast_dc(reader, dc_table)? {
            Some(diff) => diff,
            None => {
                let value = huffman.decode(reader, dc_table)?;
                match value {
                    0 => 0,
                    // Table F.1 stops at 11 (8-bit samples). libjpeg-turbo
                    // reads any category its table check admits, up to 15, so
                    // a damaged stream is not refused for one; the difference
                    // wraps like every other DC overflow does.
                    // Above 11 (Table F.1) only 12-bit samples are valid;
                    // `receive_extend` reports any category too wide.
                    1..=15 => huffman.receive_extend(reader, value)?,
                    _ => {
                        // Section F.1.2.1.1
                        // Table F.1
                        return Err(Error::Format(
                            "invalid DC difference magnitude category".to_owned(),
                        ));
                    }
                }
            }
        };

        // Malicious JPEG files can cause this add to overflow, therefore we use wrapping_add.
        // One example of such a file is tests/crashtest/images/dc-predictor-overflow.jpg
        *dc_predictor = dc_predictor.wrapping_add(diff);
        coefficients[0] = *dc_predictor << successive_approximation_low;
    }

    let mut index = cmp::max(spectral_selection.start, 1);

    if index < spectral_selection.end && *eob_run > 0 {
        *eob_run -= 1;
        return Ok(false);
    }

    // Section F.1.2.2.1
    //
    // Only a scan that actually codes AC coefficients needs an AC table, and
    // the table is resolved ONCE here rather than per symbol (~362k times per
    // 1080p frame).
    //
    // The guard is not decoration. A progressive DC-only scan has Ss=0, Se=0,
    // so the loop below never runs — and libjpeg, mozjpeg and Photoshop all
    // emit DHT segments PER SCAN, defining the AC tables only after the DC scan
    // has been written. Such a scan therefore names an AC table slot that does
    // not exist yet. Demanding the table before the loop panicked on the
    // majority of real progressive JPEGs; a malformed file that genuinely codes
    // AC without a table must be an error, never a panic.
    if index < spectral_selection.end {
        let ac_table = match ac_table {
            Some(table) => table,
            None => {
                return Err(Error::Format(
                    "scan codes AC coefficients but defines no AC Huffman table".to_owned(),
                ))
            }
        };
        // The accumulator lives in locals for the loop (see
        // `HuffmanDecoder::state`) and is handed back before every call that
        // uses the decoder and at every exit; the slow path's own exits leave
        // it in the decoder and leave the block directly.
        'ac: {
            let (mut bits, mut num_bits) = huffman.state();
            while index < spectral_selection.end {
                if num_bits < FAST_BITS {
                    huffman.set_state(bits, num_bits);
                    huffman.refill(reader)?;
                    (bits, num_bits) = huffman.state();
                }
                if let Some((value, run)) =
                    HuffmanDecoder::fast_ac(ac_table, &mut bits, &mut num_bits)
                {
                    if run == AC_EOB {
                        // What the slow path does for r == 0, s == 0.
                        *eob_run = 0;
                        break;
                    }
                    index += run;

                    if index >= spectral_selection.end {
                        // A run past the end of the band: only corrupt data does
                        // this. See `overrun_position`.
                        huffman.invalid_value();
                        let v = value << successive_approximation_low;
                        coefficients[overrun_position(index)] = v;
                        track.write(cmp::min(index, 63), v);
                        wrote_ac = true;
                        break;
                    }

                    let v = value << successive_approximation_low;
                    coefficients[UNZIGZAG[index as usize & 63] as usize & 63] = v;
                    track.write(index & 63, v);
                    wrote_ac = true;
                    index += 1;
                } else {
                    huffman.set_state(bits, num_bits);
                    let byte = huffman.decode(reader, ac_table)?;
                    let r = byte >> 4;
                    let s = byte & 0x0f;

                    if s == 0 {
                        match r {
                            // Run length of 16 zero coefficients. One that
                            // ends past the band is what the fast path reports
                            // as a run past the end.
                            15 => {
                                index += 16;
                                if index > spectral_selection.end {
                                    huffman.invalid_value();
                                }
                            }
                            // An EOBn symbol (0x10..=0xE0) belongs to
                            // progressive AC scans only. A sequential scan
                            // (the one kind that codes DC and AC together)
                            // has none in a valid stream; libjpeg-turbo's
                            // `decode_mcu` reads one as a plain end of block,
                            // with no run bits, and so does this -- reading
                            // it as an EOB run instead skipped the blocks
                            // after it (a DHT with one damaged symbol value).
                            1..=14 if T::SEQUENTIAL || spectral_selection.start == 0 => {
                                huffman.invalid_value();
                                break 'ac;
                            }
                            _ => {
                                *eob_run = (1 << r) - 1;

                                if r > 0 {
                                    *eob_run += huffman.get_bits(reader, r)?;
                                }

                                break 'ac;
                            }
                        }
                    } else {
                        index += r;

                        if index >= spectral_selection.end {
                            huffman.invalid_value();
                            let v =
                                huffman.receive_extend(reader, s)? << successive_approximation_low;
                            coefficients[overrun_position(index)] = v;
                            track.write(cmp::min(index, 63), v);
                            wrote_ac = true;
                            break 'ac;
                        }

                        let v = huffman.receive_extend(reader, s)? << successive_approximation_low;
                        coefficients[UNZIGZAG[index as usize & 63] as usize & 63] = v;
                        track.write(index & 63, v);
                        wrote_ac = true;
                        index += 1;
                    }
                    (bits, num_bits) = huffman.state();
                }
            }
            huffman.set_state(bits, num_bits);
        }
    }

    Ok(wrote_ac)
}

/// Where a coefficient goes whose zero run carried it past the end of its band
/// (`index` is its zigzag position, at or beyond the band's end).
///
/// A valid stream never does this; corrupt entropy data does. libjpeg-turbo
/// still reads the coefficient's bits and stores it: at its zigzag position if
/// that is inside the block, else at position 63, through the sixteen padding
/// entries of `jpeg_natural_order` (`decode_mcu_slow`, jdhuff.c, and
/// `decode_mcu_AC_first`, jdphuff.c). Doing the same -- rather than dropping
/// the coefficient, and on one path its bits too -- keeps a damaged stream in
/// step with libjpeg-turbo, so both show the same garbage and run out of data
/// at the same MCU.
#[cold]
fn overrun_position(index: u8) -> usize {
    usize::from(UNZIGZAG[cmp::min(usize::from(index), 63)])
}

/// Bits `start..end` of a zigzag mask (`start <= 63`, `end <= 64`).
#[inline]
fn band_mask(start: u8, end: u8) -> u64 {
    let below_end = if end >= 64 { !0 } else { (1u64 << end) - 1 };
    below_end & (!0u64 << start)
}

/// Within this many buffered bytes of the end of the read buffer, a
/// `Concealment::CarryDc` scan decodes with `decode_block_careful`: no block
/// can take more (64 codes of at most 16 + 15 bits is 248 bytes, 496 if every
/// byte is stuffed), so the data cannot end inside a block that the fast path
/// decodes. Away from
/// the end of the data this costs speed only, never pixels: while the real
/// bits last, both decode the same.
const CAREFUL_TAIL: usize = 512;

/// `decode_block` for `Concealment::CarryDc` once the bit reader has met the
/// end of the segment's data: the same symbols from the same bits, but each
/// one checked for having reached into the zero fill. The first that did ends
/// the block as an end-of-block would, so the block keeps what the real data
/// gave it -- its DC and leading AC coefficients -- instead of coefficients
/// decoded from zero bits; if the DC itself was not all there, the block takes
/// the last good DC. Returns whether an AC coefficient was written and whether
/// the data ran out in this block. Only for scans that code DC first (a
/// sequential scan, or a progressive DC-first one, `Ah` = 0); while the real
/// bits last it decodes exactly what `decode_block` does.
#[cold]
#[allow(clippy::too_many_arguments)]
fn decode_block_careful<R: Source>(
    reader: &mut crate::decode::Buffered<R>,
    coefficients: &mut [i16; 64],
    huffman: &mut HuffmanDecoder,
    dc_table: Option<&HuffmanTable>,
    ac_table: Option<&HuffmanTable>,
    spectral_selection: Range<u8>,
    successive_approximation_low: u8,
    dc_predictor: &mut i16,
) -> Result<(bool, bool)> {
    debug_assert_eq!(spectral_selection.start, 0);
    let dc_table = dc_table.ok_or_else(|| {
        Error::Format("scan codes DC coefficients but defines no DC Huffman table".to_owned())
    })?;
    let value = huffman.decode(reader, dc_table)?;
    let diff = match value {
        0 => 0,
        1..=15 => {
            if value > huffman.max_dc_category() {
                huffman.invalid_value();
            }
            huffman.receive_extend(reader, value)?
        }
        _ => {
            return Err(Error::Format(
                "invalid DC difference magnitude category".to_owned(),
            ))
        }
    };
    if huffman.ran_out() {
        coefficients[0] = *dc_predictor << successive_approximation_low;
        return Ok((false, true));
    }
    *dc_predictor = dc_predictor.wrapping_add(diff);
    coefficients[0] = *dc_predictor << successive_approximation_low;

    let mut wrote_ac = false;
    let mut index = 1u8;
    if index >= spectral_selection.end {
        return Ok((false, false));
    }
    let ac_table = ac_table.ok_or_else(|| {
        Error::Format("scan codes AC coefficients but defines no AC Huffman table".to_owned())
    })?;
    while index < spectral_selection.end {
        let byte = huffman.decode(reader, ac_table)?;
        if huffman.ran_out() {
            return Ok((wrote_ac, true));
        }
        let r = byte >> 4;
        let s = byte & 0x0f;
        if s == 0 {
            match r {
                15 => {
                    index += 16;
                    if index > spectral_selection.end {
                        huffman.invalid_value();
                    }
                }
                0 => break,
                // An EOB run in a sequential scan: a plain end of block, as
                // in `decode_block`.
                _ => {
                    huffman.invalid_value();
                    break;
                }
            }
            continue;
        }
        index += r;
        if s > huffman.max_ac_category() {
            huffman.invalid_value();
        }
        let v = huffman.receive_extend(reader, s)?;
        if huffman.ran_out() {
            return Ok((wrote_ac, true));
        }
        let v = v << successive_approximation_low;
        if index >= spectral_selection.end {
            huffman.invalid_value();
            coefficients[overrun_position(index)] = v;
            wrote_ac = true;
            break;
        }
        coefficients[UNZIGZAG[index as usize & 63] as usize & 63] = v;
        wrote_ac = true;
        index += 1;
    }
    Ok((wrote_ac, huffman.ran_out()))
}

#[allow(clippy::too_many_arguments)]
fn decode_block_successive_approximation<R: Source>(
    reader: &mut crate::decode::Buffered<R>,
    coefficients: &mut [i16; 64],
    nonzero: &mut u64,
    huffman: &mut HuffmanDecoder,
    ac_table: Option<&HuffmanTable>,
    spectral_selection: Range<u8>,
    successive_approximation_low: u8,
    eob_run: &mut u16,
) -> Result<()> {
    debug_assert_eq!(coefficients.len(), 64);

    let bit = 1 << successive_approximation_low;

    if spectral_selection.start == 0 {
        // Section G.1.2.1

        if huffman.get_bits(reader, 1)? == 1 {
            coefficients[0] |= bit;
        }
    } else {
        // Section G.1.2.3
        //
        // The band is `start..end` in zigzag order, `1 <= start`, `end <= 64`
        // (the parser refuses anything else in a progressive AC scan). It is
        // walked through `nonzero` rather than position by position: the
        // non-zero coefficients each take one correction bit, in zigzag order,
        // and a run of zeros ends on a zero the mask finds directly.
        let end = spectral_selection.end;
        let band = band_mask(spectral_selection.start, end);
        debug_assert_eq!(
            *nonzero,
            (1..64u8).fold(0, |m, k| m
                | (u64::from(coefficients[UNZIGZAG[usize::from(k)] as usize] != 0)
                    << k)),
            "nonzero mask out of step with the coefficients"
        );

        if *eob_run > 0 {
            *eob_run -= 1;
            refine_non_zeroes(reader, coefficients, huffman, *nonzero & band, bit)?;
            return Ok(());
        }

        let mut index = spectral_selection.start;

        // Same reasoning as the first-pass AC loop: resolve the table once, and
        // report a missing one rather than unwrapping into a panic.
        let ac_table = match ac_table {
            Some(table) => table,
            None => {
                return Err(Error::Format(
                    "refinement scan codes AC coefficients but defines no AC Huffman table"
                        .to_owned(),
                ))
            }
        };
        while index < end {
            let byte = huffman.decode_inline(reader, ac_table)?;
            let r = byte >> 4;
            let s = byte & 0x0f;

            // How many zeros the run skips: the coefficient (if any) lands on
            // the zero after them. `None`: to the end of the band.
            let mut zero_run_length = Some(r);
            let mut value = 0;

            match s {
                0 => {
                    match r {
                        15 => {
                            // Run length of 16 zero coefficients: skip 15 and
                            // the value written on the 16th is zero.
                        }
                        _ => {
                            *eob_run = (1 << r) - 1;

                            if r > 0 {
                                *eob_run += huffman.get_bits(reader, r)?;
                            }

                            // Force end of block.
                            zero_run_length = None;
                        }
                    }
                }
                _ => {
                    // The size of a newly non-zero coefficient is always 1.
                    // libjpeg-turbo warns about any other ("bad Huffman code",
                    // `decode_mcu_AC_refine`) and reads it as 1.
                    if s != 1 {
                        huffman.unexpected_code()?;
                    }
                    if huffman.get_bits(reader, 1)? == 1 {
                        value = bit;
                    } else {
                        value = -bit;
                    }
                }
            }

            // `index < end <= 64`, so the shift is in range.
            let ahead = band & (!0u64 << index);
            // The zero the run ends on, or the end of the band when there are
            // not that many zeros left (an end-of-block, a run of sixteen zeros
            // at the end of the band, or corrupt data).
            let target = match zero_run_length {
                Some(run) => {
                    let mut zeros = !*nonzero & ahead;
                    for _ in 0..run {
                        zeros &= zeros.wrapping_sub(1);
                    }
                    if zeros == 0 {
                        end
                    } else {
                        zeros.trailing_zeros() as u8
                    }
                }
                None => end,
            };
            // Every non-zero coefficient the run passes takes a correction bit.
            let before_target = (1u64.checked_shl(u32::from(target)).unwrap_or(0)).wrapping_sub(1);
            refine_non_zeroes(
                reader,
                coefficients,
                huffman,
                *nonzero & ahead & before_target,
                bit,
            )?;
            index = target;

            if value != 0 {
                // `index` is the zero the run ended on -- or, in corrupt data,
                // the end of the band, when there were not that many zeros
                // left; libjpeg-turbo stores the coefficient even then (see
                // `overrun_position`).
                if index >= end {
                    coefficients[overrun_position(index)] = value;
                    *nonzero |= 1u64 << cmp::min(index, 63);
                } else {
                    coefficients[UNZIGZAG[index as usize & 63] as usize & 63] = value;
                    *nonzero |= 1u64 << (index & 63);
                }
            }

            index += 1;
        }
    }

    Ok(())
}

/// One correction bit for each coefficient in `positions` (a zigzag mask of
/// non-zero coefficients), lowest position first.
#[inline]
fn refine_non_zeroes<R: Source>(
    reader: &mut crate::decode::Buffered<R>,
    coefficients: &mut [i16; 64],
    huffman: &mut HuffmanDecoder,
    mut positions: u64,
    bit: i16,
) -> Result<()> {
    while positions != 0 {
        let k = positions.trailing_zeros() as usize;
        positions &= positions - 1;
        let coefficient = &mut coefficients[UNZIGZAG[k] as usize & 63];
        if huffman.get_bits(reader, 1)? == 1 && *coefficient & bit == 0 {
            // Wrapping, as libjpeg-turbo's 16-bit `JCOEF` arithmetic does: only
            // corrupt data can overflow here, and that is not refused. Never to
            // zero, so `nonzero` stays exact: `coefficient & bit == 0` with
            // `bit <= 1 << 13` keeps the sum away from a multiple of 65536.
            if *coefficient > 0 {
                *coefficient = coefficient.wrapping_add(bit);
            } else {
                *coefficient = coefficient.wrapping_sub(bit);
            }
        }
    }
    Ok(())
}

fn compute_image(
    components: &[Component],
    mut data: Vec<Vec<u8>>,
    output_size: Dimensions,
    color_transform: ColorTransform,
    parallel: bool,
) -> Result<Vec<u8>> {
    if data.is_empty() || data.iter().any(Vec::is_empty) {
        return Err(Error::Format("not all components have data".to_owned()));
    }

    if components.len() == 1 {
        let component = &components[0];
        let mut decoded: Vec<u8> = data.remove(0);

        let width = component.size.width as usize;
        let height = component.size.height as usize;
        let size = width * height;
        let line_stride = component.block_size.width as usize * component.dct_scale;

        // if the image width is a multiple of the block size,
        // then we don't have to move bytes in the decoded data
        if usize::from(output_size.width) != line_stride {
            // The first line already starts at index 0, so we need to move only lines 1..height
            // We move from the top down because all lines are being moved backwards.
            for y in 1..height {
                let destination_idx = y * width;
                let source_idx = y * line_stride;
                let end = source_idx + width;
                decoded.copy_within(source_idx..end, destination_idx);
            }
        }
        decoded.resize(size, 0);
        Ok(decoded)
    } else {
        let image =
            compute_image_parallel(components, &data, output_size, color_transform, parallel)?;
        crate::decode::plane_pool::give_back(data);
        Ok(image)
    }
}

#[allow(clippy::type_complexity)]
pub(crate) fn choose_color_convert_func(
    component_count: usize,
    color_transform: ColorTransform,
) -> Result<crate::decode::upsampler::ColorConvertFn> {
    match component_count {
        3 => match color_transform {
            ColorTransform::None => Ok(color_no_convert),
            ColorTransform::Grayscale => Err(Error::Format(
                "Invalid number of channels (3) for Grayscale data".to_string(),
            )),
            ColorTransform::RGB => Ok(color_convert_line_rgb),
            ColorTransform::YCbCr => Ok(color_convert_line_ycbcr),
            ColorTransform::CMYK => Err(Error::Format(
                "Invalid number of channels (3) for CMYK data".to_string(),
            )),
            ColorTransform::YCCK => Err(Error::Format(
                "Invalid number of channels (3) for YCCK data".to_string(),
            )),
            ColorTransform::JcsBgYcc => Err(Error::Unsupported(
                UnsupportedFeature::ColorTransform(ColorTransform::JcsBgYcc),
            )),
            ColorTransform::JcsBgRgb => Err(Error::Unsupported(
                UnsupportedFeature::ColorTransform(ColorTransform::JcsBgRgb),
            )),
            ColorTransform::Unknown => Err(Error::Format("Unknown colour transform".to_string())),
        },
        4 => match color_transform {
            ColorTransform::None => Ok(color_no_convert),
            ColorTransform::Grayscale => Err(Error::Format(
                "Invalid number of channels (4) for Grayscale data".to_string(),
            )),
            ColorTransform::RGB => Err(Error::Format(
                "Invalid number of channels (4) for RGB data".to_string(),
            )),
            ColorTransform::YCbCr => Err(Error::Format(
                "Invalid number of channels (4) for YCbCr data".to_string(),
            )),
            ColorTransform::CMYK => Ok(color_convert_line_cmyk),
            ColorTransform::YCCK => Ok(color_convert_line_ycck),

            ColorTransform::JcsBgYcc => Err(Error::Unsupported(
                UnsupportedFeature::ColorTransform(ColorTransform::JcsBgYcc),
            )),
            ColorTransform::JcsBgRgb => Err(Error::Unsupported(
                UnsupportedFeature::ColorTransform(ColorTransform::JcsBgRgb),
            )),
            ColorTransform::Unknown => Err(Error::Format("Unknown colour transform".to_string())),
        },
        // Unreachable while frame validation admits only 1, 3 or 4 components
        // (and 1 never comes here), but an error, not a panic, if it ever is.
        n => Err(Error::Unsupported(UnsupportedFeature::ComponentCount(
            n as u8,
        ))),
    }
}

fn color_convert_line_rgb(data: &[&[u8]], output: &mut [u8]) {
    assert!(data.len() == 3, "wrong number of components for rgb");
    let [r, g, b]: &[&[u8]; 3] = data.try_into().unwrap();
    for (((chunk, r), g), b) in output
        .chunks_exact_mut(3)
        .zip(r.iter())
        .zip(g.iter())
        .zip(b.iter())
    {
        chunk[0] = *r;
        chunk[1] = *g;
        chunk[2] = *b;
    }
}

fn color_convert_line_ycbcr(data: &[&[u8]], output: &mut [u8]) {
    assert!(data.len() == 3, "wrong number of components for ycbcr");
    let [y, cb, cr]: &[_; 3] = data.try_into().unwrap();

    #[cfg(not(feature = "platform_independent"))]
    let arch_specific_pixels = {
        if let Some(ycbcr) = crate::decode::arch::get_color_convert_line_ycbcr() {
            #[allow(unsafe_code)]
            unsafe {
                ycbcr(y, cb, cr, output)
            }
        } else {
            0
        }
    };

    #[cfg(feature = "platform_independent")]
    let arch_specific_pixels = 0;

    for (((chunk, y), cb), cr) in output
        .chunks_exact_mut(3)
        .zip(y.iter())
        .zip(cb.iter())
        .zip(cr.iter())
        .skip(arch_specific_pixels)
    {
        let (r, g, b) = ycbcr_to_rgb(*y, *cb, *cr);
        chunk[0] = r;
        chunk[1] = g;
        chunk[2] = b;
    }
}

fn color_convert_line_ycck(data: &[&[u8]], output: &mut [u8]) {
    assert!(data.len() == 4, "wrong number of components for ycck");
    let [c, m, y, k]: &[&[u8]; 4] = data.try_into().unwrap();

    for ((((chunk, c), m), y), k) in output
        .chunks_exact_mut(4)
        .zip(c.iter())
        .zip(m.iter())
        .zip(y.iter())
        .zip(k.iter())
    {
        let (r, g, b) = ycbcr_to_rgb(*c, *m, *y);
        chunk[0] = r;
        chunk[1] = g;
        chunk[2] = b;
        chunk[3] = 255 - *k;
    }
}

fn color_convert_line_cmyk(data: &[&[u8]], output: &mut [u8]) {
    assert!(data.len() == 4, "wrong number of components for cmyk");
    let [c, m, y, k]: &[&[u8]; 4] = data.try_into().unwrap();

    for ((((chunk, c), m), y), k) in output
        .chunks_exact_mut(4)
        .zip(c.iter())
        .zip(m.iter())
        .zip(y.iter())
        .zip(k.iter())
    {
        chunk[0] = 255 - c;
        chunk[1] = 255 - m;
        chunk[2] = 255 - y;
        chunk[3] = 255 - k;
    }
}

/// `ColorTransform::None`: the components as stored, interleaved
/// (`C M Y K C M Y K ...` for four components).
///
/// Inherited from jpeg-decoder, this used to copy each component's whole line
/// buffer one after another, so every output row came out as planes
/// (`C..C M..M Y..Y K..K`) in a buffer sized and typed as interleaved -- and
/// it panicked when the line buffers were wider than the row (subsampled
/// components). The line buffers can be longer than the row; only the row's
/// `output.len() / components` pixels are read.
fn color_no_convert(data: &[&[u8]], output: &mut [u8]) {
    let components = data.len();
    if components == 0 {
        return;
    }
    for (i, pixel) in output.chunks_exact_mut(components).enumerate() {
        for (sample, plane) in pixel.iter_mut().zip(data) {
            *sample = plane[i];
        }
    }
}

const FIXED_POINT_OFFSET: i32 = 20;
const HALF: i32 = (1 << FIXED_POINT_OFFSET) / 2;

// ITU-R BT.601
// Based on libjpeg-turbo's jdcolext.c
fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> (u8, u8, u8) {
    let y = y as i32 * (1 << FIXED_POINT_OFFSET) + HALF;
    let cb = cb as i32 - 128;
    let cr = cr as i32 - 128;

    let r = clamp_fixed_point(y + stbi_f2f(1.40200) * cr);
    let g = clamp_fixed_point(y - stbi_f2f(0.34414) * cb - stbi_f2f(0.71414) * cr);
    let b = clamp_fixed_point(y + stbi_f2f(1.77200) * cb);
    (r, g, b)
}

fn stbi_f2f(x: f32) -> i32 {
    (x * ((1 << FIXED_POINT_OFFSET) as f32) + 0.5) as i32
}

fn clamp_fixed_point(value: i32) -> u8 {
    (value >> FIXED_POINT_OFFSET).clamp(0, 255) as u8
}

/// The scalar YCbCr->RGB constants, for the vector kernels to reproduce
/// [`ycbcr_to_rgb`] exactly.
///
/// `y << 20` is a multiple of 2^20 and nothing overflows `i32` (the largest
/// magnitude is under 2^29), so
/// `(y << 20 + HALF + K * c) >> 20 == y + ((HALF + K * c) >> 20)`: a kernel
/// computes the small signed offset `(HALF + K * c) >> 20` in 32-bit lanes,
/// adds it to `y` in 16-bit lanes, and a saturating narrow to `u8` is the
/// scalar's clamp. `K * c` with `c` in `-128..=127` is formed exactly from
/// 16-bit pieces as `(K >> 8) * (c << 8) + (K & 255) * c` where a lane has no
/// 32-bit multiply (`pmaddwd`). `ycc_constants_match_scalar` pins the values
/// and `ycbcr_kernels_match_scalar` checks every kernel on all (cb, cr).
#[allow(dead_code)]
pub(crate) mod ycc_k {
    pub const SHIFT: i32 = 20;
    pub const HALF: i32 = 1 << 19;
    /// `R = y + (HALF + CR_R * cr) >> 20`
    pub const CR_R: i32 = 1470104;
    /// `G = y + (HALF + CB_G * cb + CR_G * cr) >> 20` (signs folded in)
    pub const CB_G: i32 = -360857;
    pub const CR_G: i32 = -748830;
    /// `B = y + (HALF + CB_B * cb) >> 20`
    pub const CB_B: i32 = 1858077;

    /// `[K >> 8, K & 255]`: the 16-bit pair whose dot product with
    /// `[c << 8, c]` is `K * c`, exactly.
    pub const fn split(k: i32) -> [i16; 2] {
        let hi = k >> 8;
        assert!(hi >= i16::MIN as i32 && hi <= i16::MAX as i32);
        [hi as i16, (k & 255) as i16]
    }

    /// The R and B offsets each depend on ONE chroma value, so a 16-bit form
    /// can be proven exact by checking all 256 inputs:
    /// `R = mulhrs(cr << 1, R_MULHRS)` and `B = cb + mulhrs(cb, B_MULHRS)`,
    /// with `mulhrs(x, m) = (x * m + 2^14) >> 15` (`pmulhrsw`).
    /// `mulhrs_forms_match_scalar` is that check. (G depends on both and has
    /// no such form; it keeps the exact 32-bit `split` arithmetic.)
    pub const R_MULHRS: i16 = 22971;
    pub const B_MULHRS: i16 = 25297;
}

#[cfg(test)]
mod ycc_tests {
    use super::*;

    #[test]
    fn mulhrs_forms_match_scalar() {
        let mulhrs = |x: i32, m: i16| (x * i32::from(m) + (1 << 14)) >> 15;
        for c in -128i32..=127 {
            let off = |k: i32| (ycc_k::HALF + k * c) >> ycc_k::SHIFT;
            assert_eq!(
                mulhrs(c << 1, ycc_k::R_MULHRS),
                off(ycc_k::CR_R),
                "R at {c}"
            );
            assert_eq!(c + mulhrs(c, ycc_k::B_MULHRS), off(ycc_k::CB_B), "B at {c}");
        }
    }

    #[test]
    fn ycc_constants_match_scalar() {
        assert_eq!(ycc_k::CR_R, stbi_f2f(1.40200));
        assert_eq!(ycc_k::CB_G, -stbi_f2f(0.34414));
        assert_eq!(ycc_k::CR_G, -stbi_f2f(0.71414));
        assert_eq!(ycc_k::CB_B, stbi_f2f(1.77200));
        assert_eq!(ycc_k::HALF, HALF);
        assert_eq!(ycc_k::SHIFT, FIXED_POINT_OFFSET);
        for k in [ycc_k::CR_R, ycc_k::CB_G, ycc_k::CR_G, ycc_k::CB_B] {
            let [hi, lo] = ycc_k::split(k);
            for c in -128i32..=127 {
                assert_eq!(i32::from(hi) * (c << 8) + i32::from(lo) * c, k * c);
            }
        }
    }

    /// The offset decomposition the kernels use equals `ycbcr_to_rgb` on
    /// every one of the 2^24 inputs.
    #[test]
    fn ycc_offset_form_matches_scalar() {
        let off = |v: i32| (ycc_k::HALF + v) >> ycc_k::SHIFT;
        for cb in 0..=255u8 {
            for cr in 0..=255u8 {
                let (cbs, crs) = (i32::from(cb) - 128, i32::from(cr) - 128);
                let (dr, dg, db) = (
                    off(ycc_k::CR_R * crs),
                    off(ycc_k::CB_G * cbs + ycc_k::CR_G * crs),
                    off(ycc_k::CB_B * cbs),
                );
                for y in 0..=255u8 {
                    let c = |d: i32| (i32::from(y) + d).clamp(0, 255) as u8;
                    assert_eq!(ycbcr_to_rgb(y, cb, cr), (c(dr), c(dg), c(db)));
                }
            }
        }
    }

    /// Every vector YCbCr kernel this CPU can run, against the scalar formula,
    /// on all 65,536 (cb, cr) pairs with three different `y` patterns, at a
    /// line length that leaves a scalar tail.
    #[cfg(not(feature = "platform_independent"))]
    #[test]
    fn ycbcr_kernels_match_scalar() {
        let kernels = crate::decode::arch::all_color_convert_kernels();
        let n = 65536 + 13;
        for (name, kernel) in kernels {
            for pattern in 0..3u32 {
                let mut y = vec![0u8; n];
                let mut cb = vec![0u8; n];
                let mut cr = vec![0u8; n];
                for i in 0..n {
                    let p = (i % 65536) as u32;
                    cb[i] = (p >> 8) as u8;
                    cr[i] = p as u8;
                    y[i] = match pattern {
                        0 => (p.wrapping_mul(2_654_435_761) >> 24) as u8,
                        1 => {
                            if p & 1 == 0 {
                                0
                            } else {
                                255
                            }
                        }
                        _ => (p >> 3) as u8 ^ (p as u8),
                    };
                }
                let mut want = vec![0u8; 3 * n];
                for (i, px) in want.chunks_exact_mut(3).enumerate() {
                    let (r, g, b) = ycbcr_to_rgb(y[i], cb[i], cr[i]);
                    px.copy_from_slice(&[r, g, b]);
                }
                // Odd sub-lengths too, so every kernel's own tail handling runs.
                for len in [n, 1, 7, 8, 9, 15, 16, 17, 31, 33, 47, 1000] {
                    let mut got = vec![0x5Au8; 3 * len];
                    #[allow(unsafe_code)]
                    let done = unsafe { kernel(&y[..len], &cb[..len], &cr[..len], &mut got) };
                    assert!(done <= len, "{name}: claimed {done} of {len}");
                    assert_eq!(
                        got[..3 * done],
                        want[..3 * done],
                        "{name}: pattern {pattern}, len {len}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod color_no_convert_tests {
    #[test]
    fn no_convert_interleaves_components() {
        let (c, m, y, k) = (
            [1u8, 2, 3, 0, 0],
            [4u8, 5, 6, 0, 0],
            [7u8, 8, 9, 0, 0],
            [10u8, 11, 12, 0, 0],
        );
        // Line buffers longer than the row (as with subsampled components).
        let mut out = [0u8; 12];
        super::color_no_convert(&[&c, &m, &y, &k], &mut out);
        assert_eq!(out, [1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 12]);
        let mut out3 = [0u8; 6];
        super::color_no_convert(&[&c, &m, &y], &mut out3);
        assert_eq!(out3, [1, 4, 7, 2, 5, 8]);
    }
}
