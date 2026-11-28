//! Recover-mode parity sweep.
//!
//! Usage: recover_parity <list.tsv> [pnm_dir [src_pnm_dir]]
//!
//! `list.tsv` lines: `set<TAB>damaged.jpg<TAB>source.jpg-or-empty`. For every
//! file it prints one TSV row: the outcome of this tree's decoder in recover
//! and strict mode, of rusty_jpeg 0.5.0 (recover) and of zune-jpeg 0.5.15
//! (lenient), each with PSNR against the clean source decoded by this tree.
//! When `pnm_dir` holds `<stem>.ppm`/`.pgm`/`.pnm` written by libjpeg-turbo's
//! djpeg, its PSNR is printed too: against libjpeg-turbo's own decode of the
//! source when `src_pnm_dir` holds it (`<source stem>.pnm`), so the two
//! decoders' IDCT rounding does not enter the comparison.

#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

use std::path::Path;

type Pixels = Option<(usize, usize, usize, Vec<u8>)>;

struct Out {
    status: String,
    warnings: String,
    pixels: Pixels,
}

macro_rules! rj_decode {
    ($krate:ident, $b:expr, $strict:expr) => {{
        rj_decode!($krate, $b, $strict, |_d: &mut $krate::decode::Decoder<
            &[u8],
        >| {})
    }};
    ($krate:ident, $b:expr, $strict:expr, $setup:expr) => {{
        let mut d = $krate::decode::Decoder::new($b);
        d.set_strict($strict);
        ($setup)(&mut d);
        d.set_single_threaded(true);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.decode()));
        let w: Vec<String> = d.warnings().iter().map(|w| format!("{:?}", w)).collect();
        match r {
            Err(_) => Out {
                status: "PANIC".into(),
                warnings: String::new(),
                pixels: None,
            },
            Ok(Err(e)) => Out {
                status: format!("ERR:{}", e),
                warnings: w.join(","),
                pixels: None,
            },
            Ok(Ok(_)) if d.info().is_none() => Out {
                status: "OK-noinfo".into(),
                warnings: w.join(","),
                pixels: None,
            },
            Ok(Ok(px)) => {
                let info = d.info().unwrap();
                let ch = info.pixel_format.pixel_bytes();
                Out {
                    status: "OK".into(),
                    warnings: w.join(","),
                    pixels: Some((info.width as usize, info.height as usize, ch, px)),
                }
            }
        }
    }};
}

fn zune_decode(b: &[u8], want_ch: Option<usize>) -> Out {
    use zune_core::bytestream::ZCursor;
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;
    let r = std::panic::catch_unwind(|| {
        let opts = DecoderOptions::default()
            .set_strict_mode(false)
            .set_max_width(65535)
            .set_max_height(65535);
        let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(b), opts);
        dec.decode_headers().map_err(|e| format!("{:?}", e))?;
        let (w, h) = dec.dimensions().ok_or("no dims")?;
        let input = dec.input_colorspace().ok_or("no cs")?;
        let (cs, ch) = match (input, want_ch) {
            (_, Some(1)) | (ColorSpace::Luma, None) | (ColorSpace::LumaA, None) => {
                (ColorSpace::Luma, 1)
            }
            (_, Some(4)) | (ColorSpace::CMYK, None) | (ColorSpace::YCCK, None) => {
                (ColorSpace::CMYK, 4)
            }
            _ => (ColorSpace::RGB, 3),
        };
        dec.set_options(dec.options().jpeg_set_out_colorspace(cs));
        let px = dec.decode().map_err(|e| format!("{:?}", e))?;
        Ok::<_, String>((w, h, ch, px))
    });
    match r {
        Err(_) => Out {
            status: "PANIC".into(),
            warnings: String::new(),
            pixels: None,
        },
        Ok(Err(e)) => Out {
            status: format!("ERR:{}", e),
            warnings: String::new(),
            pixels: None,
        },
        Ok(Ok((w, h, ch, px))) => Out {
            status: "OK".into(),
            warnings: String::new(),
            pixels: Some((w, h, ch, px)),
        },
    }
}

fn read_pnm(p: &Path) -> Pixels {
    let b = std::fs::read(p).ok()?;
    let ch = match b.get(..2)? {
        b"P6" => 3,
        b"P5" => 1,
        _ => return None,
    };
    let mut fields = Vec::new();
    let mut i = 2;
    while fields.len() < 3 {
        while b.get(i)?.is_ascii_whitespace() {
            i += 1;
        }
        let s = i;
        while !b.get(i)?.is_ascii_whitespace() {
            i += 1;
        }
        fields.push(std::str::from_utf8(&b[s..i]).ok()?.parse::<usize>().ok()?);
    }
    i += 1;
    Some((fields[0], fields[1], ch, b[i..].to_vec()))
}

fn psnr(a: &Pixels, src: &Pixels) -> String {
    match (a, src) {
        (Some((w, h, c, p)), Some((sw, sh, sc, s)))
            if w == sw && h == sh && c == sc && p.len() == s.len() =>
        {
            let se: f64 = p
                .iter()
                .zip(s)
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum();
            if se == 0.0 {
                return "inf".into();
            }
            let mse = se / p.len() as f64;
            format!("{:.2}", 10.0 * (255.0f64 * 255.0 / mse).log10())
        }
        (Some(_), Some(_)) => "shape".into(),
        _ => "-".into(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let list = std::fs::read_to_string(&args[1]).expect("list");
    let pnm_dir = args.get(2).map(Path::new);
    let src_pnm_dir = args.get(3).map(Path::new);
    println!("set\tfile\tnew\tnew_warn\tnew_db\tstrict\tbase\tbase_warn\tbase_db\tzune\tzune_db\tlj_db\tsame_as_base\tcarry\tcarry_warn\tcarry_db\tcarry_same\tpx_same");
    for line in list.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 2 {
            continue;
        }
        let (set, path) = (f[0], f[1]);
        let b = std::fs::read(path).expect(path);
        let src = f.get(2).filter(|s| !s.is_empty()).and_then(|s| {
            let sb = std::fs::read(s).expect(s);
            rj_decode!(rusty_jpeg, &sb[..], false).pixels
        });
        let n = rj_decode!(rusty_jpeg, &b[..], false);
        let st = rj_decode!(rusty_jpeg, &b[..], true);
        let o = rj_decode!(rusty_jpeg_base, &b[..], false);
        let c = rj_decode!(
            rusty_jpeg,
            &b[..],
            false,
            |d: &mut rusty_jpeg::decode::Decoder<&[u8]>| {
                d.set_concealment(rusty_jpeg::decode::Concealment::CarryDc)
            }
        );
        let want = src.as_ref().map(|s| s.2).or(n.pixels.as_ref().map(|p| p.2));
        let z = zune_decode(&b, want);
        let stem = Path::new(path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .to_string();
        let lj = pnm_dir.and_then(|d| {
            read_pnm(&d.join(format!("{stem}.ppm")))
                .or_else(|| read_pnm(&d.join(format!("{stem}.pgm"))))
                .or_else(|| read_pnm(&d.join(format!("{stem}.pnm"))))
        });
        let lj_src = src_pnm_dir.and_then(|d| {
            let s = Path::new(f.get(2)?)
                .file_stem()?
                .to_string_lossy()
                .to_string();
            read_pnm(&d.join(format!("{s}.pnm")))
        });
        let lj_src = lj_src.map(Some);
        let same = match (&n.pixels, &o.pixels) {
            (Some(a), Some(b)) => (a.3 == b.3 && n.warnings == o.warnings).to_string(),
            _ => "-".into(),
        };
        let px_same = match (&n.pixels, &o.pixels) {
            (Some(a), Some(b)) => (a.3 == b.3).to_string(),
            _ => (n.status == o.status).to_string(),
        };
        let carry_same = match (&n.pixels, &c.pixels) {
            (Some(a), Some(b)) => (a.3 == b.3).to_string(),
            _ => "-".into(),
        };
        // `RP_DUMP=<dir>`: write each decode as PNM for a look by eye.
        if let Some(dir) = std::env::var_os("RP_DUMP") {
            for (tag, px) in [
                ("new", &n.pixels),
                ("carry", &c.pixels),
                ("zune", &z.pixels),
                ("src", &src),
            ] {
                if let Some((w, h, ch, p)) = px {
                    if *ch == 1 || *ch == 3 {
                        let mut out = format!("P{}\n{w} {h}\n255\n", if *ch == 1 { 5 } else { 6 })
                            .into_bytes();
                        out.extend_from_slice(p);
                        let _ =
                            std::fs::write(Path::new(&dir).join(format!("{stem}.{tag}.pnm")), out);
                    }
                }
            }
        }
        let short = |s: &str| {
            s.chars()
                .take(90)
                .collect::<String>()
                .replace(['\t', '\n', '\r'], " ")
        };
        println!(
            "{set}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{same}\t{}\t{}\t{}\t{carry_same}\t{px_same}",
            Path::new(path).file_name().unwrap().to_string_lossy(),
            short(&n.status),
            n.warnings,
            psnr(&n.pixels, &src),
            short(&st.status),
            short(&o.status),
            o.warnings,
            psnr(&o.pixels, &src),
            short(&z.status),
            psnr(&z.pixels, &src),
            psnr(&lj, lj_src.as_ref().unwrap_or(&src)),
            short(&c.status),
            c.warnings,
            psnr(&c.pixels, &src),
        );
    }
}
