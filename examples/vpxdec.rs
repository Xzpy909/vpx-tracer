//! Decodes an IVF file and writes the raw samples, one frame after the other.
//!
//! Usage: `vpxdec INPUT [OUTPUT]`. With `-` as output, the samples go to the standard output.
//! Without an output, this only measures the time.

use std::error::Error;
use std::io::{BufWriter, Write};
use vpx_tracer::{vp8, Codec, DecodeError, Frame, StreamReader};

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let input = arguments.next().ok_or("usage: vpxdec INPUT [OUTPUT]")?;
    let mut output: Option<Box<dyn Write>> = match arguments.next().as_deref() {
        None => None,
        Some("-") => Some(Box::new(std::io::stdout().lock())),
        Some(path) => Some(Box::new(BufWriter::new(std::fs::File::create(path)?))),
    };

    let data = std::fs::read(input)?;
    let packets = StreamReader::new(&data)?;
    let mut decode = decoder(packets.codec())?;
    let mut count = 0;
    let start = std::time::Instant::now();
    for packet in packets {
        for frame in decode(packet?)? {
            count += 1;
            if let Some(output) = &mut output {
                write_frame(output, &frame)?;
            }
        }
    }
    eprintln!("{count} frames in {:.2} seconds", start.elapsed().as_secs_f64());
    Ok(())
}

type Decode = Box<dyn FnMut(&[u8]) -> Result<Vec<Frame>, DecodeError>>;

fn decoder(codec: Codec) -> Result<Decode, Box<dyn Error>> {
    match codec {
        Codec::Vp8 => {
            let mut decoder = vp8::Decoder::new();
            Ok(Box::new(move |packet| decoder.decode(packet)))
        }
        codec => Err(format!("{codec:?} is not supported yet").into()),
    }
}

/// Writes one byte per sample, or two for more than 8 bits, the lower one first.
fn write_frame(output: &mut impl Write, frame: &Frame) -> std::io::Result<()> {
    let size = if frame.bit_depth() == 8 { 1 } else { 2 };
    let mut bytes = Vec::new();
    for plane in frame.planes() {
        for row in plane.rows() {
            bytes.extend(row.iter().flat_map(|sample| sample.to_le_bytes().into_iter().take(size)));
        }
    }
    output.write_all(&bytes)
}
