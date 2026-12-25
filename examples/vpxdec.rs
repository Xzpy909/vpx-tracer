//! Decodes an IVF file and writes the raw samples, one frame after the other.
//!
//! Usage: `vpxdec [--threads COUNT] INPUT [OUTPUT]`. With `-` as output, the samples go to the
//! standard output. Without an output, this only measures the time. Only VP9 uses more than one
//! thread.

use std::collections::VecDeque;
use std::error::Error;
use std::io::{BufWriter, Write};
use vpx_tracer::{vp8, vp9, Codec, DecodeError, Frame, StreamReader};

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: vpxdec [--threads COUNT] INPUT [OUTPUT]";
    let mut arguments = std::env::args().skip(1).peekable();
    let mut threads = None;
    if arguments.next_if(|argument| argument == "--threads").is_some() {
        threads = Some(arguments.next().ok_or(USAGE)?.parse()?);
    }
    let input = arguments.next().ok_or(USAGE)?;
    let mut output: Option<Box<dyn Write>> = match arguments.next().as_deref() {
        None => None,
        Some("-") => Some(Box::new(std::io::stdout().lock())),
        Some(path) => Some(Box::new(BufWriter::new(std::fs::File::create(path)?))),
    };

    let data = std::fs::read(input)?;
    let packets = StreamReader::new(&data)?;
    let mut decode = decoder(packets.codec(), threads)?;
    let mut count = 0;
    // A few frames wait here, so that several threads have enough to do. With one thread, it is better
    // to use the samples while they are still in the cache.
    let delay = if threads == Some(1) { 0 } else { 8 };
    let mut waiting = VecDeque::new();
    let mut finish = |frame: Frame| match &mut output {
        Some(output) => write_frame(output, &frame),
        None => {
            // This waits for the samples.
            for plane in frame.planes() {
                let last = plane.height() - 1;
                if plane.row_8(last).is_none() {
                    plane.row(last);
                }
            }
            Ok(())
        }
    };
    let start = std::time::Instant::now();
    for packet in packets {
        for frame in decode(packet?)? {
            count += 1;
            waiting.push_back(frame);
        }
        if waiting.len() > delay {
            waiting.pop_front().map_or(Ok(()), &mut finish)?;
        }
    }
    waiting.into_iter().try_for_each(finish)?;
    eprintln!("{count} frames in {:.3} seconds", start.elapsed().as_secs_f64());
    Ok(())
}

type Decode = Box<dyn FnMut(&[u8]) -> Result<Vec<Frame>, DecodeError>>;

fn decoder(codec: Codec, threads: Option<usize>) -> Result<Decode, Box<dyn Error>> {
    match codec {
        Codec::Vp8 => {
            let mut decoder = vp8::Decoder::new();
            Ok(Box::new(move |packet| decoder.decode(packet)))
        }
        Codec::Vp9 => {
            let mut decoder = vp9::Decoder::new();
            if let Some(threads) = threads {
                decoder.set_threads(threads);
            }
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
        for y in 0..plane.height() {
            match plane.row_8(y) {
                Some(row) => bytes.extend_from_slice(row),
                None => {
                    let samples = plane.row(y).iter();
                    bytes.extend(
                        samples.flat_map(|sample| sample.to_le_bytes().into_iter().take(size)),
                    );
                }
            }
        }
    }
    output.write_all(&bytes)
}
