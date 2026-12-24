//! Streams with random contents.
//!
//! Every sequence of bytes after the headers is valid VP8, so random ones reach what encoders
//! hardly ever use: motion far outside of the frame, every mode next to every other one, all
//! versions, and unusual reference frames.

use crate::videos::{assert_same, checksum, ffmpeg, raw_samples, to_ivf, Random};
use crate::vp8::decode;

#[path = "../../src/vp8/tables.rs"]
#[allow(dead_code)]
mod tables;
use tables::COEFFICIENT_UPDATES;

/// Writes bits for the arithmetic decoder.
struct BoolWriter {
    bytes: Vec<u8>,
    low: u64,
    range: u64,
    /// How many bits of `low` are above the eight in use.
    bits: u32,
}

impl BoolWriter {
    fn new() -> Self {
        BoolWriter { bytes: Vec::new(), low: 0, range: 255, bits: 0 }
    }

    fn write(&mut self, bit: bool, probability: u8) {
        let split = 1 + (((self.range - 1) * u64::from(probability)) >> 8);
        if bit {
            self.low += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        while self.range < 128 {
            self.range *= 2;
            self.low *= 2;
            self.bits += 1;
            if self.bits == 8 {
                self.bits = 0;
                if self.low >> 16 & 1 == 1 {
                    // Carry over to the bytes before.
                    for byte in self.bytes.iter_mut().rev() {
                        *byte = byte.wrapping_add(1);
                        if *byte != 0 {
                            break;
                        }
                    }
                }
                self.bytes.push((self.low >> 8) as u8);
                self.low &= 0xff;
            }
        }
    }

    fn write_number(&mut self, value: usize, bits: u32) {
        for i in (0..bits).rev() {
            self.write(value >> i & 1 == 1, 128);
        }
    }

    /// The bytes so far. The decoder reads the rest from whatever comes after them.
    fn finish(mut self) -> Vec<u8> {
        self.write_number(0, 16);
        self.bytes
    }
}

/// Writes a number with its sign after a set flag, or only the flag.
fn write_optional(bits: &mut BoolWriter, random: &mut Random, length: u32) {
    let is_there = random.below(3) > 0;
    bits.write(is_there, 128);
    if is_there {
        bits.write_number(random.below(1 << length), length);
        bits.write_number(random.below(2), 1);
    }
}

/// Replaces all coefficient probabilities by ones that make large values unlikely.
fn write_coefficient_probabilities(bits: &mut BoolWriter, random: &mut Random) {
    for update in COEFFICIENT_UPDATES.as_flattened().as_flattened().as_flattened().chunks(11) {
        for (i, &update) in update.iter().enumerate() {
            bits.write(true, update);
            let probability = match i {
                3 => 128 + random.below(128),
                6 | 8 => 255,
                _ => random.below(256),
            };
            bits.write_number(probability, 8);
        }
    }
}

/// A frame with a header that makes sense, and random bytes after it.
fn frame(
    random: &mut Random,
    version: usize,
    key_frame: Option<(u16, u16)>,
    mbs: usize,
) -> Vec<u8> {
    let mut bits = BoolWriter::new();
    let one_in = |random: &mut Random, n: usize| usize::from(random.below(n) == 0);
    if key_frame.is_some() {
        bits.write_number(random.below(4), 2);
    }
    // Segments
    let has_segments = one_in(random, 2);
    bits.write_number(has_segments, 1);
    if has_segments == 1 {
        let (has_map, has_values) = (one_in(random, 2), one_in(random, 2));
        bits.write_number(has_map, 1);
        bits.write_number(has_values, 1);
        if has_values == 1 {
            bits.write_number(random.below(2), 1);
            for length in [7, 7, 7, 7, 6, 6, 6, 6] {
                write_optional(&mut bits, random, length);
            }
        }
        if has_map == 1 {
            for _ in 0..3 {
                bits.write_number(1, 1);
                bits.write_number(random.below(256), 8);
            }
        }
    }
    // The loop filter
    bits.write_number(random.below(2), 1);
    let level = if random.below(4) == 0 { 0 } else { random.below(64) };
    bits.write_number(level, 6);
    bits.write_number(random.below(8), 3);
    let has_adjustments = random.below(2);
    bits.write_number(has_adjustments, 1);
    if has_adjustments == 1 {
        let changes = random.below(2);
        bits.write_number(changes, 1);
        for _ in 0..8 * changes {
            write_optional(&mut bits, random, 6);
        }
    }
    let partitions = random.below(4);
    bits.write_number(partitions, 2);
    // Small steps keep the picture from being only black and white.
    let quantizer = if random.below(4) == 0 { random.below(128) } else { random.below(12) };
    bits.write_number(quantizer, 7);
    for _ in 0..5 {
        write_optional(&mut bits, random, 4);
    }
    if key_frame.is_none() {
        let (golden, alternate) = (one_in(random, 4), one_in(random, 4));
        bits.write_number(golden, 1);
        bits.write_number(alternate, 1);
        for is_new in [golden, alternate] {
            if is_new == 0 {
                bits.write_number(random.below(3), 2);
            }
        }
        bits.write_number(random.below(4), 2);
    }
    // Whether to keep the probabilities, and whether later frames can refer to this one
    bits.write_number(random.below(2), 1);
    if key_frame.is_none() {
        bits.write_number(random.below(2), 1);
    }
    // Without this, most coefficients would be so large that they overflow, and what happens then
    // is different in each decoder.
    write_coefficient_probabilities(&mut bits, random);
    // The random bytes start with the other probabilities, and then come the modes.
    let mut first = bits.finish();
    first.extend((0..1500 + mbs * 100).map(|_| random.below(256) as u8));

    let is_shown = random.below(8) > 0;
    let tag = usize::from(key_frame.is_none())
        | version << 1
        | usize::from(is_shown) << 4
        | first.len() << 5;
    let mut data = tag.to_le_bytes()[..3].to_vec();
    if let Some((width, height)) = key_frame {
        data.extend_from_slice(&[0x9d, 0x01, 0x2a]);
        data.extend_from_slice(&width.to_le_bytes());
        data.extend_from_slice(&height.to_le_bytes());
    }
    data.extend(first);
    let count = 1 << partitions;
    let size = mbs * 1000 / count + 2000;
    for _ in 1..count {
        data.extend_from_slice(&size.to_le_bytes()[..3]);
    }
    for _ in 0..count {
        // No encoder starts with 255, because the range of the arithmetic coder ends before it.
        data.push(random.below(255) as u8);
        data.extend((1..size).map(|_| random.below(256) as u8));
    }
    data
}

/// A video with random contents.
fn video(seed: u64) -> Vec<u8> {
    let random = &mut Random::new(seed);
    let size = (1 + random.below(80) as u16, 1 + random.below(80) as u16);
    let mbs = usize::from(size.0.div_ceil(16)) * usize::from(size.1.div_ceil(16));
    let version = (seed % 4) as usize;
    let packets: Vec<_> =
        (0..12).map(|i| frame(random, version, (i % 8 == 0).then_some(size), mbs)).collect();
    to_ivf(b"VP80", size, &packets)
}

/// The checksums are those of libvpx.
#[test]
fn random_streams() {
    let expected = [
        0x3a83_255f_ed85_84f0,
        0xdf4b_fd27_f527_cd42,
        0x3498_7c11_96b6_e1d5,
        0xda2f_6bd0_fd93_7e61,
        0x4d21_8087_cea8_9556,
        0x46b7_d229_dd31_0418,
        0x1689_1a6d_79b7_c1b9,
        0x8d93_dd33_b2c3_02ff,
        0xc5ab_227e_2916_5826,
        0xa20f_49f0_5e7c_c91e,
        0x27e6_bd76_8b91_fd59,
        0x6f11_63f5_d0cd_53ea,
        0xbf01_e2d2_eafe_604b,
        0x1346_cb84_1c43_2b7f,
        0x3a55_2414_62bb_47a9,
        0x7d2b_2e02_1c6d_1a97,
    ];
    for (seed, expected) in expected.into_iter().enumerate() {
        let frames = decode(&video(seed as u64)).unwrap();
        assert_eq!(checksum(&frames), expected, "seed {seed}");
    }
}

#[test]
#[ignore = "needs ffmpeg"]
fn random_streams_are_like_libvpx() {
    let first = std::env::var("VPX_SEED").map_or(0, |seed| seed.parse().unwrap());
    let path = format!("{}/vp8-random.ivf", env!("CARGO_TARGET_TMPDIR"));
    for seed in first..first + 300 {
        let video = video(seed);
        std::fs::write(&path, &video).unwrap();
        let output = ["-fps_mode", "passthrough", "-f", "rawvideo", "-"];
        let expected = ffmpeg(&[&["-c:v", "libvpx", "-i", &path][..], &output].concat());
        let frames = decode(&video).unwrap();
        if seed % 4 < 3 {
            assert_same(&format!("seed {seed}"), &frames, &expected);
            continue;
        }
        // For version 3, libvpx before the end of 2026 can leave out chroma blocks that are just
        // outside of the frame.
        let mut rest = &expected[..];
        for (i, frame) in frames.iter().enumerate() {
            let samples = raw_samples(frame);
            let luma = frame.width() * frame.height();
            assert!(samples[..luma] == rest[..luma], "seed {seed}: frame {i} is different");
            rest = &rest[samples.len()..];
        }
        assert!(rest.is_empty(), "seed {seed}: some frames are missing");
    }
}
