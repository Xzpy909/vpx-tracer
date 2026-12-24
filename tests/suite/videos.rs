//! What the tests for both formats need.

use std::process::Command;
use vpx_tracer::{Frame, StreamReader};

/// The packets of an IVF file.
pub fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    StreamReader::new(data).unwrap().map(|packet| packet.unwrap().to_vec()).collect()
}

/// Puts packets into an IVF file.
pub fn to_ivf(codec: &[u8; 4], (width, height): (u16, u16), packets: &[Vec<u8>]) -> Vec<u8> {
    let mut file = b"DKIF\0\0\x20\0".to_vec();
    file.extend_from_slice(codec);
    file.extend_from_slice(&width.to_le_bytes());
    file.extend_from_slice(&height.to_le_bytes());
    for number in [30, 1, packets.len() as u32, 0] {
        file.extend_from_slice(&number.to_le_bytes());
    }
    for (time, packet) in packets.iter().enumerate() {
        file.extend_from_slice(&(packet.len() as u32).to_le_bytes());
        file.extend_from_slice(&(time as u64).to_le_bytes());
        file.extend_from_slice(packet);
    }
    file
}

/// The samples of a frame as FFmpeg writes them: one or two bytes each, the lower one first.
pub fn raw_samples(frame: &Frame) -> Vec<u8> {
    let size = if frame.bit_depth() == 8 { 1 } else { 2 };
    let mut bytes = Vec::new();
    for plane in frame.planes() {
        for &sample in plane.rows().flatten() {
            bytes.extend_from_slice(&sample.to_le_bytes()[..size]);
        }
    }
    bytes
}

/// The FNV-1a checksum of all samples.
pub fn checksum(frames: &[Frame]) -> u64 {
    frames.iter().flat_map(raw_samples).fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Numbers that look random, but are the same each time.
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Random(seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as usize % limit
    }
}

/// Writes bits for the arithmetic decoder.
pub struct BoolWriter {
    bytes: Vec<u8>,
    low: u64,
    range: u64,
    /// How many bits of `low` are above the eight in use.
    bits: u32,
}

impl BoolWriter {
    pub fn new() -> Self {
        BoolWriter { bytes: Vec::new(), low: 0, range: 255, bits: 0 }
    }

    pub fn write(&mut self, bit: bool, probability: u8) {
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

    pub fn write_number(&mut self, value: usize, bits: u32) {
        for i in (0..bits).rev() {
            self.write(value >> i & 1 == 1, 128);
        }
    }

    /// The bytes so far. The decoder reads the rest from whatever comes after them.
    pub fn finish(mut self) -> Vec<u8> {
        self.write_number(0, 16);
        self.bytes
    }
}

/// Runs FFmpeg and gives what it writes.
pub fn ffmpeg(arguments: &[&str]) -> Vec<u8> {
    let mut command = Command::new("ffmpeg");
    let output = command.args(["-nostdin", "-v", "error"]).args(arguments).output().unwrap();
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "ffmpeg {arguments:?}: {message}");
    output.stdout
}

/// Checks that the frames are the same as the raw samples from another decoder.
pub fn assert_same(name: &str, frames: &[Frame], expected: &[u8]) {
    let mut rest = expected;
    for (i, frame) in frames.iter().enumerate() {
        let samples = raw_samples(frame);
        assert!(rest.starts_with(&samples), "{name}: frame {i} is different");
        rest = &rest[samples.len()..];
    }
    assert!(rest.is_empty(), "{name}: some frames are missing");
}

/// The MD5 checksum, in hexadecimal digits.
pub fn md5(data: &[u8]) -> String {
    const SHIFTS: [[u32; 4]; 4] =
        [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&(8 * data.len() as u64).to_le_bytes());
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    for block in message.chunks_exact(64) {
        let [mut a, mut b, mut c, mut d] = state;
        for i in 0..64 {
            let (mix, word) = match i / 16 {
                0 => (b & c | !b & d, i),
                1 => (d & b | !d & c, 5 * i + 1),
                2 => (b ^ c ^ d, 3 * i + 5),
                _ => (c ^ (b | !d), 7 * i),
            };
            let word = &block[word % 16 * 4..][..4];
            let word = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            let constant = (((i + 1) as f64).sin().abs() * 4_294_967_296.0) as u32;
            let sum = a.wrapping_add(mix).wrapping_add(constant).wrapping_add(word);
            (a, d, c) = (d, c, b);
            b = b.wrapping_add(sum.rotate_left(SHIFTS[i / 16][i % 4]));
        }
        for (state, value) in state.iter_mut().zip([a, b, c, d]) {
            *state = state.wrapping_add(value);
        }
    }
    state.iter().flat_map(|word| word.to_le_bytes()).map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn md5_is_right() {
    assert_eq!(md5(b""), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(md5(b"message digest"), "f96b697d7cb7938d525a2f31aaf161d0");
    assert_eq!(md5(&b"1234567890".repeat(8)), "57edf4a22be3c955ac49da2e2107b67a");
}
