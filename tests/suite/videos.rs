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
