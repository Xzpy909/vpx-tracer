//! Compares every pixel with libvpx.
//!
//! These tests need an `ffmpeg` that has libvpx, or the official test vectors:
//! `cargo test -- --ignored`.

use crate::videos::{assert_same, ffmpeg, md5, packets, raw_samples};
use crate::vp9::decode;
use std::path::{Path, PathBuf};
use vpx_tracer::vp9::Decoder;

const SOURCES: [(&str, &str); 3] = [
    ("zoom", "mandelbrot=size=352x288:rate=10:start_scale=0.4:end_scale=0.05:end_pts=60"),
    ("shapes", "testsrc2=size=638x238:rate=5"),
    ("noise", "mandelbrot=size=209x113:rate=10,noise=alls=30:allf=t"),
];

/// Encoder options, without the quality.
const OPTIONS: [&str; 10] = [
    "-pix_fmt yuv420p -g 1 -cpu-used 4",
    "-pix_fmt yuv420p -cpu-used 1 -g 9 -auto-alt-ref 1 -lag-in-frames 12",
    "-pix_fmt yuv420p -deadline realtime -cpu-used 8 -error-resilient 1 -aq-mode 3",
    "-pix_fmt yuv420p -cpu-used 3 -tile-columns 1 -tile-rows 2 -aq-mode 1",
    "-pix_fmt yuv420p -cpu-used 3 -tune-content screen -frame-parallel 1 -sharpness 5",
    "-pix_fmt yuv444p -cpu-used 3",
    "-pix_fmt yuv440p -cpu-used 3 -aq-mode 2",
    "-pix_fmt yuv422p10le -cpu-used 3",
    "-pix_fmt yuv420p12le -cpu-used 3 -auto-alt-ref 1 -lag-in-frames 12",
    "-pix_fmt yuv420p10le -cpu-used 5 -tile-rows 1",
];

#[test]
#[ignore = "needs ffmpeg"]
fn encoded_videos() {
    std::thread::scope(|scope| {
        for (name, source) in SOURCES {
            scope.spawn(move || {
                for (i, options) in OPTIONS.iter().enumerate() {
                    for quality in ["0", "20", "55"] {
                        let name = format!("{name}-{i}-{quality}");
                        let path = format!("{}/vp9-{name}.ivf", env!("CARGO_TARGET_TMPDIR"));
                        let input = ["-y", "-f", "lavfi", "-i", source, "-frames:v", "15"];
                        let rate = ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", quality];
                        let options: Vec<_> = options.split(' ').collect();
                        ffmpeg(&[&input[..], &rate, &options, &[&path]].concat());
                        let expected =
                            ffmpeg(&["-c:v", "libvpx-vp9", "-i", &path, "-f", "rawvideo", "-"]);
                        let frames = decode(&std::fs::read(&path).unwrap()).unwrap();
                        assert_same(&name, &frames, &expected);
                    }
                }
            });
        }
    });
}

/// Checks the official test vectors. Their names are in `test/test-data.sha1` of libvpx, and they
/// are at <https://storage.googleapis.com/downloads.webmproject.org/test_data/libvpx/>. Put the
/// files that start with `vp9` into a folder, also the ones that end with `.md5`, and its path into
/// `VPX_VECTORS`.
#[test]
#[ignore = "needs the test vectors"]
fn test_vectors() {
    let folder = std::env::var("VPX_VECTORS").expect("VPX_VECTORS should be set");
    let paths = std::fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path());
    let paths: Vec<_> = paths
        .filter(|path| {
            let name = path.file_name().unwrap().to_str().unwrap();
            // The ones without checksums are for measuring the speed.
            let has_checksums = md5_path(path).exists();
            name.starts_with("vp9") && !name.ends_with(".md5") && has_checksums
        })
        .collect();
    assert!(!paths.is_empty(), "there are no test vectors");
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(path) = paths.get(index) else { break };
                let name = path.file_name().unwrap().to_str().unwrap();
                // One line for each frame, which starts with the checksum
                let expected = std::fs::read_to_string(md5_path(path)).unwrap();
                let mut lines = expected.lines();
                let mut decoder = Decoder::new();
                let data = std::fs::read(path).unwrap();
                let is_webm = name.ends_with(".webm");
                for packet in if is_webm { webm_packets(&data) } else { packets(&data) } {
                    let frames = decoder.decode(&packet);
                    for frame in frames.unwrap_or_else(|error| panic!("{name}: {error}")) {
                        let line = lines.next().unwrap_or_default();
                        let place = expected.lines().count() - lines.clone().count();
                        let is_same = line.starts_with(&md5(&raw_samples(&frame)));
                        assert!(is_same, "{name}: frame {place} is different");
                    }
                }
                assert_eq!(lines.next(), None, "{name}: some frames are missing");
            });
        }
    });
    println!("{} test vectors match", paths.len());
}

fn md5_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".md5");
    name.into()
}

/// The packets of a WebM file with a single track.
fn webm_packets(data: &[u8]) -> Vec<Vec<u8>> {
    /// Reads a number. The zeros at its start tell how long it is.
    fn number(data: &[u8]) -> (u64, usize) {
        let length = data[0].leading_zeros() as usize + 1;
        (data[..length].iter().fold(0, |value, &byte| value << 8 | u64::from(byte)), length)
    }
    fn walk(mut data: &[u8], packets: &mut Vec<Vec<u8>>) {
        while !data.is_empty() {
            let (id, length) = number(data);
            data = &data[length..];
            let (size, length) = number(data);
            data = &data[length..];
            // Without the bit that ends the zeros. If all others are set, the size is not known.
            let marker = 1 << (7 * length);
            let is_unknown = size == 2 * marker - 1;
            let size = if is_unknown { data.len() } else { (size - marker) as usize };
            let (content, rest) = data.split_at(size.min(data.len()));
            match id {
                // Segments, clusters and block groups
                0x1853_8067 | 0x1f43_b675 | 0xa0 => walk(content, packets),
                // Blocks: the number of the track, the time and some flags come first.
                0xa1 | 0xa3 => packets.push(content[4..].to_vec()),
                _ => {}
            }
            data = rest;
        }
    }
    let mut packets = Vec::new();
    walk(data, &mut packets);
    packets
}
