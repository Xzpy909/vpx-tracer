//! Compares every pixel with libvpx.
//!
//! These tests need an `ffmpeg` that has libvpx, or the official test vectors:
//! `cargo test -- --ignored`.

use crate::videos::{assert_same, ffmpeg, raw_samples};
use crate::vp8::decode;

const SOURCES: [(&str, &str); 3] = [
    ("zoom", "mandelbrot=size=352x288:rate=10:start_scale=0.4:end_scale=0.05:end_pts=60"),
    ("shapes", "testsrc2=size=318x238:rate=5"),
    ("noise", "mandelbrot=size=208x112:rate=10,noise=alls=30:allf=t"),
];

/// Encoder options, without the quality.
const OPTIONS: [&str; 9] = [
    "-g 1",
    "-deadline good -cpu-used 0 -g 7",
    "-deadline realtime -cpu-used 8 -error-resilient 1",
    "-deadline best -slices 8 -g 9",
    "-sharpness 7 -static-thresh 500 -slices 2",
    "-sharpness 3 -noise-sensitivity 2 -deadline realtime -cpu-used 1",
    "-profile:v 1",
    "-profile:v 2 -slices 4",
    "-profile:v 3 -g 6",
];

#[test]
#[ignore = "needs ffmpeg"]
fn encoded_videos() {
    std::thread::scope(|scope| {
        for (name, source) in SOURCES {
            scope.spawn(move || {
                for (i, options) in OPTIONS.iter().enumerate() {
                    for quality in ["4", "25", "60"] {
                        let name = format!("{name}-{i}-{quality}");
                        let path = format!("{}/vp8-{name}.ivf", env!("CARGO_TARGET_TMPDIR"));
                        let input = ["-y", "-f", "lavfi", "-i", source, "-frames:v", "20"];
                        let rate = ["-pix_fmt", "yuv420p", "-c:v", "libvpx", "-b:v", "9M"];
                        let range = ["-qmin", quality, "-qmax", quality, "-crf", quality];
                        let options: Vec<_> = options.split(' ').collect();
                        ffmpeg(&[&input[..], &rate, &range, &options, &[&path]].concat());
                        let expected =
                            ffmpeg(&["-c:v", "libvpx", "-i", &path, "-f", "rawvideo", "-"]);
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
/// `vp80-*.ivf` files and their `.ivf.md5` files into a folder, and its path into `VPX_VECTORS`.
#[test]
#[ignore = "needs the test vectors"]
fn test_vectors() {
    let folder = std::env::var("VPX_VECTORS").expect("VPX_VECTORS should be set");
    let mut count = 0;
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        if !name.starts_with("vp80-") || !name.ends_with(".ivf") {
            continue;
        }
        let mut data = std::fs::read(&path).unwrap();
        // Some of them have the wrong name for the format.
        data[8..12].copy_from_slice(b"VP80");
        let frames = decode(&data).unwrap_or_else(|error| panic!("{name}: {error}"));
        // One line for each frame, which starts with the checksum
        let expected = std::fs::read_to_string(path.with_extension("ivf.md5")).unwrap();
        assert_eq!(frames.len(), expected.lines().count(), "{name}");
        for (i, (frame, line)) in frames.iter().zip(expected.lines()).enumerate() {
            assert!(line.starts_with(&md5(&raw_samples(frame))), "{name}: frame {i} is different");
        }
        count += 1;
    }
    assert!(count > 0, "there are no test vectors");
    println!("{count} test vectors match");
}

/// The MD5 checksum, in hexadecimal digits.
fn md5(data: &[u8]) -> String {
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
