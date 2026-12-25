//! Compares every pixel with libvpx.
//!
//! These tests need an `ffmpeg` that has libvpx, or the official test vectors:
//! `cargo test -- --ignored`.

use crate::videos::{assert_same, ffmpeg, md5, raw_samples};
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
