//! Small VP9 videos, whole and damaged.
//!
//! They show pictures that FFmpeg generates (`mandelbrot` and `testsrc2`), encoded with libvpx.

use crate::videos::{checksum, packets, Random};
use vpx_tracer::{vp9::Decoder, ChromaLayout, DecodeError, Frame, StreamReader};

/// The name of each video, its data, and the checksum of what libvpx decodes from it.
const VIDEOS: &[(&str, &[u8], u64)] = &[
    ("inter", include_bytes!("../data/vp9-inter.ivf"), 0x6fee_813d_b91e_1f2a),
    ("odd-size", include_bytes!("../data/vp9-odd-size.ivf"), 0xb000_0c19_f1cb_b78b),
    ("tiles", include_bytes!("../data/vp9-tiles.ivf"), 0x3213_bc66_00bc_ebdb),
    ("lossless", include_bytes!("../data/vp9-lossless.ivf"), 0xb752_e43f_ae74_753d),
    ("resilient", include_bytes!("../data/vp9-resilient.ivf"), 0xa9f8_d9cd_6e08_1c29),
    ("444", include_bytes!("../data/vp9-444.ivf"), 0xcffd_5ca7_22ab_35e9),
    ("440", include_bytes!("../data/vp9-440.ivf"), 0xa544_eafd_d490_1258),
    ("422-10bit", include_bytes!("../data/vp9-422-10bit.ivf"), 0x853c_1560_dd9f_4b1b),
    ("420-12bit", include_bytes!("../data/vp9-420-12bit.ivf"), 0xf411_4c72_4cd4_c47a),
];

fn video(name: &str) -> &'static [u8] {
    VIDEOS.iter().find(|video| video.0 == name).expect("no such video").1
}

pub fn decode(data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
    decode_with(Decoder::new(), data)
}

fn decode_with(mut decoder: Decoder, data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
    let mut frames = Vec::new();
    for packet in StreamReader::new(data)? {
        frames.extend(decoder.decode(packet?)?);
    }
    Ok(frames)
}

#[test]
fn same_pixels_as_libvpx() {
    for &(name, data, expected) in VIDEOS {
        for threads in [1, 2, 5] {
            let mut decoder = Decoder::new();
            decoder.set_threads(threads);
            let frames = decode_with(decoder, data).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(checksum(&frames), expected, "{name} with {threads} threads");
        }
    }
}

/// Looking at each frame at once makes the threads wait for each other, and dropping it lets the
/// decoder use its memory again.
#[test]
fn frames_can_be_dropped_early() {
    for &(name, data, _) in VIDEOS {
        let expected = decode(data).unwrap();
        for threads in [1, 3] {
            let mut decoder = Decoder::new();
            decoder.set_threads(threads);
            let mut count = 0;
            for packet in packets(data) {
                for frame in decoder.decode(&packet).unwrap() {
                    assert_eq!(checksum(&[frame]), checksum(&expected[count..=count]), "{name}");
                    count += 1;
                }
            }
            assert_eq!(count, expected.len());
        }
    }
}

/// Frames may be in the works when the decoder goes away, and nobody has to look at them.
#[test]
fn frames_outlive_the_decoder() {
    let expected = checksum(&decode(video("inter")).unwrap()[..4]);
    let mut decoder = Decoder::new();
    decoder.set_threads(4);
    let packets = packets(video("inter"));
    let mut frames: Vec<_> = packets.iter().flat_map(|p| decoder.decode(p).unwrap()).collect();
    drop(decoder);
    frames.truncate(4);
    assert_eq!(checksum(&frames), expected);
}

/// The two ways to look at rows give the same samples, whichever comes first.
#[test]
fn rows_of_bytes() {
    let frames = decode(video("odd-size")).unwrap();
    for (i, frame) in frames.iter().enumerate() {
        for plane in frame.planes() {
            for y in 0..plane.height() {
                let words = (i % 2 == 0).then(|| plane.row(y));
                let bytes = plane.row_8(y).expect("the video has 8 bits");
                assert_eq!(bytes.len(), plane.width());
                let words = words.unwrap_or_else(|| plane.row(y));
                assert!(bytes.iter().map(|&byte| u16::from(byte)).eq(words.iter().copied()));
            }
        }
    }
    let frames = decode(video("420-12bit")).unwrap();
    assert!(frames[0].planes().all(|plane| plane.row_8(0).is_none()));
}

#[test]
fn frame_properties() {
    let frame = &decode(video("odd-size")).unwrap()[0];
    assert_eq!((frame.width(), frame.height(), frame.bit_depth()), (99, 61, 8));
    assert!(!frame.full_range());
    let sizes = |frame: &Frame| -> Vec<_> {
        frame.planes().map(|p| (p.width(), p.height(), p.rows().len())).collect()
    };
    assert_eq!(sizes(frame), [(99, 61, 61), (50, 31, 31), (50, 31, 31)]);
    for (name, bit_depth, layout, chroma) in [
        ("444", 8, ChromaLayout::Yuv444, (96, 80, 80)),
        ("440", 8, ChromaLayout::Yuv440, (96, 40, 40)),
        ("422-10bit", 10, ChromaLayout::Yuv422, (48, 80, 80)),
        ("420-12bit", 12, ChromaLayout::Yuv420, (48, 40, 40)),
    ] {
        let frame = &decode(video(name)).unwrap()[0];
        assert_eq!((frame.bit_depth(), frame.layout()), (bit_depth, layout), "{name}");
        assert_eq!(sizes(frame), [(96, 80, 80), chroma, chroma], "{name}");
    }
}

#[test]
fn missing_key_frame() {
    let packets = packets(video("odd-size"));
    let mut decoder = Decoder::new();
    assert_eq!(decoder.decode(&packets[1]).unwrap_err(), DecodeError::MissingReference);
    assert!(decoder.decode(&[]).unwrap().is_empty());

    // With a damaged key frame, the frames after it cannot be decoded either.
    let key_frame = &packets[0];
    assert!(decoder.decode(&key_frame[..key_frame.len() / 8]).is_err());
    assert_eq!(decoder.decode(&packets[1]).unwrap_err(), DecodeError::MissingReference);

    // Everything is fine again from the next key frame on.
    let mut frames = Vec::new();
    for packet in &packets {
        frames.extend(decoder.decode(packet).unwrap());
    }
    assert_eq!(checksum(&frames), checksum(&decode(video("odd-size")).unwrap()));
}

/// One decoder for all videos, which have different sizes and formats
#[test]
fn format_can_change() {
    let mut decoder = Decoder::new();
    for &(name, data, expected) in VIDEOS {
        let mut frames = Vec::new();
        for packet in packets(data) {
            frames.extend(decoder.decode(&packet).unwrap());
        }
        assert_eq!(checksum(&frames), expected, "{name}");
    }
}

#[test]
fn large_frames_can_be_refused() {
    let mut decoder = Decoder::new();
    decoder.set_max_samples(1000);
    let result = decoder.decode(&packets(video("inter"))[0]);
    assert!(matches!(result, Err(DecodeError::Unsupported(_))));
}

/// Decodes damaged versions of each video, whatever happens.
fn decode_damaged(videos: &[&[u8]], seed: u64, rounds: usize) {
    let mut random = Random::new(seed);
    for data in videos {
        let packets = packets(data);
        for round in 0..rounds {
            let mut packets = packets.clone();
            for _ in 0..1 + random.below(3) {
                let at = random.below(packets.len());
                let packet = &mut packets[at];
                // Often in the headers
                let end = if random.below(2) == 0 { packet.len().min(40) } else { packet.len() };
                let place = random.below(end.max(1));
                match random.below(8) {
                    0 => packet.truncate(place),
                    1 => packets.swap(at, 0),
                    _ if packet.is_empty() => {}
                    2 => packet[place] = random.below(256) as u8,
                    _ => packet[place] ^= 1 << random.below(8),
                }
            }
            let mut decoder = Decoder::new();
            decoder.set_threads(1 + round % 3);
            decoder.set_max_samples(1 << 18);
            let mut frames = Vec::new();
            for packet in &packets {
                frames.extend(decoder.decode(packet).into_iter().flatten());
            }
            checksum(&frames);
        }
    }
}

#[test]
fn damaged_videos_do_not_panic() {
    decode_damaged(&VIDEOS.iter().map(|video| video.1).collect::<Vec<_>>(), 1, 20);
}

#[test]
#[ignore = "takes long"]
fn many_damaged_videos_do_not_panic() {
    std::thread::scope(|scope| {
        for seed in 0..4 {
            scope.spawn(move || {
                let random = [0, 1, 2, 3].map(|i| crate::vp9_random::video(4 * seed + i));
                let videos = VIDEOS.iter().map(|video| video.1);
                let videos: Vec<_> = videos.chain(random.iter().map(|video| &video[..])).collect();
                decode_damaged(&videos, 100 + seed, 500);
            });
        }
    });
}
