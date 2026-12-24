//! Small VP8 videos, whole and damaged.
//!
//! They show pictures that FFmpeg generates (`mandelbrot` and `testsrc2`), encoded with libvpx.

use crate::videos::{checksum, packets, Random};
use vpx_tracer::{vp8::Decoder, ChromaLayout, ColorSpace, DecodeError, Frame, StreamReader};

/// The name of each video, its data, and the checksum of what libvpx decodes from it.
const VIDEOS: &[(&str, &[u8], u64)] = &[
    ("inter", include_bytes!("../data/vp8-inter.ivf"), 0xa7b6_58f5_757b_b84d),
    ("intra", include_bytes!("../data/vp8-intra.ivf"), 0x54f8_72fd_eb86_c2a9),
    ("odd-size", include_bytes!("../data/vp8-odd-size.ivf"), 0x1a26_e859_6086_aaa1),
    ("version-1", include_bytes!("../data/vp8-version-1.ivf"), 0xd9de_8715_c8ad_4e6e),
    ("version-2", include_bytes!("../data/vp8-version-2.ivf"), 0xe33c_79e6_6407_9593),
    ("version-3", include_bytes!("../data/vp8-version-3.ivf"), 0xb797_0729_414c_0afa),
];

fn video(name: &str) -> &'static [u8] {
    VIDEOS.iter().find(|video| video.0 == name).expect("no such video").1
}

pub fn decode(data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
    let mut decoder = Decoder::new();
    let mut frames = Vec::new();
    for packet in StreamReader::new(data)? {
        frames.extend(decoder.decode(packet?)?);
    }
    Ok(frames)
}

#[test]
fn same_pixels_as_libvpx() {
    for &(name, data, expected) in VIDEOS {
        let frames = decode(data).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(checksum(&frames), expected, "{name}");
    }
}

/// Without this, the decoder uses the memory of old frames again.
#[test]
fn frames_can_be_dropped_early() {
    for &(name, data, _) in VIDEOS {
        let expected = decode(data).unwrap();
        let mut decoder = Decoder::new();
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

#[test]
fn frame_properties() {
    let frame = &decode(video("odd-size")).unwrap()[0];
    assert_eq!((frame.width(), frame.height(), frame.bit_depth()), (99, 61, 8));
    assert_eq!((frame.layout(), frame.color_space()), (ChromaLayout::Yuv420, ColorSpace::Bt601));
    assert!(!frame.full_range());
    let sizes: Vec<_> = frame.planes().map(|p| (p.width(), p.height(), p.rows().len())).collect();
    assert_eq!(sizes, [(99, 61, 61), (50, 31, 31), (50, 31, 31)]);
}

#[test]
fn some_packets_show_nothing() {
    let mut packets = packets(video("inter"));
    let mut expected = decode(video("inter")).unwrap();
    // This bit tells whether to show the frame. Later ones can still refer to it.
    packets[3][0] &= !0x10;
    expected.remove(3);
    let mut decoder = Decoder::new();
    let frames: Vec<_> = packets.iter().flat_map(|p| decoder.decode(p).unwrap()).collect();
    assert_eq!(checksum(&frames), checksum(&expected));

    // An empty packet stands for a frame that the encoder has left out.
    let mut decoder = Decoder::new();
    assert_eq!(decoder.decode(&packets[0]).unwrap().len(), 1);
    assert!(decoder.decode(&[]).unwrap().is_empty());
    assert_eq!(decoder.decode(&packets[1]).unwrap().len(), 1);
}

#[test]
fn missing_key_frame() {
    let packets = packets(video("version-1"));
    let mut decoder = Decoder::new();
    assert_eq!(decoder.decode(&packets[1]).unwrap_err(), DecodeError::MissingReference);

    // With a damaged key frame, the frames after it cannot be decoded either.
    let key_frame = &packets[0];
    assert!(decoder.decode(&key_frame[..key_frame.len() / 8]).is_err());
    assert_eq!(decoder.decode(&packets[1]).unwrap_err(), DecodeError::MissingReference);

    // Everything is fine again from the next key frame on.
    let mut frames = Vec::new();
    for packet in &packets {
        frames.extend(decoder.decode(packet).unwrap());
    }
    assert_eq!(checksum(&frames), checksum(&decode(video("version-1")).unwrap()));
}

#[test]
fn size_can_change() {
    let mut decoder = Decoder::new();
    let mut sizes = Vec::new();
    for name in ["odd-size", "intra", "odd-size"] {
        let mut frames = Vec::new();
        for packet in packets(video(name)) {
            frames.extend(decoder.decode(&packet).unwrap());
        }
        assert_eq!(checksum(&frames), checksum(&decode(video(name)).unwrap()), "{name}");
        sizes.push((frames[0].width(), frames[0].height()));
    }
    assert_eq!(sizes, [(99, 61), (176, 144), (99, 61)]);
}

#[test]
fn large_frames_can_be_refused() {
    let mut decoder = Decoder::new();
    decoder.set_max_samples(1000);
    let result = decoder.decode(&packets(video("intra"))[0]);
    assert!(matches!(result, Err(DecodeError::Unsupported(_))));
}

/// Decodes `rounds` damaged versions of each video, whatever happens.
fn decode_damaged(seed: u64, rounds: usize) {
    let mut random = Random::new(seed);
    for &(_, data, _) in VIDEOS {
        let packets = packets(data);
        for _ in 0..rounds {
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
            decoder.set_max_samples(1 << 18);
            for packet in &packets {
                let _ = decoder.decode(packet);
            }
        }
    }
}

#[test]
fn damaged_videos_do_not_panic() {
    decode_damaged(1, 40);
}

#[test]
#[ignore = "takes long"]
fn many_damaged_videos_do_not_panic() {
    std::thread::scope(|scope| {
        for seed in 0..4 {
            scope.spawn(move || decode_damaged(100 + seed, 3000));
        }
    });
}
