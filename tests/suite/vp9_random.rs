//! Streams with random contents.
//!
//! The headers make sense, and everything after them is random. This reaches what encoders hardly
//! ever use: small frames with all features at once, motion far outside of the frame, reference
//! frames of other sizes, and every mode next to every other one.

use crate::videos::{assert_same, checksum, ffmpeg, to_ivf, BoolWriter, Random};
use crate::vp9::decode;

#[path = "../../src/vp9/tables/coefficients.rs"]
mod coefficients;
use coefficients::COEFFICIENTS;

/// Writes plain bits, the highest one of each number first.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    count: usize,
}

impl BitWriter {
    fn write(&mut self, value: usize, bits: u32) {
        for i in (0..bits).rev() {
            if self.count % 8 == 0 {
                self.bytes.push(0);
            }
            let bit = (value >> i & 1) as u8;
            *self.bytes.last_mut().unwrap() |= bit << (7 - self.count % 8);
            self.count += 1;
        }
    }

    /// Writes a random number with its sign after a set flag, or only the flag.
    fn write_optional(&mut self, random: &mut Random, bits: u32) {
        let is_there = random.below(3) == 0;
        self.write(is_there.into(), 1);
        if is_there {
            self.write(random.below(2 << bits), bits + 1);
        }
    }

    /// Writes a random probability after a set flag, or only the flag, which stands for 255.
    fn write_probability(&mut self, random: &mut Random) {
        let is_there = random.below(4) > 0;
        self.write(is_there.into(), 1);
        if is_there {
            self.write(1 + random.below(255), 8);
        }
    }
}

/// What a change with a number makes out of a probability, as the specification describes it.
fn changed(probability: usize, change: usize) -> usize {
    let distance = match change {
        0..20 => 7 + 13 * change,
        _ => (1..254).filter(|i| i % 13 != 7).nth(change - 20).unwrap_or(253),
    };
    let recenter = |distance: usize, from: usize| match distance {
        _ if distance > 2 * from => distance,
        _ if distance % 2 == 1 => from - distance.div_ceil(2),
        _ => from + distance / 2,
    };
    let from = probability - 1;
    match 2 * from <= 255 {
        true => 1 + recenter(distance, from),
        false => 255 - recenter(distance, 254 - from),
    }
}

/// Writes the number of a change.
fn write_change(bits: &mut BoolWriter, change: usize) {
    match change {
        0..16 => bits.write_number(change, 5),
        16..32 => bits.write_number(0b10 << 4 | (change - 16), 6),
        32..64 => bits.write_number(0b110 << 5 | (change - 32), 8),
        64..129 => bits.write_number(0b111 << 7 | (change - 64), 10),
        _ => bits.write_number((0b111 << 8) + change + 1, 11),
    }
}

/// Writes for `count` probabilities whether they change, and how.
fn write_changes(bits: &mut BoolWriter, random: &mut Random, count: usize) {
    for _ in 0..count {
        let is_there = random.below(8) == 0;
        bits.write(is_there, 252);
        if is_there {
            write_change(bits, random.below(254));
        }
    }
}

/// Changes the probabilities for coefficients, which must have their first values, so that large
/// ones are unlikely. Otherwise there would be so many that they overflow, and what happens then is
/// different in each decoder.
fn write_coefficient_changes(bits: &mut BoolWriter, random: &mut Random, sizes: usize) {
    for size in &COEFFICIENTS[..sizes] {
        bits.write_number(1, 1);
        for (i, contexts) in size.as_flattened().as_flattened().iter().enumerate() {
            let count = if i % 6 == 0 { 3 } else { 6 };
            for probabilities in &contexts[..count] {
                for (i, &old) in probabilities.iter().enumerate() {
                    let lowest = if i == 2 { 254 } else { 1 + random.below(250) };
                    let change = (0..254)
                        .find(|&change| (lowest..256).contains(&changed(old.into(), change)));
                    bits.write(change.is_some(), 252);
                    change.into_iter().for_each(|change| write_change(bits, change));
                }
            }
        }
    }
}

/// Probabilities for motion, some of them random. Very long vectors are not allowed, so the ones for
/// long classes stay small.
fn write_motion_changes(bits: &mut BoolWriter, random: &mut Random, has_eighths: bool) {
    let mut write = |random: &mut Random, is_always: bool, lowest: usize| {
        let is_there = is_always || random.below(4) == 0;
        bits.write(is_there, 252);
        if is_there {
            bits.write_number(lowest + random.below(128 - lowest), 7);
        }
    };
    (0..3).for_each(|_| write(random, false, 0));
    for _ in 0..2 {
        write(random, false, 0);
        for class in 0..10 {
            // The one that decides between the longest and the others
            write(random, class >= 6, if class >= 6 { 127 } else { 0 });
        }
        (0..11).for_each(|_| write(random, false, 0));
    }
    for _ in 0..2 * 9 {
        write(random, false, 0);
    }
    for _ in 0..if has_eighths { 4 } else { 0 } {
        write(random, false, 0);
    }
}

/// What a video needs to remember between frames.
struct Video {
    random: Random,
    profile: usize,
    /// The bits for the color format in the header
    color: (usize, u32),
    /// The largest side of a frame
    limit: usize,
    slots: [(usize, usize); 8],
    /// Which of the four sets of probabilities make large coefficients unlikely.
    is_prepared: [bool; 4],
}

impl Video {
    fn new(seed: u64) -> Self {
        let mut random = Random::new(seed);
        let profile = (seed % 4) as usize;
        let mut color = BitWriter::default();
        if profile >= 2 {
            color.write(random.below(2), 1);
        }
        // In the simplest profile, frames without references always have this color space and range.
        // The others have to be the same, because newer versions of FFmpeg convert the samples if
        // the colors change.
        color.write(1, 3);
        color.write(0, 1);
        if profile % 2 == 1 {
            // Always 4:4:4, because 4:2:2 and 4:4:0 do not allow all block sizes.
            color.write(0, 2);
            color.write(0, 1);
        }
        let color_bits = color.count as u32;
        let color = color.bytes.iter().fold(0, |all, &byte| all << 8 | usize::from(byte));
        let color = color >> (color_bits.next_multiple_of(8) - color_bits);
        // Only wide frames can have several columns of tiles.
        let limit = if seed % 8 >= 6 { 600 } else { 140 };
        Video {
            random,
            profile,
            color: (color, color_bits),
            limit,
            slots: [(0, 0); 8],
            is_prepared: [false; 4],
        }
    }

    fn one_in(&mut self, count: usize) -> bool {
        self.random.below(count) == 0
    }

    /// A random size that is allowed with these reference frames.
    fn size(&mut self, references: &[(usize, usize)]) -> Option<(usize, usize)> {
        let fits = |new: usize, old: usize| 2 * new >= old && new <= 16 * old;
        let mut sizes = (0..20).map(|_| {
            let (width, height) = (1 + self.random.below(self.limit), 1 + self.random.below(100));
            // Often the size of a reference frame
            match references.get(self.random.below(4)) {
                Some(&size) => size,
                None => (width, height),
            }
        });
        sizes.find(|new| references.iter().all(|old| fits(new.0, old.0) && fits(new.1, old.1)))
    }

    /// A frame with a header that makes sense, and random bytes after it.
    fn frame(&mut self, is_key: bool) -> Vec<u8> {
        let mut bits = BitWriter::default();
        bits.write(2, 2);
        bits.write(self.profile & 1, 1);
        bits.write(self.profile >> 1, 1);
        if self.profile == 3 {
            bits.write(0, 1);
        }
        let shows_existing = !is_key && self.one_in(12);
        bits.write(shows_existing.into(), 1);
        if shows_existing {
            bits.write(self.random.below(8), 3);
            return bits.bytes;
        }
        let is_shown = is_key || !self.one_in(5);
        let is_resilient = self.one_in(5);
        let is_intra_only = !is_key && !is_shown && self.one_in(3);
        let is_intra = is_key || is_intra_only;
        bits.write((!is_key).into(), 1);
        bits.write(is_shown.into(), 1);
        bits.write(is_resilient.into(), 1);
        if !is_key && !is_shown {
            bits.write(is_intra_only.into(), 1);
        }
        let mut reset = 0;
        if !is_key && !is_resilient {
            reset = self.random.below(4);
            bits.write(reset, 2);
        }

        let refresh = if is_key { 0xff } else { self.random.below(256) };
        let size;
        let (mut has_eighths, mut has_filters, mut has_directions) = (false, false, false);
        if is_intra {
            bits.write(0x49_83_42, 24);
            if is_key || self.profile > 0 {
                bits.write(self.color.0, self.color.1);
            }
            if is_intra_only {
                bits.write(refresh, 8);
            }
            size = self.size(&[]).unwrap();
        } else {
            bits.write(refresh, 8);
            let (slots, new_size) = loop {
                let slots = [0; 3].map(|_| self.random.below(8));
                if let Some(size) = self.size(&slots.map(|slot| self.slots[slot])) {
                    break (slots, size);
                }
            };
            size = new_size;
            let directions = [0; 3].map(|_| self.random.below(2));
            // Frames that do not depend on others ignore the directions.
            has_directions = !is_resilient && directions != [directions[0]; 3];
            for (slot, direction) in slots.into_iter().zip(directions) {
                bits.write(slot, 3);
                bits.write(direction, 1);
            }
            match slots.iter().position(|&slot| self.slots[slot] == size) {
                Some(place) => bits.write(1, place as u32 + 1),
                None => bits.write(0, 3),
            }
            if slots.iter().all(|&slot| self.slots[slot] != size) {
                bits.write(size.0 - 1, 16);
                bits.write(size.1 - 1, 16);
            }
        }
        if is_intra {
            bits.write(size.0 - 1, 16);
            bits.write(size.1 - 1, 16);
        }
        // No other size for showing it
        bits.write(0, 1);
        if !is_intra {
            has_eighths = self.one_in(2);
            bits.write(has_eighths.into(), 1);
            has_filters = self.one_in(2);
            bits.write(has_filters.into(), 1);
            if !has_filters {
                bits.write(self.random.below(4), 2);
            }
        }
        let mut keeps_probabilities = false;
        if !is_resilient {
            keeps_probabilities = self.one_in(2);
            bits.write(keeps_probabilities.into(), 1);
            bits.write(self.random.below(2), 1);
        }
        let mut context = self.random.below(4);
        bits.write(context, 2);
        if is_key || is_resilient || is_intra_only && reset == 3 {
            self.is_prepared = [false; 4];
        } else if is_intra_only && reset == 2 {
            self.is_prepared[context] = false;
        }
        if is_intra || is_resilient {
            context = 0;
        }
        let is_lossless = self.write_settings(&mut bits);

        let superblocks = size.0.div_ceil(64);
        let mut tiles = 1;
        while superblocks / (2 * tiles) >= 4 {
            let has_more = self.random.below(2);
            bits.write(has_more, 1);
            if has_more == 0 {
                break;
            }
            tiles *= 2;
        }
        let tile_rows = self.random.below(3);
        bits.write([0b0, 0b10, 0b11][tile_rows], [1, 2, 2][tile_rows]);
        tiles <<= tile_rows;

        let compressed = self.compressed_header(
            is_lossless,
            is_intra,
            has_eighths,
            has_filters,
            has_directions,
            self.is_prepared[context],
        );
        self.is_prepared[context] |= keeps_probabilities;
        bits.write(compressed.len(), 16);
        let mut data = bits.bytes;
        data.extend(compressed);

        let length = 1000 + size.0.div_ceil(64) * size.1.div_ceil(64) * 9000;
        for tile in 0..tiles {
            if tile + 1 < tiles {
                data.extend_from_slice(&(length as u32).to_be_bytes());
            }
            // The first bit of a tile is never set.
            data.push(self.random.below(128) as u8);
            data.extend((1..length).map(|_| self.random.below(256) as u8));
        }
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if refresh >> i & 1 == 1 {
                *slot = size;
            }
        }
        data
    }

    /// Writes the settings of the loop filter, the quantizer and the segments. Returns whether the
    /// frame is lossless.
    fn write_settings(&mut self, bits: &mut BitWriter) -> bool {
        let level = if self.one_in(4) { 0 } else { self.random.below(64) };
        bits.write(level, 6);
        let random = &mut self.random;
        bits.write(random.below(8), 3);
        let has_deltas = random.below(2);
        bits.write(has_deltas, 1);
        if has_deltas == 1 {
            let changes = random.below(2);
            bits.write(changes, 1);
            (0..6 * changes).for_each(|_| bits.write_optional(random, 6));
        }

        // Small steps keep the picture from being only black and white.
        let quantizer = random.below(16) * random.below(3);
        bits.write(quantizer, 8);
        let mut is_lossless = quantizer == 0;
        for _ in 0..3 {
            let delta = if random.below(4) == 0 { random.below(32) } else { 0 };
            bits.write((delta > 0).into(), 1);
            if delta > 0 {
                bits.write(delta, 5);
                // The last bit is the sign.
                is_lossless &= delta < 2;
            }
        }

        let has_segments = random.below(2);
        bits.write(has_segments, 1);
        if has_segments == 0 {
            return is_lossless;
        }
        let has_map = random.below(2);
        bits.write(has_map, 1);
        if has_map == 1 {
            (0..7).for_each(|_| bits.write_probability(random));
            let is_predicted = random.below(2);
            bits.write(is_predicted, 1);
            (0..3 * is_predicted).for_each(|_| bits.write_probability(random));
        }
        let has_features = random.below(2);
        bits.write(has_features, 1);
        if has_features == 1 {
            bits.write(random.below(2), 1);
            for _ in 0..8 {
                // The quantizer
                let is_there = random.below(3) == 0;
                bits.write(is_there.into(), 1);
                if is_there {
                    bits.write(random.below(2 * 40), 9);
                }
                // The loop filter
                bits.write_optional(random, 6);
                // The reference frame
                let is_there = random.below(8) == 0;
                bits.write(is_there.into(), 1);
                if is_there {
                    bits.write(random.below(4), 2);
                }
                // Blocks without coefficients, which must not be small
                bits.write(0, 1);
            }
        }
        is_lossless
    }

    fn compressed_header(
        &mut self,
        is_lossless: bool,
        is_intra: bool,
        has_eighths: bool,
        has_filters: bool,
        has_directions: bool,
        is_prepared: bool,
    ) -> Vec<u8> {
        let random = &mut self.random;
        let mut bits = BoolWriter::new();
        bits.write(false, 128);
        // The largest transform, or 4 if each block chooses
        let largest = if is_lossless { 0 } else { [0, 1, 2, 3, 4, 4, 4][random.below(7)] };
        if !is_lossless {
            bits.write_number(largest.min(3), 2);
            if largest >= 3 {
                bits.write_number(largest - 3, 1);
            }
        }
        if largest == 4 {
            write_changes(&mut bits, random, 2 * (1 + 2 + 3));
        }
        let sizes = largest.min(3) + 1;
        if is_prepared {
            bits.write_number(0, sizes as u32);
        } else {
            write_coefficient_changes(&mut bits, random, sizes);
        }
        write_changes(&mut bits, random, 3);
        if !is_intra {
            write_changes(&mut bits, random, 7 * 3);
            if has_filters {
                write_changes(&mut bits, random, 4 * 2);
            }
            write_changes(&mut bits, random, 4);
            // One reference frame, two of them, or whatever each block chooses
            let mode = if has_directions { random.below(3) } else { 0 };
            if has_directions {
                bits.write_number([0b0, 0b10, 0b11][mode], [1, 2, 2][mode]);
            }
            let count = [5 * 2, 5, 5 + 5 * 2 + 5][mode];
            write_changes(&mut bits, random, count);
            write_changes(&mut bits, random, 4 * 9 + 16 * 3);
            write_motion_changes(&mut bits, random, has_eighths);
        }
        bits.finish()
    }
}

/// Puts the size of a frame behind it. Without that, libvpx takes the random bytes that are left
/// over for another frame.
fn add_size(mut frame: Vec<u8>) -> Vec<u8> {
    let size = (frame.len() as u32).to_le_bytes();
    let marker = 0b1101_1000;
    frame.push(marker);
    frame.extend_from_slice(&size);
    frame.push(marker);
    frame
}

/// A video with random contents.
pub fn video(seed: u64) -> Vec<u8> {
    let mut video = Video::new(seed);
    let packets: Vec<_> = (0..12).map(|i| add_size(video.frame(i % 10 == 0))).collect();
    to_ivf(b"VP90", (64, 64), &packets)
}

/// The checksums are those of libvpx.
#[test]
fn random_streams() {
    let expected = [
        0xdd1c_8b01_c202_e553,
        0x3557_40cf_e35f_b83d,
        0x4112_a453_0d4e_bfa9,
        0x9864_9ee6_611d_44ad,
        0x6ed2_4fef_2907_7c8e,
        0x126b_9b97_3607_e0c1,
        0x568e_1afc_3ac2_3418,
        0xb7e1_e644_2d2a_9421,
        0x932d_c9ba_13e0_97a0,
        0xef0f_269a_1e58_1437,
        0xa220_dd29_6963_6f61,
        0x5b40_84b0_6b5d_9e2e,
        0x84c5_5e62_d277_c6e6,
        0xc56c_694f_72e7_f579,
        0x8ae0_6ce8_6c7f_af3c,
        0x752f_fcd6_f020_2a77,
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
    let path = format!("{}/vp9-random-{first}.ivf", env!("CARGO_TARGET_TMPDIR"));
    for seed in first..first + 100 {
        let video = video(seed);
        std::fs::write(&path, &video).unwrap();
        // Frames keep their own sizes.
        let output = ["-fps_mode", "passthrough", "-noautoscale", "-f", "rawvideo", "-"];
        let expected = ffmpeg(&[&["-c:v", "libvpx-vp9", "-i", &path][..], &output].concat());
        let frames = decode(&video).unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        assert_same(&format!("seed {seed}"), &frames, &expected);
    }
}
