//! How each macroblock is predicted.

use super::header::{FrameHeader, InterHeader, Probabilities, Segments};
use super::intra::{BlockMode, Mode};
use super::tables::{BLOCK_MODES, INTER_BLOCK_MODES, MOTION_MODES};
use crate::bool_reader::BoolReader;

/// A motion vector, in eighths of a luma pixel. Luma only uses even values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Motion {
    pub y: i16,
    pub x: i16,
}

impl Motion {
    pub const ZERO: Motion = Motion { y: 0, x: 0 };

    // Only damaged files have motion that is too large for the type.
    fn plus(self, other: Motion) -> Motion {
        Motion { y: self.y.wrapping_add(other.y), x: self.x.wrapping_add(other.x) }
    }

    fn reversed(self) -> Motion {
        Motion { y: self.y.wrapping_neg(), x: self.x.wrapping_neg() }
    }
}

/// How a macroblock is predicted.
#[derive(Clone, Copy, Debug)]
pub enum Prediction {
    /// From the pixels around the macroblock, with one mode for luma and one for chroma.
    Whole(Mode, Mode),
    /// The same, but with one mode for each 4x4 block of luma.
    Blocks([BlockMode; 16], Mode),
    /// From the same place in a reference frame.
    Still,
    /// From a reference frame. The motion can be zero here too, but the filter level is different.
    Moved(Motion),
    /// From a reference frame, with motion for each 4x4 block of luma. The flag tells whether it
    /// is the same in each quarter.
    Split([Motion; 16], bool),
}

/// How a macroblock is coded.
#[derive(Clone, Copy, Debug)]
pub struct Macroblock {
    pub segment: u8,
    pub has_no_coefficients: bool,
    pub prediction: Prediction,
    /// 1 for the last frame, 2 for the golden and 3 for the alternate one, or 0 for none.
    pub reference: u8,
}

impl Macroblock {
    /// Whether the first coefficients of the luma blocks are coded together.
    pub fn has_luma_dc(&self) -> bool {
        matches!(self.prediction, Prediction::Whole(..) | Prediction::Still | Prediction::Moved(_))
    }

    /// Which adjustment of the filter level this macroblock has.
    pub fn filter_mode(&self) -> usize {
        match self.prediction {
            Prediction::Blocks(..) => 0,
            Prediction::Whole(..) | Prediction::Still => 1,
            Prediction::Moved(_) => 2,
            Prediction::Split(..) => 3,
        }
    }
}

/// What the macroblocks to the right and below need to know.
#[derive(Clone, Copy, Debug, Default)]
struct Neighbour {
    reference: u8,
    is_split: bool,
    /// The motion of the whole macroblock, or of its last block.
    motion: Motion,
    /// The motion of the blocks at the side: the bottom for a macroblock above, or the right one
    /// for a macroblock to the left.
    side: [Motion; 4],
}

/// Reads the modes of all the macroblocks of a frame, row by row.
pub struct ModeReader<'a> {
    bits: BoolReader<'a>,
    header: &'a FrameHeader,
    segments: &'a Segments,
    probabilities: &'a Probabilities,
    /// The segment of each macroblock. This stays for the next frames.
    segment_map: &'a mut [u8],
    columns: usize,
    rows: usize,
    top_modes: Vec<[BlockMode; 4]>,
    left_modes: [BlockMode; 4],
    /// The macroblocks above, or empty ones for those outside of the frame.
    top: Vec<Neighbour>,
    top_left: Neighbour,
    left: Neighbour,
}

impl<'a> ModeReader<'a> {
    pub fn new(
        bits: BoolReader<'a>,
        header: &'a FrameHeader,
        segments: &'a Segments,
        probabilities: &'a Probabilities,
        segment_map: &'a mut [u8],
        (columns, rows): (usize, usize),
    ) -> Self {
        ModeReader {
            bits,
            header,
            segments,
            probabilities,
            segment_map,
            columns,
            rows,
            top_modes: vec![[BlockMode::Dc; 4]; columns],
            left_modes: [BlockMode::Dc; 4],
            top: vec![Neighbour::default(); columns],
            top_left: Neighbour::default(),
            left: Neighbour::default(),
        }
    }

    pub fn is_overrun(&self) -> bool {
        self.bits.is_overrun()
    }

    pub fn start_row(&mut self) {
        self.left_modes = [BlockMode::Dc; 4];
        self.left = Neighbour::default();
        self.top_left = Neighbour::default();
    }

    /// Reads the next macroblock of the row.
    pub fn read(&mut self, mb_x: usize, mb_y: usize) -> Macroblock {
        let bits = &mut self.bits;
        let segment = &mut self.segment_map[mb_y * self.columns + mb_x];
        if self.segments.has_map {
            let [first, low, high] = self.segments.map_probabilities;
            *segment = if bits.read(first) {
                2 + u8::from(bits.read(high))
            } else {
                u8::from(bits.read(low))
            };
        } else if self.header.inter.is_none() {
            *segment = 0;
        }
        let segment = *segment;
        let has_no_coefficients = self.header.skip_probability.is_some_and(|p| bits.read(p));
        let (reference, prediction) = match &self.header.inter {
            None => (0, self.read_key_frame_modes(mb_x)),
            Some(inter) => self.read_inter(inter, mb_x, mb_y),
        };
        Macroblock { segment, has_no_coefficients, prediction, reference }
    }

    fn read_key_frame_modes(&mut self, mb_x: usize) -> Prediction {
        let bits = &mut self.bits;
        let (top, left) = (&mut self.top_modes[mb_x], &mut self.left_modes);
        if bits.read(145) {
            let mode = if !bits.read(156) {
                if bits.read(163) {
                    Mode::Vertical
                } else {
                    Mode::Dc
                }
            } else {
                if bits.read(128) {
                    Mode::TrueMotion
                } else {
                    Mode::Horizontal
                }
            };
            *top = [mode.into(); 4];
            *left = [mode.into(); 4];
            return Prediction::Whole(mode, read_chroma_mode(bits, &[142, 114, 183]));
        }
        let mut modes = [BlockMode::Dc; 16];
        for (row, left) in modes.chunks_exact_mut(4).zip(left) {
            for (mode, top) in row.iter_mut().zip(top.iter_mut()) {
                *mode = read_block_mode(bits, &BLOCK_MODES[*top as usize][*left as usize]);
                *top = *mode;
                *left = *mode;
            }
        }
        Prediction::Blocks(modes, read_chroma_mode(bits, &[142, 114, 183]))
    }

    fn read_inter(&mut self, inter: &InterHeader, mb_x: usize, mb_y: usize) -> (u8, Prediction) {
        let bits = &mut self.bits;
        let (reference, prediction) = if !bits.read(inter.intra) {
            (0, read_intra_modes(bits, self.probabilities))
        } else {
            let reference = match bits.read(inter.last) {
                false => 1,
                true => 2 + u8::from(bits.read(inter.golden)),
            };
            let around = [&self.top[mb_x], &self.left, &self.top_left];
            let limits = Limits::new(mb_x, mb_y, self.columns, self.rows);
            let is_reversed = &inter.is_reversed;
            let motion = &self.probabilities.motion;
            (reference, read_motion(bits, reference, around, is_reversed, &limits, motion))
        };
        let mut top = Neighbour { reference, ..Default::default() };
        let left;
        match &prediction {
            Prediction::Moved(motion) => {
                top.motion = *motion;
                top.side = [*motion; 4];
                left = top;
            }
            Prediction::Split(motion, _) => {
                top.is_split = true;
                top.motion = motion[15];
                top.side = [12, 13, 14, 15].map(|i: usize| motion[i]);
                left = Neighbour { side: [3, 7, 11, 15].map(|i: usize| motion[i]), ..top };
            }
            _ => left = top,
        }
        self.left = left;
        self.top_left = std::mem::replace(&mut self.top[mb_x], top);
        (reference, prediction)
    }
}

fn read_block_mode(bits: &mut BoolReader, probabilities: &[u8; 9]) -> BlockMode {
    let mut read = |i: usize| bits.read(probabilities[i]);
    if !read(0) {
        BlockMode::Dc
    } else if !read(1) {
        BlockMode::TrueMotion
    } else if !read(2) {
        BlockMode::Vertical
    } else if !read(3) {
        if !read(4) {
            BlockMode::Horizontal
        } else if !read(5) {
            BlockMode::RightDown
        } else {
            BlockMode::VerticalRight
        }
    } else if !read(6) {
        BlockMode::LeftDown
    } else if !read(7) {
        BlockMode::VerticalLeft
    } else if !read(8) {
        BlockMode::HorizontalDown
    } else {
        BlockMode::HorizontalUp
    }
}

fn read_chroma_mode(bits: &mut BoolReader, probabilities: &[u8; 3]) -> Mode {
    if !bits.read(probabilities[0]) {
        Mode::Dc
    } else if !bits.read(probabilities[1]) {
        Mode::Vertical
    } else if !bits.read(probabilities[2]) {
        Mode::Horizontal
    } else {
        Mode::TrueMotion
    }
}

/// Reads the modes of a macroblock without motion, in a frame that is not a key frame.
fn read_intra_modes(bits: &mut BoolReader, probabilities: &Probabilities) -> Prediction {
    let p = &probabilities.luma_modes;
    let mode = if !bits.read(p[0]) {
        Some(Mode::Dc)
    } else if !bits.read(p[1]) {
        Some(if bits.read(p[2]) { Mode::Horizontal } else { Mode::Vertical })
    } else if !bits.read(p[3]) {
        Some(Mode::TrueMotion)
    } else {
        None
    };
    match mode {
        Some(mode) => Prediction::Whole(mode, read_chroma_mode(bits, &probabilities.chroma_modes)),
        None => {
            let modes = [(); 16].map(|_| read_block_mode(bits, &INTER_BLOCK_MODES));
            Prediction::Blocks(modes, read_chroma_mode(bits, &probabilities.chroma_modes))
        }
    }
}

/// How far the motion that is taken from other macroblocks can go: just outside of the frame.
struct Limits {
    top: i32,
    bottom: i32,
    left: i32,
    right: i32,
}

impl Limits {
    fn new(mb_x: usize, mb_y: usize, columns: usize, rows: usize) -> Self {
        // The size of a macroblock in eighths of a pixel
        let distance = |macroblocks: usize| macroblocks as i32 * 128;
        Limits {
            top: -distance(mb_y + 1),
            bottom: distance(rows - mb_y),
            left: -distance(mb_x + 1),
            right: distance(columns - mb_x),
        }
    }

    fn clamp(&self, motion: Motion) -> Motion {
        Motion {
            y: i32::from(motion.y).clamp(self.top, self.bottom) as i16,
            x: i32::from(motion.x).clamp(self.left, self.right) as i16,
        }
    }
}

/// Reads the motion of a macroblock. `around` has the macroblocks above, to the left, and in the
/// corner between them.
fn read_motion(
    bits: &mut BoolReader,
    reference: u8,
    around: [&Neighbour; 3],
    is_reversed: &[bool; 4],
    limits: &Limits,
    probabilities: &[[u8; 19]; 2],
) -> Prediction {
    // The different motion vectors around, and how much each of them counts. The first is zero.
    let mut found = [Motion::ZERO; 4];
    let mut counts = [0; 4];
    let mut last = 0;
    for (neighbour, weight) in around.into_iter().zip([2, 2, 1]) {
        if neighbour.reference == 0 {
            continue;
        }
        if neighbour.motion == Motion::ZERO {
            counts[0] += weight;
            continue;
        }
        let differs =
            is_reversed[usize::from(neighbour.reference)] != is_reversed[usize::from(reference)];
        let motion = if differs { neighbour.motion.reversed() } else { neighbour.motion };
        if last == 0 || motion != found[last] {
            last += 1;
            found[last] = motion;
        }
        counts[last] += weight;
    }

    if !bits.read(MOTION_MODES[counts[0]][0]) {
        return Prediction::Still;
    }
    if counts[3] > 0 && found[3] == found[1] {
        counts[1] += 1;
    }
    if counts[2] > counts[1] {
        counts.swap(1, 2);
        found.swap(1, 2);
    }
    if !bits.read(MOTION_MODES[counts[1]][1]) {
        return Prediction::Moved(limits.clamp(found[1]));
    }
    if !bits.read(MOTION_MODES[counts[2]][2]) {
        return Prediction::Moved(limits.clamp(found[2]));
    }
    let base = limits.clamp(found[usize::from(counts[1] >= counts[0])]);
    let [top, left, corner] = around.map(|neighbour| usize::from(neighbour.is_split));
    if !bits.read(MOTION_MODES[2 * (top + left) + corner][3]) {
        return Prediction::Moved(base.plus(read_vector(bits, probabilities)));
    }
    read_split_motion(bits, around[0], around[1], base, probabilities)
}

/// Reads how a macroblock is split, and the motion of each part.
fn read_split_motion(
    bits: &mut BoolReader,
    top: &Neighbour,
    left: &Neighbour,
    base: Motion,
    probabilities: &[[u8; 19]; 2],
) -> Prediction {
    // The size of the parts, in blocks
    let (wide, high) = if !bits.read(110) {
        (1, 1)
    } else if !bits.read(111) {
        (2, 2)
    } else if bits.read(150) {
        (2, 4)
    } else {
        (4, 2)
    };
    let mut motion = [Motion::ZERO; 16];
    for y in (0..4).step_by(high) {
        for x in (0..4).step_by(wide) {
            let left = if x > 0 { motion[4 * y + x - 1] } else { left.side[y] };
            let top = if y > 0 { motion[4 * y + x - 4] } else { top.side[x] };
            let p = if left == top {
                if top == Motion::ZERO {
                    [208, 1, 1]
                } else {
                    [223, 1, 34]
                }
            } else if top == Motion::ZERO {
                [179, 121, 1]
            } else if left == Motion::ZERO {
                [106, 145, 1]
            } else {
                [147, 136, 18]
            };
            let part = if !bits.read(p[0]) {
                left
            } else if !bits.read(p[1]) {
                top
            } else if !bits.read(p[2]) {
                Motion::ZERO
            } else {
                base.plus(read_vector(bits, probabilities))
            };
            for row in motion.chunks_exact_mut(4).skip(y).take(high) {
                row[x..x + wide].fill(part);
            }
        }
    }
    Prediction::Split(motion, wide > 1)
}

fn read_vector(bits: &mut BoolReader, probabilities: &[[u8; 19]; 2]) -> Motion {
    let y = read_component(bits, &probabilities[0]);
    let x = read_component(bits, &probabilities[1]);
    Motion { y, x }
}

fn read_component(bits: &mut BoolReader, p: &[u8; 19]) -> i16 {
    const LONG_BITS: usize = 9;
    let mut value = 0;
    if bits.read(p[0]) {
        for i in [0, 1, 2, 9, 8, 7, 6, 5, 4] {
            value |= i16::from(bits.read(p[LONG_BITS + i])) << i;
        }
        // Without any higher bits, this one has to be set, as the value would be short.
        if value < 16 || bits.read(p[LONG_BITS + 3]) {
            value |= 8;
        }
    } else {
        // Three bits, where the probabilities depend on the ones before.
        let mut node = 0;
        for _ in 0..3 {
            let bit = usize::from(bits.read(p[2 + [0, 1, 4, 2, 3, 5, 6][node]]));
            value = value << 1 | bit as i16;
            node = 2 * node + 1 + bit;
        }
    }
    if value != 0 && bits.read(p[1]) {
        value = -value;
    }
    2 * value
}
