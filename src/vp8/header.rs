//! The headers at the start of each frame.

use super::tables::{
    CoefficientProbabilities, MotionProbabilities, AC_STEPS, COEFFICIENT_UPDATES, DC_STEPS,
    DEFAULT_CHROMA_MODES, DEFAULT_COEFFICIENTS, DEFAULT_LUMA_MODES, DEFAULT_MOTION, MOTION_UPDATES,
};
use crate::bool_reader::BoolReader;
use crate::error::{DecodeError, Result};
use crate::frame::ColorSpace;

const START_CODE: [u8; 3] = [0x9d, 0x01, 0x2a];
const CUT_OFF: DecodeError = DecodeError::Invalid("the frame is cut off");

/// What the first bytes say, which are not compressed.
#[derive(Clone, Copy, Debug)]
pub struct FrameTag {
    /// The width and the height, which only key frames have.
    pub key_frame_size: Option<(usize, usize)>,
    /// From 0 to 3. Higher versions are simpler to decode.
    pub version: u8,
    pub is_shown: bool,
}

/// Reads the tag, and gives the partition with the modes and what comes after it.
pub fn read_tag(data: &[u8]) -> Result<(FrameTag, &[u8], &[u8])> {
    let (&[t0, t1, t2], mut rest) = data.split_first_chunk().ok_or(CUT_OFF)?;
    let bits = u32::from_le_bytes([t0, t1, t2, 0]);
    let mut key_frame_size = None;
    if bits & 1 == 0 {
        let (&[s0, s1, s2, w0, w1, h0, h1], after) = rest.split_first_chunk().ok_or(CUT_OFF)?;
        if [s0, s1, s2] != START_CODE {
            return Err(DecodeError::Invalid("the start code of a key frame is missing"));
        }
        // The two highest bits ask the player for scaling.
        let size = |low, high| usize::from(u16::from_le_bytes([low, high]) & 0x3fff);
        let (width, height) = (size(w0, w1), size(h0, h1));
        if width == 0 || height == 0 {
            return Err(DecodeError::Invalid("the frame has no pixels"));
        }
        key_frame_size = Some((width, height));
        rest = after;
    }
    let version = (bits >> 1 & 7) as u8;
    if version > 3 {
        return Err(DecodeError::Unsupported("an unknown version of VP8"));
    }
    let tag = FrameTag { key_frame_size, version, is_shown: bits >> 4 & 1 == 1 };
    let (modes, rest) = rest.split_at_checked((bits >> 5) as usize).ok_or(CUT_OFF)?;
    Ok((tag, modes, rest))
}

/// Settings that can differ between the up to four segments of a frame. They stay until a frame
/// changes them.
#[derive(Clone, Debug, Default)]
pub struct Segments {
    pub enabled: bool,
    /// Whether each macroblock of this frame says which segment it is in.
    pub has_map: bool,
    /// Whether the values below replace the ones for the whole frame, or add to them.
    is_absolute: bool,
    quantizers: [i32; 4],
    filter_levels: [i32; 4],
    pub map_probabilities: [u8; 3],
}

impl Segments {
    fn read(&mut self, bits: &mut BoolReader) {
        self.enabled = bits.read_flag();
        self.has_map = self.enabled && bits.read_flag();
        if self.enabled && bits.read_flag() {
            self.is_absolute = bits.read_flag();
            self.quantizers = [(); 4].map(|_| read_optional_signed(bits, 7).unwrap_or(0));
            self.filter_levels = [(); 4].map(|_| read_optional_signed(bits, 6).unwrap_or(0));
        }
        if self.has_map {
            self.map_probabilities =
                [(); 3].map(|_| if bits.read_flag() { read_byte(bits) } else { 255 });
        }
    }

    /// The value for a segment, given the one for the whole frame.
    fn apply(&self, value: i32, for_segment: i32, max: i32) -> i32 {
        match (self.enabled, self.is_absolute) {
            (false, _) => value,
            (true, true) => for_segment.clamp(0, max),
            (true, false) => (value + for_segment).clamp(0, max),
        }
    }
}

/// What to add to the filter level of a macroblock. These stay until a frame changes them.
#[derive(Clone, Debug, Default)]
struct FilterAdjustments {
    /// For macroblocks without a reference frame, and for those with each of them.
    references: [i32; 4],
    /// For 4x4 predictions, no motion, one motion vector and several of them.
    modes: [i32; 4],
}

/// The settings of the loop filter for one frame.
#[derive(Clone, Copy, Debug)]
pub struct FilterHeader {
    pub is_simple: bool,
    /// Zero turns the filter off for the whole frame.
    pub level: i32,
    pub sharpness: u8,
    /// The levels by segment, reference frame, and the mode as for the adjustments.
    pub levels: [[[u8; 4]; 4]; 4],
}

impl FilterHeader {
    fn read(bits: &mut BoolReader, state: &mut State) -> Self {
        let is_simple = bits.read_flag();
        let level = bits.read_number(6) as i32;
        let sharpness = bits.read_number(3) as u8;
        let use_adjustments = bits.read_flag();
        let adjustments = &mut state.filter_adjustments;
        if use_adjustments && bits.read_flag() {
            for value in adjustments.references.iter_mut().chain(&mut adjustments.modes) {
                if let Some(new) = read_optional_signed(bits, 6) {
                    *value = new;
                }
            }
        }
        let levels = state.segments.filter_levels.map(|for_segment| {
            let level = state.segments.apply(level, for_segment, 63);
            if !use_adjustments {
                return [[level as u8; 4]; 4];
            }
            std::array::from_fn(|reference| {
                std::array::from_fn(|mode| {
                    // Only the 4x4 predictions among the modes without motion have a value.
                    let for_mode = match (reference, mode) {
                        (0, 1..) => 0,
                        _ => adjustments.modes[mode],
                    };
                    (level + adjustments.references[reference] + for_mode).clamp(0, 63) as u8
                })
            })
        });
        FilterHeader { is_simple, level, sharpness, levels }
    }
}

/// The step sizes of the first and the other coefficients, for each kind of block.
#[derive(Clone, Copy, Debug)]
pub struct Steps {
    pub luma: [i32; 2],
    pub luma_dc: [i32; 2],
    pub chroma: [i32; 2],
}

impl Steps {
    /// Looks up the steps for a quantizer index. The adjustments are for the first coefficients
    /// of luma, then for both kinds of the second luma level and of chroma.
    fn new(index: i32, adjustments: [i32; 5]) -> Self {
        let [luma_dc, second_dc, second_ac, chroma_dc, chroma_ac] = adjustments;
        let dc = |delta: i32| i32::from(DC_STEPS[(index + delta).clamp(0, 127) as usize]);
        let ac = |delta: i32| i32::from(AC_STEPS[(index + delta).clamp(0, 127) as usize]);
        Steps {
            luma: [dc(luma_dc), ac(0)],
            luma_dc: [2 * dc(second_dc), (ac(second_ac) * 155 / 100).max(8)],
            chroma: [dc(chroma_dc).min(132), ac(chroma_ac)],
        }
    }

    /// Reads the step sizes of every segment.
    fn read(bits: &mut BoolReader, segments: &Segments) -> [Steps; 4] {
        let base = bits.read_number(7) as i32;
        let adjustments = [(); 5].map(|_| read_optional_signed(bits, 4).unwrap_or(0));
        segments
            .quantizers
            .map(|for_segment| Steps::new(segments.apply(base, for_segment, 127), adjustments))
    }
}

/// The probabilities that go on from one frame to the next.
#[derive(Clone, Debug)]
pub struct Probabilities {
    pub coefficients: CoefficientProbabilities,
    pub motion: MotionProbabilities,
    pub luma_modes: [u8; 4],
    pub chroma_modes: [u8; 3],
}

impl Default for Probabilities {
    fn default() -> Self {
        Probabilities {
            coefficients: DEFAULT_COEFFICIENTS,
            motion: DEFAULT_MOTION,
            luma_modes: DEFAULT_LUMA_MODES,
            chroma_modes: DEFAULT_CHROMA_MODES,
        }
    }
}

impl Probabilities {
    fn update_coefficients(&mut self, bits: &mut BoolReader) {
        let updates = COEFFICIENT_UPDATES.as_flattened().as_flattened().as_flattened();
        let values =
            self.coefficients.as_flattened_mut().as_flattened_mut().as_flattened_mut().iter_mut();
        for (value, &update) in values.zip(updates) {
            if bits.read(update) {
                *value = read_byte(bits);
            }
        }
    }

    fn update_modes_and_motion(&mut self, bits: &mut BoolReader) {
        if bits.read_flag() {
            self.luma_modes = [(); 4].map(|_| read_byte(bits));
        }
        if bits.read_flag() {
            self.chroma_modes = [(); 3].map(|_| read_byte(bits));
        }
        let values = self.motion.as_flattened_mut().iter_mut();
        for (value, &update) in values.zip(MOTION_UPDATES.as_flattened()) {
            if bits.read(update) {
                *value = (2 * bits.read_number(7) as u8).max(1);
            }
        }
    }
}

/// Everything from the headers that later frames build on. Key frames start from the default.
#[derive(Clone, Debug, Default)]
pub struct State {
    pub segments: Segments,
    filter_adjustments: FilterAdjustments,
    pub probabilities: Probabilities,
}

/// Which frame a slot for a reference frame gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refresh {
    Keep,
    /// The frame that is being decoded.
    New,
    /// The one from the slot for the last frame.
    Last,
    /// The one from the other slot: golden from alternate, or the other way round.
    Other,
}

impl Refresh {
    /// What the number after the flags for new frames means.
    fn read_copy(bits: &mut BoolReader) -> Result<Self> {
        match bits.read_number(2) {
            0 => Ok(Refresh::Keep),
            1 => Ok(Refresh::Last),
            2 => Ok(Refresh::Other),
            _ => Err(DecodeError::Invalid("a reference frame is replaced by an unknown one")),
        }
    }
}

/// What only frames with motion have.
#[derive(Clone, Copy, Debug)]
pub struct InterHeader {
    /// How likely a macroblock is to have no motion, by its probability in 1/256.
    pub intra: u8,
    /// The same for the last frame as reference, and for the golden one if it is not that.
    pub last: u8,
    pub golden: u8,
    /// Whether motion vectors to each reference frame point the other way. The first is for
    /// macroblocks without one.
    pub is_reversed: [bool; 4],
}

/// The compressed header.
#[derive(Clone, Debug)]
pub struct FrameHeader {
    /// Only key frames say this.
    pub color_space: ColorSpace,
    pub filter: FilterHeader,
    /// How many partitions the coefficients are in.
    pub partition_count: usize,
    pub steps: [Steps; 4],
    /// `None` for key frames.
    pub inter: Option<InterHeader>,
    pub refresh_golden: Refresh,
    pub refresh_alternate: Refresh,
    pub refresh_last: bool,
    /// The probabilities for the frames after this one, if they are not those of this frame.
    pub saved_probabilities: Option<Box<Probabilities>>,
    /// How likely a macroblock is to have coefficients, if it says so.
    pub skip_probability: Option<u8>,
}

impl FrameHeader {
    /// Reads the header from the start of the first partition, and updates the state.
    pub fn read(bits: &mut BoolReader, is_key_frame: bool, state: &mut State) -> Result<Self> {
        let mut color_space = ColorSpace::Unknown;
        if is_key_frame {
            *state = State::default();
            if !bits.read_flag() {
                color_space = ColorSpace::Bt601;
            }
            // A promise that no pixel needs clamping. We clamp all of them anyway.
            bits.read_flag();
        }
        state.segments.read(bits);
        let filter = FilterHeader::read(bits, state);
        let partition_count = 1 << bits.read_number(2);
        let steps = Steps::read(bits, &state.segments);

        let (mut refresh_golden, mut refresh_alternate) = (Refresh::New, Refresh::New);
        let mut is_reversed = [false; 4];
        if !is_key_frame {
            let (new_golden, new_alternate) = (bits.read_flag(), bits.read_flag());
            if !new_golden {
                refresh_golden = Refresh::read_copy(bits)?;
            }
            if !new_alternate {
                refresh_alternate = Refresh::read_copy(bits)?;
            }
            is_reversed[2] = bits.read_flag();
            is_reversed[3] = bits.read_flag();
        }
        let keeps_probabilities = bits.read_flag();
        let saved_probabilities =
            (!keeps_probabilities).then(|| Box::new(state.probabilities.clone()));
        let refresh_last = is_key_frame || bits.read_flag();
        state.probabilities.update_coefficients(bits);
        let skip_probability = bits.read_flag().then(|| read_byte(bits));
        let inter = (!is_key_frame).then(|| {
            let [intra, last, golden] = [(); 3].map(|_| read_byte(bits));
            state.probabilities.update_modes_and_motion(bits);
            InterHeader { intra, last, golden, is_reversed }
        });
        if bits.is_overrun() {
            return Err(CUT_OFF);
        }
        Ok(FrameHeader {
            color_space,
            filter,
            partition_count,
            steps,
            inter,
            refresh_golden,
            refresh_alternate,
            refresh_last,
            saved_probabilities,
            skip_probability,
        })
    }
}

/// Splits the data after the first partition into the ones that hold the coefficients.
pub fn split_partitions(data: &[u8], count: usize) -> Result<Vec<BoolReader<'_>>> {
    let (sizes, mut rest) = data.split_at_checked(3 * (count - 1)).ok_or(CUT_OFF)?;
    let mut partitions = Vec::with_capacity(count);
    for size in sizes.chunks_exact(3) {
        let size = u32::from_le_bytes([size[0], size[1], size[2], 0]) as usize;
        let (partition, after) = rest.split_at_checked(size).ok_or(CUT_OFF)?;
        partitions.push(BoolReader::new(partition));
        rest = after;
    }
    partitions.push(BoolReader::new(rest));
    Ok(partitions)
}

fn read_byte(bits: &mut BoolReader) -> u8 {
    bits.read_number(8) as u8
}

/// Reads a number and its sign, which are only there after a set flag.
fn read_optional_signed(bits: &mut BoolReader, length: u32) -> Option<i32> {
    bits.read_flag().then(|| {
        let value = bits.read_number(length) as i32;
        if bits.read_flag() {
            -value
        } else {
            value
        }
    })
}
