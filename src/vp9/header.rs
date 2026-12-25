//! The uncompressed header: everything that is stored about a frame before the arithmetic coded data.

use super::bits::BitReader;
use super::block::{ALTREF, GOLDEN, LAST};
use crate::error::{DecodeError, Result};
use crate::frame::{ChromaLayout, ColorSpace, Format};

pub(crate) const MAX_SEGMENTS: usize = 8;

/// The largest strength of the loop filter.
const MAX_LEVEL: i32 = 63;

/// The size of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameSize {
    pub width: usize,
    pub height: usize,
    /// The size in units of 8x8 luma samples, rounded up.
    pub columns: usize,
    pub rows: usize,
}

impl FrameSize {
    pub fn new(width: usize, height: usize) -> Self {
        FrameSize { width, height, columns: width.div_ceil(8), rows: height.div_ceil(8) }
    }

    fn parse(r: &mut BitReader) -> Result<Self> {
        let (width, height) = (r.bits(16)? + 1, r.bits(16)? + 1);
        Ok(Self::new(width as usize, height as usize))
    }

    /// The width and height of a plane that is `1 << shift` times smaller than luma.
    pub fn plane(&self, (shift_x, shift_y): (usize, usize)) -> (usize, usize) {
        ((self.width + shift_x) >> shift_x, (self.height + shift_y) >> shift_y)
    }
}

/// What the samples are like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ColorConfig {
    pub bit_depth: u8,
    pub layout: ChromaLayout,
    pub color_space: ColorSpace,
    pub full_range: bool,
}

impl ColorConfig {
    /// Intra-only frames in the simplest profile do not say it.
    const DEFAULT: Self = ColorConfig {
        bit_depth: 8,
        layout: ChromaLayout::Yuv420,
        color_space: ColorSpace::Bt601,
        full_range: false,
    };

    fn parse(r: &mut BitReader, profile: u32) -> Result<Self> {
        let bit_depth = match profile >= 2 {
            true if r.flag()? => 12,
            true => 10,
            false => 8,
        };
        let has_layout = profile % 2 == 1;
        let color_space = match r.bits(3)? {
            1 => ColorSpace::Bt601,
            2 => ColorSpace::Bt709,
            3 => ColorSpace::Smpte170,
            4 => ColorSpace::Smpte240,
            5 => ColorSpace::Bt2020,
            7 => ColorSpace::Srgb,
            _ => ColorSpace::Unknown,
        };
        let mut layout = ChromaLayout::Yuv420;
        let mut full_range = true;
        if color_space == ColorSpace::Srgb {
            if !has_layout {
                return Err(DecodeError::Invalid("RGB in a profile without it"));
            }
            layout = ChromaLayout::Yuv444;
        } else {
            full_range = r.flag()?;
            if has_layout {
                layout = match (r.flag()?, r.flag()?) {
                    (true, true) => {
                        return Err(DecodeError::Invalid("4:2:0 in a profile for other layouts"))
                    }
                    (true, false) => ChromaLayout::Yuv422,
                    (false, true) => ChromaLayout::Yuv440,
                    (false, false) => ChromaLayout::Yuv444,
                };
            }
        }
        if has_layout && r.flag()? {
            return Err(DecodeError::Unsupported("a reserved bit is set"));
        }
        Ok(ColorConfig { bit_depth, layout, color_space, full_range })
    }

    pub fn format(&self, size: &FrameSize) -> Format {
        Format {
            width: size.width,
            height: size.height,
            bit_depth: self.bit_depth,
            layout: self.layout,
            color_space: self.color_space,
            full_range: self.full_range,
        }
    }
}

/// The interpolation filter that mixes the two closest samples.
pub(crate) const BILINEAR: u8 = 3;

/// The settings of the loop filter that later frames take over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelDeltas {
    pub enabled: bool,
    /// Changes for blocks by their first reference frame.
    pub references: [i8; 4],
    /// Changes for blocks without motion, and for the others.
    pub modes: [i8; 2],
}

impl Default for LevelDeltas {
    fn default() -> Self {
        LevelDeltas { enabled: true, references: [1, 0, -1, -1], modes: [0; 2] }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoopFilter {
    pub level: u8,
    pub sharpness: u8,
    pub deltas: LevelDeltas,
}

impl LoopFilter {
    fn parse(r: &mut BitReader, previous: LevelDeltas) -> Result<Self> {
        let (level, sharpness) = (r.small(6)?, r.small(3)?);
        let mut deltas = previous;
        deltas.enabled = r.flag()?;
        if deltas.enabled && r.flag()? {
            for delta in deltas.references.iter_mut().chain(&mut deltas.modes) {
                if r.flag()? {
                    *delta = r.signed(6)? as i8;
                }
            }
        }
        Ok(LoopFilter { level, sharpness, deltas })
    }

    /// The strength for each segment, first reference frame, and kind of mode.
    pub fn levels(&self, segmentation: &Segmentation) -> [[[u8; 2]; 4]; MAX_SEGMENTS] {
        let shift = self.level >> 5;
        std::array::from_fn(|segment| {
            let mut level = i32::from(self.level);
            if let Some(value) = segmentation.feature(segment as u8, |f| f.level) {
                level = if segmentation.is_absolute { 0 } else { level } + i32::from(value);
                level = level.clamp(0, MAX_LEVEL);
            }
            std::array::from_fn(|reference| {
                std::array::from_fn(|mode| {
                    let mut level = level;
                    if self.deltas.enabled {
                        level += i32::from(self.deltas.references[reference]) << shift;
                        if reference > 0 {
                            level += i32::from(self.deltas.modes[mode]) << shift;
                        }
                    }
                    level.clamp(0, MAX_LEVEL) as u8
                })
            })
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Quantization {
    /// The step size of most luma coefficients, as an index into a table.
    pub base_index: u8,
    /// Differences for the first luma coefficient, and for the first one and others of the color
    /// planes.
    pub luma_dc: i8,
    pub chroma_dc: i8,
    pub chroma_ac: i8,
}

impl Quantization {
    fn parse(r: &mut BitReader) -> Result<Self> {
        let base_index = r.small(8)?;
        let mut delta = || Ok(if r.flag()? { r.signed(4)? as i8 } else { 0 });
        Ok(Quantization { base_index, luma_dc: delta()?, chroma_dc: delta()?, chroma_ac: delta()? })
    }

    pub fn is_lossless(&self) -> bool {
        (self.base_index, self.luma_dc, self.chroma_dc, self.chroma_ac) == (0, 0, 0, 0)
    }
}

/// What is different for the blocks of a segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SegmentFeatures {
    /// The quantizer index, or a change of it.
    pub quantizer: Option<i16>,
    /// The strength of the loop filter, or a change of it.
    pub level: Option<i16>,
    pub reference: Option<u8>,
    /// There are no coefficients and no motion.
    pub skip: bool,
}

/// How the segmentation map is stored in this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MapUpdate {
    /// The probabilities for the segment of a block.
    pub tree: [u8; 7],
    /// If segments can be predicted from the last map, the probabilities that they are not.
    pub prediction: Option<[u8; 3]>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Segmentation {
    pub enabled: bool,
    /// Without it, blocks have the same segments as before.
    pub update: Option<MapUpdate>,
    /// Whether features replace the values of the frame, instead of changing them.
    pub is_absolute: bool,
    pub features: [SegmentFeatures; MAX_SEGMENTS],
}

impl Segmentation {
    fn parse(r: &mut BitReader, previous: Self) -> Result<Self> {
        let mut segmentation = Segmentation { enabled: r.flag()?, update: None, ..previous };
        if !segmentation.enabled {
            return Ok(segmentation);
        }
        if r.flag()? {
            let mut probability = || Ok(if r.flag()? { r.small(8)? } else { 255 });
            let mut tree = [0; 7];
            for value in &mut tree {
                *value = probability()?;
            }
            let mut prediction = None;
            if r.flag()? {
                let mut probability = || Ok(if r.flag()? { r.small(8)? } else { 255 });
                prediction = Some([probability()?, probability()?, probability()?]);
            }
            segmentation.update = Some(MapUpdate { tree, prediction });
        }
        if r.flag()? {
            segmentation.is_absolute = r.flag()?;
            for features in &mut segmentation.features {
                let mut value =
                    |bits| Ok(if r.flag()? { Some(r.signed(bits)? as i16) } else { None });
                *features = SegmentFeatures {
                    quantizer: value(8)?,
                    level: value(6)?,
                    reference: if r.flag()? { Some(r.small(2)?) } else { None },
                    skip: r.flag()?,
                };
            }
        }
        Ok(segmentation)
    }

    /// Something that may be different for a segment.
    pub fn feature<T>(
        &self,
        segment: u8,
        find: impl Fn(&SegmentFeatures) -> Option<T>,
    ) -> Option<T> {
        if !self.enabled {
            return None;
        }
        find(&self.features[usize::from(segment)])
    }

    pub fn has_skip(&self, segment: u8) -> bool {
        self.enabled && self.features[usize::from(segment)].skip
    }

    pub fn quantizer_index(&self, segment: u8, base: u8) -> u8 {
        match self.feature(segment, |f| f.quantizer) {
            Some(value) if self.is_absolute => value.clamp(0, 255) as u8,
            Some(value) => (i16::from(base) + value).clamp(0, 255) as u8,
            None => base,
        }
    }
}

/// Which probabilities go back to their defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContextReset {
    None,
    /// One of the four sets that are kept.
    One(usize),
    All,
}

/// Two reference frames for blocks that are predicted from both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompoundReferences {
    /// This one is always used.
    pub fixed: u8,
    /// And one of these.
    pub variable: [u8; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FrameHeader {
    pub is_key: bool,
    /// Whether no block is predicted from other frames.
    pub is_intra: bool,
    pub show_frame: bool,
    pub error_resilient: bool,
    pub context_reset: ContextReset,
    pub color: ColorConfig,
    /// The slots that this frame is stored in once it is decoded, one bit for each.
    pub refresh: u8,
    /// The slots of the three reference frames.
    pub ref_slots: [u8; 3],
    /// Whether each reference frame is in the other direction, by its number. The first is not
    /// used.
    pub sign_bias: [bool; 4],
    pub size: FrameSize,
    pub high_precision_mv: bool,
    /// The filter for all blocks. Without it, each block chooses.
    pub filter: Option<u8>,
    /// Whether the probabilities at the end of the frame are kept.
    pub refresh_context: bool,
    /// Whether the probabilities adapt to what was read.
    pub adapt: bool,
    /// Which of the four sets of probabilities to use.
    pub context: usize,
    pub loop_filter: LoopFilter,
    pub quantization: Quantization,
    pub segmentation: Segmentation,
    pub tile_columns_log2: u32,
    pub tile_rows_log2: u32,
    /// How many bytes the compressed header has.
    pub compressed_size: usize,
}

/// What the header has to know about earlier frames.
pub(crate) struct Earlier<'a> {
    pub color: Option<ColorConfig>,
    /// The size and samples of the frames in the eight slots.
    pub slots: [Option<(FrameSize, ColorConfig)>; 8],
    pub level_deltas: LevelDeltas,
    pub segmentation: &'a Segmentation,
}

#[derive(Debug, PartialEq)]
pub(crate) enum ParsedHeader {
    /// Shows the frame in this slot again.
    ShowExisting(usize),
    New(Box<FrameHeader>),
}

fn check_sync_code(r: &mut BitReader) -> Result<()> {
    match r.bits(24)? {
        0x49_83_42 => Ok(()),
        _ => Err(DecodeError::Invalid("the sync code is wrong")),
    }
}

/// Reads the size at which the frame should be shown. It does not matter for decoding, and hardly any
/// program looks at it.
fn skip_render_size(r: &mut BitReader) -> Result<()> {
    if r.flag()? {
        r.bits(32)?;
    }
    Ok(())
}

impl FrameHeader {
    /// Reads a header. As soon as it is known which slots the frame goes to, they are written to
    /// `refresh`.
    pub fn parse(r: &mut BitReader, earlier: &Earlier, refresh: &mut u8) -> Result<ParsedHeader> {
        if r.bits(2)? != 2 {
            return Err(DecodeError::Invalid("this is not a VP9 frame"));
        }
        let profile = r.bits(1)? + 2 * r.bits(1)?;
        if profile == 3 && r.flag()? {
            return Err(DecodeError::Unsupported("a profile that does not exist yet"));
        }
        if r.flag()? {
            return Ok(ParsedHeader::ShowExisting(r.bits(3)? as usize));
        }
        let is_key = !r.flag()?;
        let show_frame = r.flag()?;
        let error_resilient = r.flag()?;
        let is_intra_only = !is_key && !show_frame && r.flag()?;
        let is_intra = is_key || is_intra_only;
        let reset = if is_key || error_resilient { 0 } else { r.bits(2)? };

        let color;
        let size;
        let mut ref_slots = [0; 3];
        let mut sign_bias = [false; 4];
        let mut high_precision_mv = false;
        let mut filter = Some(0);
        if is_key {
            check_sync_code(r)?;
            *refresh = 0xff;
            color = ColorConfig::parse(r, profile)?;
            size = FrameSize::parse(r)?;
            skip_render_size(r)?;
        } else if is_intra_only {
            check_sync_code(r)?;
            color = match profile {
                0 => ColorConfig::DEFAULT,
                _ => ColorConfig::parse(r, profile)?,
            };
            *refresh = r.small(8)?;
            size = FrameSize::parse(r)?;
            skip_render_size(r)?;
        } else {
            *refresh = r.small(8)?;
            for (slot, bias) in ref_slots.iter_mut().zip(&mut sign_bias[1..]) {
                *slot = r.small(3)?;
                *bias = r.flag()?;
            }
            color = earlier.color.ok_or(DecodeError::MissingReference)?;
            let mut found = None;
            for slot in ref_slots {
                if r.flag()? {
                    let reference = earlier.slots[usize::from(slot)];
                    found = Some(reference.ok_or(DecodeError::MissingReference)?.0);
                    break;
                }
            }
            size = match found {
                Some(size) => size,
                None => FrameSize::parse(r)?,
            };
            skip_render_size(r)?;
            high_precision_mv = r.flag()?;
            // The numbers in the file have another order.
            filter = if r.flag()? { None } else { Some([1, 0, 2, BILINEAR][r.bits(2)? as usize]) };
        }

        let refresh_context = !error_resilient && r.flag()?;
        let adapt = !error_resilient && !r.flag()?;
        let mut context = r.bits(2)? as usize;
        let mut context_reset = ContextReset::None;
        let mut deltas = earlier.level_deltas;
        let mut segmentation = earlier.segmentation.clone();
        if is_intra || error_resilient {
            context_reset = match reset {
                _ if is_key || error_resilient => ContextReset::All,
                3 => ContextReset::All,
                2 => ContextReset::One(context),
                _ => ContextReset::None,
            };
            context = 0;
            // Everything that does not come from this frame. The directions of the reference frames
            // were read just before, but they are cleared anyway.
            sign_bias = [false; 4];
            deltas = LevelDeltas::default();
            segmentation = Segmentation::default();
        }
        let loop_filter = LoopFilter::parse(r, deltas)?;
        let quantization = Quantization::parse(r)?;
        let segmentation = Segmentation::parse(r, segmentation)?;

        let superblocks = size.columns.div_ceil(8);
        let mut tile_columns_log2 = 0;
        while 64 << tile_columns_log2 < superblocks {
            tile_columns_log2 += 1;
        }
        while superblocks >> (tile_columns_log2 + 1) >= 4 && r.flag()? {
            tile_columns_log2 += 1;
        }
        let tile_rows_log2 = if r.flag()? { 1 + r.bits(1)? } else { 0 };
        let compressed_size = r.bits(16)? as usize;
        if compressed_size == 0 {
            return Err(DecodeError::Invalid("the compressed header is missing"));
        }
        Ok(ParsedHeader::New(Box::new(FrameHeader {
            is_key,
            is_intra,
            show_frame,
            error_resilient,
            context_reset,
            color,
            refresh: *refresh,
            ref_slots,
            sign_bias,
            size,
            high_precision_mv,
            filter,
            refresh_context,
            adapt,
            context,
            loop_filter,
            quantization,
            segmentation,
            tile_columns_log2,
            tile_rows_log2,
            compressed_size,
        })))
    }

    /// The frames for blocks with two references. There are none if all frames are in the same
    /// direction.
    pub fn compound_references(&self) -> Option<CompoundReferences> {
        let [_, last, golden, altref] = self.sign_bias;
        let (fixed, variable) = match (last == golden, last == altref) {
            (true, true) => return None,
            (true, false) => (ALTREF, [LAST, GOLDEN]),
            (false, true) => (GOLDEN, [LAST, ALTREF]),
            (false, false) => (LAST, [GOLDEN, ALTREF]),
        };
        Some(CompoundReferences { fixed, variable })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_levels() {
        let mut segmentation = Segmentation { enabled: true, ..Default::default() };
        segmentation.features[1].level = Some(-10);
        let mut filter = LoopFilter { level: 40, ..Default::default() };
        let levels = filter.levels(&segmentation);
        assert_eq!(levels[0], [[42; 2], [40; 2], [38; 2], [38; 2]]);
        assert_eq!(levels[1][1], [30; 2]);
        filter.deltas.modes = [-1, 1];
        segmentation.is_absolute = true;
        let levels = filter.levels(&segmentation);
        assert_eq!(levels[1], [[2, 2], [0, 2], [0, 0], [0, 0]]);
    }

    #[test]
    fn missing_key_frame() {
        let earlier = Earlier {
            color: None,
            slots: [None; 8],
            level_deltas: LevelDeltas::default(),
            segmentation: &Segmentation::default(),
        };
        // An inter frame that replaces the first slot
        let data = [0b1000_0110, 0b0000_0000, 0b0100_0000, 0, 0, 0];
        let mut refresh = 0xff;
        let result = FrameHeader::parse(&mut BitReader::new(&data), &earlier, &mut refresh);
        assert_eq!(result, Err(DecodeError::MissingReference));
        assert_eq!(refresh, 1);
    }
}
