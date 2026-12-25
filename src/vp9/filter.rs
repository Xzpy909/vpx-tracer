//! The loop filter: smooths the edges between transforms.
//!
//! The order matters, because a sample can be changed several times. In each superblock, all
//! vertical edges come first and then the horizontal ones. The next superblock follows after that.

use super::block::{mode, BlockInfo, BlockSize, TxSize};
use super::grid::Grid;
use super::header::{FrameHeader, MAX_SEGMENTS};
use super::sample::Sample;
use super::tile::SUPERBLOCK;
use super::{transpose, transpose_rows};

/// The direction of the edges
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Vertical,
    Horizontal,
}

/// The settings for all edges of a frame
pub(crate) struct LoopFilter {
    is_used: bool,
    /// How strongly the edges of a block are smoothed, by its segment, its first reference frame,
    /// and whether it has motion.
    levels: [[[u8; 2]; 4]; MAX_SEGMENTS],
    /// The limits for each strength
    limits: [Limits; 64],
}

impl LoopFilter {
    pub fn new(header: &FrameHeader) -> Self {
        let settings = &header.loop_filter;
        let bit_depth = header.color.bit_depth;
        LoopFilter {
            is_used: settings.level > 0,
            levels: settings.levels(&header.segmentation),
            limits: std::array::from_fn(|level| {
                Limits::new(level as i16, settings.sharpness.into(), bit_depth)
            }),
        }
    }

    pub fn is_used(&self) -> bool {
        self.is_used
    }

    fn level(&self, block: &BlockInfo) -> u8 {
        let has_motion = matches!(block.mode, mode::NEAREST | mode::NEAR | mode::NEW);
        let levels = &self.levels[usize::from(block.segment)];
        levels[usize::from(block.references[0])][usize::from(has_motion)]
    }

    /// Works out what the filter needs to know about a block.
    pub fn edges(&self, block: &BlockInfo, shifts: (usize, usize)) -> Edges {
        let tx_sizes = [block.tx_size, block.size.uv_tx_size(block.tx_size, shifts)];
        let has_inner = !block.skip || !block.is_inter();
        let masks = |tx_size: TxSize, shifts: (usize, usize)| {
            // Color planes ignore the edges of blocks that are smaller than 16 luma samples in that
            // direction.
            let size = |shift: usize| match shift {
                0 => block.size,
                _ => block.size.max(BlockSize::B16x16),
            };
            let tx_units = if has_inner { tx_size.side().div_ceil(8) } else { SUPERBLOCK };
            let mask = |units: usize| units.min(tx_units) as u8 - 1;
            [mask(size(shifts.0).width8() >> shifts.0), mask(size(shifts.1).height8() >> shifts.1)]
        };
        Edges {
            level: self.level(block),
            has_inner,
            tx_sizes,
            masks: [masks(tx_sizes[0], (0, 0)), masks(tx_sizes[1], shifts)],
        }
    }

    /// Smooths the edges in a superblock and on its left and upper sides. The position is in units
    /// of 8 luma samples.
    pub fn filter_superblock<S: Sample>(
        &self,
        header: &FrameHeader,
        blocks: &Grid<Edges>,
        planes: &mut [Grid<S>],
        place: (usize, usize),
    ) {
        for (plane, samples) in planes.iter_mut().enumerate() {
            let shifts = if plane > 0 { header.color.layout.shifts() } else { (0, 0) };
            let filter = PlaneFilter { settings: self, header, blocks, plane, shifts };
            filter.filter(samples, place, Pass::Vertical);
            filter.filter(samples, place, Pass::Horizontal);
        }
    }
}

/// Which edges of a block have to be smoothed, and how.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Edges {
    level: u8,
    /// Whether the edges between the transforms are smoothed too.
    has_inner: bool,
    /// The sizes of the transforms in luma and in the color planes.
    tx_sizes: [TxSize; 2],
    /// For luma and the color planes, and for vertical and horizontal edges: there is an edge where
    /// the position has none of these bits. It is in units of 8 samples of the plane.
    masks: [[u8; 2]; 2],
}

/// Smooths the edges in one plane.
struct PlaneFilter<'a> {
    settings: &'a LoopFilter,
    header: &'a FrameHeader,
    blocks: &'a Grid<Edges>,
    plane: usize,
    shifts: (usize, usize),
}

impl PlaneFilter<'_> {
    /// Smooths all edges of one direction in a superblock.
    fn filter<S: Sample>(
        &self,
        samples: &mut Grid<S>,
        (first_row, first_column): (usize, usize),
        pass: Pass,
    ) {
        let (shift_x, shift_y) = self.shifts;
        let kind = self.plane.min(1);
        let size = &self.header.size;
        let stride = samples.stride();
        let end_row = (first_row + SUPERBLOCK).min(size.rows);
        let end_column = (first_column + SUPERBLOCK).min(size.columns);
        // Each step covers 8x8 samples of the plane, which belong to one block.
        for row in (first_row..end_row).step_by(1 << shift_y) {
            let line = (row * 8) >> shift_y;
            let blocks = self.blocks.row(row, first_column..end_column);
            for (block, column) in blocks.iter().zip(first_column..).step_by(1 << shift_x) {
                if block.level == 0 {
                    continue;
                }
                let limits = &self.settings.limits[usize::from(block.level & 63)];
                let tx_size = block.tx_sizes[kind];
                let start = (column * 8) >> shift_x;
                let (position, end, shift) = match pass {
                    Pass::Vertical => (column, size.columns, shift_x),
                    Pass::Horizontal => (row, size.rows, shift_y),
                };
                // The position in units of 8 samples of the plane
                let unit = (position % SUPERBLOCK) >> shift;
                if position > 0 && unit & usize::from(block.masks[kind][pass as usize]) == 0 {
                    // Edges every 32 samples always get at least the medium filter.
                    let mut size = tx_size.min(TxSize::T16x16);
                    if size == TxSize::T4x4 && unit % 4 == 0 {
                        size = TxSize::T8x8;
                    }
                    // The wide filter would reach over the edge of the frame.
                    if size == TxSize::T16x16 && shift == 1 && position + 1 == end {
                        size = TxSize::T8x8;
                    }
                    let reach = if size == TxSize::T16x16 { 8 } else { 4 };
                    let samples = match pass {
                        Pass::Vertical => samples.tail_mut(line, start - reach),
                        Pass::Horizontal => samples.tail_mut(line - reach, start),
                    };
                    match size {
                        TxSize::T4x4 => smooth_edge::<4, S>(samples, stride, pass, limits),
                        TxSize::T8x8 => smooth_edge::<6, S>(samples, stride, pass, limits),
                        _ => smooth_edge::<14, S>(samples, stride, pass, limits),
                    }
                }

                // The edge in the middle of the 8x8 samples
                let is_visible = shift == 0 || position + 1 < end;
                // This exception is a part of the format.
                let is_left_out =
                    pass == Pass::Horizontal && shift_x == 1 && column + 1 == size.columns;
                if tx_size == TxSize::T4x4 && block.has_inner && is_visible && !is_left_out {
                    // It starts to read at the edge before that.
                    smooth_edge::<4, S>(samples.tail_mut(line, start), stride, pass, limits);
                }
            }
        }
    }
}

/// The largest differences between samples for each kind of smoothing
#[derive(Clone, Copy)]
struct Limits {
    /// Between neighbors on one side
    inner: i16,
    /// Across the edge
    edge: i16,
    /// Above this, only the closest samples are changed.
    detail: i16,
    /// In a flat area, where more samples are changed
    flat: i16,
    /// Half the number of values that a sample can have
    half: i16,
}

impl Limits {
    fn new(level: i16, sharpness: i16, bit_depth: u8) -> Self {
        let mut inner = level >> (i16::from(sharpness > 0) + i16::from(sharpness > 4));
        if sharpness > 0 {
            inner = inner.min(9 - sharpness);
        }
        let inner = inner.max(1);
        let shift = bit_depth - 8;
        Limits {
            inner: inner << shift,
            edge: (2 * (level + 2) + inner) << shift,
            detail: level >> 4 << shift,
            flat: 1 << shift,
            half: 128 << shift,
        }
    }
}

/// How many lines across an edge are smoothed at once
const LANES: usize = 8;

/// A sample of each line, or a condition. Conditions are -1 if they are true, and 0 otherwise.
type Lanes = [i16; LANES];

/// The samples across an edge: 8 for each line, in the order of the frame.
type Square = [Lanes; 8];

/// Reads 8 samples of 8 lines.
#[inline(always)]
fn load<S: Sample>(samples: &[S], stride: usize, pass: Pass) -> Square {
    let mut square = [[0; LANES]; 8];
    if pass == Pass::Vertical {
        let rows = |i: usize| samples[i * stride..].first_chunk().expect("there are 8 lines");
        for (value, sample) in square.as_flattened_mut().iter_mut().zip(transpose_rows(rows)) {
            *value = sample.get() as i16;
        }
    } else {
        for (values, row) in square.iter_mut().zip(samples.chunks(stride)) {
            if let Some(row) = row.first_chunk::<LANES>() {
                (0..LANES).for_each(|l| values[l] = row[l].get() as i16);
            }
        }
    }
    square
}

/// The opposite of `load`.
#[inline(always)]
fn store<S: Sample>(values: &Square, samples: &mut [S], stride: usize, pass: Pass) {
    let mut rows = [S::default(); 64];
    for (sample, &value) in rows.iter_mut().zip(values.as_flattened()) {
        *sample = S::new(value as u16);
    }
    if pass == Pass::Vertical {
        let input = rows;
        transpose(&input, &mut rows);
    }
    for (values, row) in rows.chunks_exact(8).zip(samples.chunks_mut(stride)) {
        if let Some(row) = row.first_chunk_mut::<8>() {
            row.copy_from_slice(values);
        }
    }
}

/// Smooths 8 lines across an edge. The samples start with the first one that can be read: 8 samples
/// before the edge for the wide filter, and otherwise 4. For each line, this changes up to
/// `CHANGED` samples, or four.
#[inline(never)]
fn smooth_edge<const CHANGED: usize, S: Sample>(
    samples: &mut [S],
    stride: usize,
    pass: Pass,
    limits: &Limits,
) {
    let distance = if pass == Pass::Vertical { 1 } else { stride };
    let inner = if CHANGED == 14 { &mut samples[4 * distance..] } else { &mut *samples };
    let mut line = load(inner, stride, pass);
    let Areas { is_smooth, mut is_flat } = Areas::find(&line, limits);
    if !has_any(&is_smooth) {
        return;
    }
    if CHANGED < 6 || !has_any(&is_flat) {
        smooth_narrow(&mut line, &is_smooth, limits);
        store(&line, inner, stride, pass);
        return;
    }
    let original = line;
    if is_flat != is_smooth {
        smooth_narrow(&mut line, &is_smooth, limits);
    }
    smooth_flat::<8, 3>(&original, &is_flat, &mut line);
    if CHANGED == 14 {
        let before = load(samples, stride, pass);
        let after = load(&samples[8 * distance..], stride, pass);
        let mut wide = [[0; LANES]; 16];
        wide[..8].copy_from_slice(&before);
        wide[8..].copy_from_slice(&after);
        find_wide(&wide, limits, &mut is_flat);
        if has_any(&is_flat) {
            let mut output = wide;
            output[4..12].copy_from_slice(&line);
            smooth_flat::<16, 7>(&wide, &is_flat, &mut output);
            let (before, after) = output.split_at(8);
            if let (Some(before), Some(after)) = (before.first_chunk(), after.first_chunk()) {
                store(before, samples, stride, pass);
                store(after, &mut samples[8 * distance..], stride, pass);
            }
            return;
        }
        store(&line, &mut samples[4 * distance..], stride, pass);
    } else {
        store(&line, samples, stride, pass);
    }
}

/// Whether a condition is true for any line
#[inline(always)]
fn has_any(condition: &Lanes) -> bool {
    condition.iter().fold(0, |any, value| any | value) != 0
}

/// How each line has to be smoothed. The second condition includes the first one.
struct Areas {
    is_smooth: Lanes,
    /// Three samples on each side change.
    is_flat: Lanes,
}

#[inline(always)]
fn condition(value: bool) -> i16 {
    -i16::from(value)
}

// The compiler uses vector instructions for the functions below, because each of them is a loop
// over the lanes without branches or calls. This does not work if they become a part of their
// caller.
impl Areas {
    #[inline(never)]
    fn find(line: &Square, limits: &Limits) -> Self {
        let &Limits { inner, edge, flat, .. } = limits;
        let mut areas = Areas { is_smooth: [0; LANES], is_flat: [0; LANES] };
        for l in 0..LANES {
            let [p3, p2, p1, p0] = [line[0][l], line[1][l], line[2][l], line[3][l]];
            let [q0, q1, q2, q3] = [line[4][l], line[5][l], line[6][l], line[7][l]];
            let closest = (p1 - p0).abs().max((q1 - q0).abs());
            let next = (p2 - p1).abs().max((q2 - q1).abs());
            let last = (p3 - p2).abs().max((q3 - q2).abs());
            let across = (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2;
            let is_smooth =
                condition(closest.max(next).max(last) <= inner) & condition(across <= edge);
            let second = (p2 - p0).abs().max((q2 - q0).abs());
            let third = (p3 - p0).abs().max((q3 - q0).abs());
            areas.is_smooth[l] = is_smooth;
            areas.is_flat[l] = is_smooth & condition(closest.max(second).max(third) <= flat);
        }
        areas
    }
}

/// Finds out in which of the flat lines the samples further away are flat too. Seven samples on
/// each side change in these.
#[inline(never)]
fn find_wide(line: &[Lanes; 16], limits: &Limits, is_flat: &mut Lanes) {
    for l in 0..LANES {
        let (p0, q0) = (line[7][l], line[8][l]);
        let mut distance = 0;
        for i in 0..4 {
            distance = distance.max((line[i][l] - p0).abs()).max((line[12 + i][l] - q0).abs());
        }
        is_flat[l] &= condition(distance <= limits.flat);
    }
}

/// Changes the two closest samples on each side of the edge.
#[inline(never)]
fn smooth_narrow(line: &mut Square, is_used: &Lanes, &Limits { detail, half, .. }: &Limits) {
    let clamp = |value: i16| value.max(-half).min(half - 1);
    let limit = |value: i16| value.max(0).min(2 * half - 1);
    for l in 0..LANES {
        let (p1, p0, q0, q1) = (line[2][l], line[3][l], line[4][l], line[5][l]);
        let used = is_used[l];
        let has_detail = condition((p1 - p0).abs().max((q1 - q0).abs()) > detail);
        let difference = clamp(p1 - q1) & has_detail;
        let difference = clamp(difference + 3 * (q0 - p0)) & used;
        let change_q = clamp(difference + 4) >> 3;
        let change_p = clamp(difference + 3) >> 3;
        let outer = ((change_q + 1) >> 1) & !has_detail;
        // Without a difference, all changes are zero.
        line[2][l] = limit(p1 + outer);
        line[3][l] = limit(p0 + change_p);
        line[4][l] = limit(q0 - change_q);
        line[5][l] = limit(q1 - outer);
    }
}

#[inline(always)]
fn select(condition: i16, new: i16, old: i16) -> i16 {
    (new & condition) | (old & !condition)
}

/// Replaces `TAPS` samples on each side of the edge with averages. An average has `TAPS` samples
/// on each side of the center, which counts twice.
#[inline(never)]
fn smooth_flat<const BOTH: usize, const TAPS: usize>(
    line: &[Lanes; BOTH],
    is_used: &Lanes,
    output: &mut [Lanes; BOTH],
) {
    let edge = BOTH / 2;
    if edge <= TAPS {
        return;
    }
    // The outermost samples that are used stay the same.
    let (first, last) = (edge - TAPS - 1, edge + TAPS);
    let shift = (TAPS + 1).ilog2() + 1;
    // The sums can need all 16 bits.
    let mut sums = [1u16 << shift >> 1; LANES];
    let start = first + 1;
    let before = |i: usize| (i - first).saturating_sub(TAPS) + first;
    for i in 0..=2 * TAPS {
        // Around the first average
        let values = &line[before(start + i)];
        (0..LANES).for_each(|l| sums[l] = sums[l].wrapping_add(values[l] as u16));
    }
    for i in start..last {
        let (new, old) = (&line[(i + TAPS + 1).min(last)], &line[before(i)]);
        for l in 0..LANES {
            let center = line[i][l] as u16;
            let average = sums[l].wrapping_add(center) >> shift;
            output[i][l] = select(is_used[l], average as i16, output[i][l]);
            sums[l] = sums[l].wrapping_add(new[l] as u16).wrapping_sub(old[l] as u16);
        }
    }
}
