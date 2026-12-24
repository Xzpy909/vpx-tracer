//! The loop filter: smooths the edges between transforms.
//!
//! The order matters, because a sample can be changed several times. In each superblock, all
//! vertical edges come first and then the horizontal ones. The next superblock follows after that.

use super::block::{mode, BlockInfo, BlockSize, TxSize};
use super::grid::Grid;
use super::header::{FrameHeader, MAX_SEGMENTS};
use super::tile::SUPERBLOCK;
use super::transpose;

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

    /// Smooths the edges in a superblock and on its left and upper sides. The position is in units
    /// of 8 luma samples.
    pub fn filter_superblock(
        &self,
        header: &FrameHeader,
        blocks: &Grid<BlockInfo>,
        planes: &mut [Grid<u16>],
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

/// Smooths the edges in one plane.
struct PlaneFilter<'a> {
    settings: &'a LoopFilter,
    header: &'a FrameHeader,
    blocks: &'a Grid<BlockInfo>,
    plane: usize,
    shifts: (usize, usize),
}

impl PlaneFilter<'_> {
    /// Smooths all edges of one direction in a superblock.
    fn filter(
        &self,
        samples: &mut Grid<u16>,
        (first_row, first_column): (usize, usize),
        pass: Pass,
    ) {
        let (shift_x, shift_y) = self.shifts;
        let size = &self.header.size;
        let stride = samples.stride();
        let end_row = (first_row + SUPERBLOCK).min(size.rows);
        let end_column = (first_column + SUPERBLOCK).min(size.columns);
        // Each step covers 8x8 samples of the plane, which belong to one block.
        for row in (first_row..end_row).step_by(1 << shift_y) {
            let line = (row * 8) >> shift_y;
            for column in (first_column..end_column).step_by(1 << shift_x) {
                let block = &self.blocks[(row, column)];
                let level = self.settings.level(block);
                if level == 0 {
                    continue;
                }
                let limits = &self.settings.limits[usize::from(level)];
                let tx_size = match self.plane {
                    0 => block.tx_size,
                    _ => block.size.uv_tx_size(block.tx_size, self.shifts),
                };
                let has_inner_edges = !block.skip || !block.is_inter();
                let start = (column * 8) >> shift_x;
                let (position, end, shift) = match pass {
                    Pass::Vertical => (column, size.columns, shift_x),
                    Pass::Horizontal => (row, size.rows, shift_y),
                };
                // The position in units of 8 samples of the plane
                let unit = (position % SUPERBLOCK) >> shift;
                let is_tx_edge = (2 * unit) % tx_size.side4() == 0;
                if position > 0
                    && (is_tx_edge && has_inner_edges || self.is_block_edge(block, position, pass))
                {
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
                        TxSize::T4x4 => smooth_edge::<4, 8, 0>(samples, stride, pass, limits),
                        TxSize::T8x8 => smooth_edge::<4, 8, 6>(samples, stride, pass, limits),
                        _ => smooth_edge::<8, 16, 14>(samples, stride, pass, limits),
                    }
                }

                // The edge in the middle of the 8x8 samples
                let is_visible = shift == 0 || position + 1 < end;
                // This exception is a part of the format.
                let is_left_out =
                    pass == Pass::Horizontal && shift_x == 1 && column + 1 == size.columns;
                if tx_size == TxSize::T4x4 && has_inner_edges && is_visible && !is_left_out {
                    // It starts to read at the edge before that.
                    smooth_edge::<4, 8, 0>(samples.tail_mut(line, start), stride, pass, limits);
                }
            }
        }
    }

    /// Whether a block starts at a position. Color planes ignore the edges of blocks that are
    /// smaller than 16 luma samples in that direction.
    fn is_block_edge(&self, block: &BlockInfo, position: usize, pass: Pass) -> bool {
        let (shift, length) = match pass {
            Pass::Vertical => (self.shifts.0, BlockSize::width8 as fn(BlockSize) -> usize),
            Pass::Horizontal => (self.shifts.1, BlockSize::height8 as fn(BlockSize) -> usize),
        };
        let size = if shift == 1 { block.size.max(BlockSize::B16x16) } else { block.size };
        position % length(size) == 0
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

/// Reads the samples across an edge, for 8 lines.
#[inline(never)]
fn load<const BOTH: usize>(samples: &[u16], stride: usize, pass: Pass, line: &mut [Lanes; BOTH]) {
    if pass == Pass::Horizontal {
        for (values, row) in line.iter_mut().zip(samples.chunks(stride)) {
            copy(row, values);
        }
        return;
    }
    for (i, values) in line.as_flattened_mut().chunks_exact_mut(64).enumerate() {
        let mut rows = [0; 64];
        for (values, row) in rows.chunks_exact_mut(8).zip(samples.chunks(stride)) {
            copy(&row[8 * i..], values);
        }
        if let Some(values) = values.first_chunk_mut() {
            transpose(&rows, values);
        }
    }
}

#[inline(always)]
fn copy(samples: &[u16], values: &mut [i16]) {
    if let (Some(samples), Some(values)) =
        (samples.first_chunk::<LANES>(), values.first_chunk_mut())
    {
        *values = samples.map(|sample| sample as i16);
    }
}

/// The opposite of `load`. The first of the values belongs `skip` samples after the first sample.
#[inline(never)]
fn store(values: &[Lanes], samples: &mut [u16], stride: usize, pass: Pass, skip: usize) {
    if pass == Pass::Horizontal {
        for (values, row) in values.iter().zip(samples.chunks_mut(stride).skip(skip)) {
            copy_back(values, row);
        }
        return;
    }
    for (i, values) in values.as_flattened().chunks_exact(64).enumerate() {
        let mut rows = [0; 64];
        if let Some(values) = values.first_chunk() {
            transpose(values, &mut rows);
        }
        for (values, row) in rows.chunks_exact(8).zip(samples.chunks_mut(stride)) {
            copy_back(values, &mut row[skip + 8 * i..]);
        }
    }
}

#[inline(always)]
fn copy_back(values: &[i16], samples: &mut [u16]) {
    if let (Some(values), Some(samples)) =
        (values.first_chunk::<LANES>(), samples.first_chunk_mut())
    {
        *samples = values.map(|value| value as u16);
    }
}

/// Smooths 8 lines across an edge. The samples start with the first one that is read, `N` samples
/// before the edge. At most `CHANGED` of all `BOTH` samples of a line change, or four.
fn smooth_edge<const N: usize, const BOTH: usize, const CHANGED: usize>(
    samples: &mut [u16],
    stride: usize,
    pass: Pass,
    limits: &Limits,
) {
    let mut line = [[0; LANES]; BOTH];
    load(samples, stride, pass, &mut line);
    let mut areas = Areas::default();
    areas.find::<N, BOTH, CHANGED>(&line, limits);
    let Areas { is_smooth, is_flat, is_wide } = areas;
    if is_smooth == [0; LANES] {
        return;
    }
    let mut output = line;
    if is_flat != is_smooth {
        smooth_narrow::<N, BOTH>(&line, &is_smooth, limits, &mut output);
    }
    if is_flat != is_wide {
        smooth_flat::<BOTH, 3>(&line, &is_flat, &mut output);
    }
    if is_wide != [0; LANES] {
        smooth_flat::<BOTH, 7>(&line, &is_wide, &mut output);
        store(&output, samples, stride, pass, 0);
    } else {
        store(&output[N - 4..N + 4], samples, stride, pass, N - 4);
    }
}

/// How each line has to be smoothed. Every condition includes the one before it.
#[derive(Default)]
struct Areas {
    is_smooth: Lanes,
    /// Three samples on each side change.
    is_flat: Lanes,
    /// Seven samples on each side change.
    is_wide: Lanes,
}

// The compiler uses vector instructions for the functions below, because each of them is a loop
// over the lanes without branches. This does not work if they become a part of their caller.
impl Areas {
    #[inline(never)]
    fn find<const N: usize, const BOTH: usize, const CHANGED: usize>(
        &mut self,
        line: &[Lanes; BOTH],
        limits: &Limits,
    ) {
        let &Limits { inner, edge, flat, .. } = limits;
        for l in 0..LANES {
            // The samples before and after the edge, starting at the edge
            let p = |i: usize| line[N - 1 - i][l];
            let q = |i: usize| line[N + i][l];
            let step = |i: usize| {
                let (before, after) = (p(i + 1) - p(i), q(i + 1) - q(i));
                before.abs().max(after.abs())
            };
            let from_edge = |i: usize| (p(i) - p(0)).abs().max((q(i) - q(0)).abs());
            let largest_step = step(0).max(step(1)).max(step(2));
            let across = (p(0) - q(0)).abs() * 2 + (p(1) - q(1)).abs() / 2;
            let is_smooth = (largest_step <= inner) & (across <= edge);
            let distance = step(0).max(from_edge(2)).max(from_edge(3));
            let is_flat = (CHANGED >= 6) & is_smooth & (distance <= flat);
            let distance = (4..N).fold(0, |distance, i| from_edge(i).max(distance));
            let is_wide = (CHANGED >= 14) & is_flat & (distance <= flat);
            self.is_smooth[l] = -i16::from(is_smooth);
            self.is_flat[l] = -i16::from(is_flat);
            self.is_wide[l] = -i16::from(is_wide);
        }
    }
}

/// Changes the two closest samples on each side of the edge.
#[inline(never)]
fn smooth_narrow<const N: usize, const BOTH: usize>(
    line: &[Lanes; BOTH],
    is_used: &Lanes,
    &Limits { detail, half, .. }: &Limits,
    output: &mut [Lanes; BOTH],
) {
    let clamp = |value: i16| value.max(-half).min(half - 1);
    let limit = |value: i16| value.max(0).min(2 * half - 1);
    for l in 0..LANES {
        let [p1, p0, q0, q1] = [N - 2, N - 1, N, N + 1].map(|i| line[i][l]);
        let has_detail = -i16::from((p1 - p0).abs().max((q1 - q0).abs()) > detail);
        let difference = clamp(p1 - q1) & has_detail;
        let difference = clamp(difference + 3 * (q0 - p0));
        let change_q = clamp(difference + 4) >> 3;
        let change_p = clamp(difference + 3) >> 3;
        let outer = ((change_q + 1) >> 1) & !has_detail;
        let used = is_used[l];
        output[N - 2][l] = select(used, limit(p1 + outer), p1);
        output[N - 1][l] = select(used, limit(p0 + change_p), p0);
        output[N][l] = select(used, limit(q0 - change_q), q0);
        output[N + 1][l] = select(used, limit(q1 - outer), q1);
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
