//! Prediction from other frames: fetching samples and interpolating between them.

use crate::vp9::block::Mv;
use crate::vp9::grid::Grid;
use crate::vp9::header::FrameSize;
use crate::vp9::picture::Picture;
use crate::vp9::sample::Sample;
use crate::vp9::tables::filters::SUBPEL_FILTERS;

/// The largest width and height of a block.
pub(crate) const MAX_SIZE: usize = 64;

/// How many lines a block needs at most. Scaled ones need up to twice as many samples in each
/// direction.
const MAX_LINES: usize = 2 * MAX_SIZE + 9;

/// How much larger a reference frame is than the current one, in units of 1/16384.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scale {
    x: u32,
    y: u32,
}

impl Scale {
    pub const NONE: Scale = Scale { x: 1 << 14, y: 1 << 14 };

    /// Works out the scale from the sizes of the frames. A reference frame can be up to twice as
    /// large as the current one in each direction, or 16 times smaller.
    pub fn new(size: &FrameSize, reference: &FrameSize) -> Option<Self> {
        let scale = |size: usize, reference: usize| {
            let is_allowed = 2 * size >= reference && size <= 16 * reference;
            is_allowed.then(|| ((reference << 14) / size) as u32)
        };
        Some(Scale {
            x: scale(size.width, reference.width)?,
            y: scale(size.height, reference.height)?,
        })
    }
}

/// Where a block comes from in one direction, in units of 1/16 sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Position {
    start: i32,
    /// The distance between two samples.
    step: i32,
}

impl Position {
    /// `position` is the place of the block in a plane that is `1 << shift` times smaller than
    /// luma. The vector is in units of 1/16 sample of that plane.
    fn new(position: usize, mv: i32, shift: usize, scale: u32) -> Self {
        let scaled = |value: i64| (value * i64::from(scale)) >> 14;
        let position = position as i64;
        // For the color planes too, the part behind the point is that of the luma position.
        let fraction = scaled((position << shift) * 16) & 15;
        let start = scaled(position) * 16 + scaled(mv.into()) + fraction;
        Position { start: start as i32, step: scaled(16) as i32 }
    }

    /// The first sample, and how many are needed for a block with this many samples.
    fn range(self, count: usize) -> (isize, usize) {
        let first = (self.start >> 4) as isize - 3;
        let length = (((count as i32 - 1) * self.step + 15) >> 4) + 8;
        (first, length as usize)
    }

    /// The first position within the samples that `range` describes.
    fn offset(self) -> i32 {
        self.start & 15
    }
}

/// A plane of a reference frame.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    picture: &'a Picture,
    plane: usize,
    shift_y: usize,
    width: usize,
    height: usize,
}

impl<'a> Source<'a> {
    pub fn new(picture: &'a Picture, plane: usize) -> Self {
        let shifts = picture.shifts(plane);
        let (width, height) = picture.size.plane(shifts);
        Source { picture, plane, shift_y: shifts.1, width, height }
    }

    /// Gives the lines of a rectangle. Behind the edges of the plane, its outermost samples are
    /// repeated. Only this needs copies, which go to `buffer`.
    fn lines<'b, S: Sample>(
        &self,
        first_row: isize,
        (column, columns): (isize, usize),
        mut buffer: &'b mut [S],
        lines: &mut [&'b [S]],
    ) where
        'a: 'b,
    {
        let last_row = self.height as isize - 1;
        let is_inside = column >= 0 && column as usize + columns <= self.width;
        let last = self.width as isize - 1;
        // How many samples lie before and behind the plane
        let before = (-column).clamp(0, columns as isize) as usize;
        let behind = (column + columns as isize - 1 - last).clamp(0, columns as isize) as usize;
        let mut band = usize::MAX;
        let mut samples: &'a [Grid<S>] = &[];
        for (line, row) in lines.iter_mut().zip(first_row..) {
            let row = row.clamp(0, last_row) as usize;
            // The lines can belong to several bands.
            let new_band = self.picture.band_of(row, self.shift_y);
            if new_band != band {
                band = new_band;
                samples = self.picture.band(band);
            }
            let samples = &samples[self.plane];
            if is_inside {
                let start = column as usize;
                *line = samples.row(row, start..start + columns);
                continue;
            }
            let (copy, rest) = buffer.split_at_mut(columns);
            buffer = rest;
            let row = samples.row(row, 0..self.width);
            copy[..before].fill(row[0]);
            if before + behind < columns {
                let start = (column + before as isize) as usize;
                let count = columns - before - behind;
                copy[before..before + count].copy_from_slice(&row[start..start + count]);
            }
            copy[columns - behind..].fill(row[last as usize]);
            *line = copy;
        }
        // The samples are often not in the cache. A short loop that only reads some of each line lets
        // the processor fetch many of them at once, instead of one after the other.
        let mut touched = 0;
        for line in lines.iter() {
            if let [first, .., last] = line {
                touched ^= first.get() ^ line[line.len() / 2].get() ^ last.get();
            }
        }
        std::hint::black_box(touched);
    }
}

/// Space for intermediate results
pub(crate) struct Buffers<S> {
    fetched: Vec<S>,
    filtered: Vec<S>,
}

impl<S: Sample> Default for Buffers<S> {
    fn default() -> Self {
        Buffers {
            fetched: vec![S::default(); MAX_LINES * MAX_LINES],
            filtered: vec![S::default(); MAX_LINES * MAX_SIZE],
        }
    }
}

/// Which block to predict, and from where.
#[derive(Clone, Copy)]
pub(crate) struct Motion {
    /// The position in the plane, in samples.
    pub row: usize,
    pub column: usize,
    pub width: usize,
    pub height: usize,
    /// The vertical and horizontal motion, in units of 1/16 sample of the plane.
    pub mv: (i32, i32),
    /// How much smaller the plane is than luma, as powers of two.
    pub shifts: (usize, usize),
    pub scale: Scale,
    /// The number of the filter.
    pub filter: u8,
}

/// The motion in a plane, without going far beyond the edges of the frame. `start` and `end` are
/// the distances from the block to the edges in luma samples, and `length` is the size of the block
/// in luma samples.
pub(crate) fn plane_mv(mv: Mv, block: Placement, (shift_x, shift_y): (usize, usize)) -> (i32, i32) {
    let limit = |mv: i16, position: usize, length: usize, end: usize, shift: usize| {
        let (position, length, end) = (position as i32, length as i32, end as i32);
        let before = (4 + (length >> shift)) * 16;
        let first = (-(position * 16) >> shift) - before;
        let last = (((end - length - position) * 16) >> shift) + before - 16;
        ((2 * i32::from(mv)) >> shift).max(first).min(last)
    };
    (
        limit(mv.row, block.row, block.height, block.frame.rows * 8, shift_y),
        limit(mv.column, block.column, block.width, block.frame.columns * 8, shift_x),
    )
}

/// Where a block is in the frame, in luma samples.
#[derive(Clone, Copy)]
pub(crate) struct Placement<'a> {
    pub row: usize,
    pub column: usize,
    pub width: usize,
    pub height: usize,
    pub frame: &'a FrameSize,
}

/// Predicts a block from a plane of another frame.
pub(crate) fn predict<S: Sample>(
    source: &Source,
    motion: &Motion,
    bit_depth: u8,
    buffers: &mut Buffers<S>,
    output: &mut [S],
    stride: usize,
) {
    if motion.scale != Scale::NONE {
        return predict_scaled(source, motion, bit_depth, buffers, output, stride);
    }
    // Making a list for many lines would take longer than predicting a small block.
    match motion.height {
        4 => predict_with::<S, 11>(source, motion, bit_depth, buffers, output, stride),
        8 => predict_with::<S, 15>(source, motion, bit_depth, buffers, output, stride),
        16 => predict_with::<S, 23>(source, motion, bit_depth, buffers, output, stride),
        32 => predict_with::<S, 39>(source, motion, bit_depth, buffers, output, stride),
        _ => predict_with::<S, 71>(source, motion, bit_depth, buffers, output, stride),
    }
}

/// Predicts a block from a frame of the same size. `LINES` is the height of the block, plus 7.
fn predict_with<S: Sample, const LINES: usize>(
    source: &Source,
    motion: &Motion,
    bit_depth: u8,
    Buffers { fetched, filtered }: &mut Buffers<S>,
    output: &mut [S],
    stride: usize,
) {
    let (width, height) = (motion.width, motion.height);
    let x = Position::new(motion.column, motion.mv.1, motion.shifts.0, motion.scale.x);
    let y = Position::new(motion.row, motion.mv.0, motion.shifts.1, motion.scale.y);
    let (phase_x, phase_y) = (x.offset() as usize, y.offset() as usize);
    let filters = &SUBPEL_FILTERS[usize::from(motion.filter)];
    let filter_x = Filter { taps: &filters[phase_x], bit_depth };
    let filter_y = Filter { taps: &filters[phase_y], bit_depth };
    // Without a filter, only the samples of the block itself are needed.
    let range = |position: Position, phase: usize, length: usize| match phase {
        0 => (position.range(length).0 + 3, length),
        _ => (position.range(length).0, length + 7),
    };
    let (columns, rows) = (range(x, phase_x, width), range(y, phase_y, height));
    let mut lines: [&[S]; LINES] = [&[]; LINES];
    source.lines(rows.0, columns, fetched, &mut lines[..rows.1]);
    match (phase_x, phase_y) {
        (0, 0) => {
            for (input, output) in lines[..height].iter().zip(output.chunks_mut(stride)) {
                output[..width].copy_from_slice(input);
            }
        }
        (0, _) => filter_y.apply::<false, S>(&lines, output, stride, (width, height)),
        (_, 0) => filter_x.apply::<true, S>(&lines, output, stride, (width, height)),
        _ => {
            filter_x.apply::<true, S>(&lines, filtered, width, (width, rows.1));
            for (line, filtered) in lines.iter_mut().zip(filtered.chunks_exact(width)) {
                *line = filtered;
            }
            filter_y.apply::<false, S>(&lines, output, stride, (width, height));
        }
    }
}

/// Predicts a block from a frame of another size.
fn predict_scaled<S: Sample>(
    source: &Source,
    motion: &Motion,
    bit_depth: u8,
    Buffers { fetched, filtered }: &mut Buffers<S>,
    output: &mut [S],
    stride: usize,
) {
    let (width, height) = (motion.width, motion.height);
    let x = Position::new(motion.column, motion.mv.1, motion.shifts.0, motion.scale.x);
    let y = Position::new(motion.row, motion.mv.0, motion.shifts.1, motion.scale.y);
    let filters = &SUBPEL_FILTERS[usize::from(motion.filter)];
    let (columns, rows) = (x.range(width), y.range(height));
    let phase = |position: i32| (position & 15) as usize;
    let max = (1 << bit_depth) - 1;
    let mut lines: [&[S]; MAX_LINES] = [&[]; MAX_LINES];
    source.lines(rows.0, columns, fetched, &mut lines[..rows.1]);
    for (input, output) in lines[..rows.1].iter().zip(filtered.chunks_exact_mut(width)) {
        for (i, value) in output.iter_mut().enumerate() {
            let position = x.offset() + i as i32 * x.step;
            let samples = &input[(position >> 4) as usize..][..8];
            let taps = &filters[phase(position)];
            let products =
                samples.iter().zip(taps).map(|(&a, &b)| i32::from(a.get()) * i32::from(b));
            *value = S::new(round(products.sum(), max));
        }
    }
    for (line, filtered) in lines.iter_mut().zip(filtered.chunks_exact(width)) {
        *line = filtered;
    }
    for (i, output) in output.chunks_mut(stride).take(height).enumerate() {
        let position = y.offset() + i as i32 * y.step;
        let input = &lines[(position >> 4) as usize..];
        let filter = Filter { taps: &filters[phase(position)], bit_depth };
        filter.apply::<false, S>(input, output, stride, (width, 1));
    }
}

/// Divides a sum of products by 128, and limits it to the values of samples.
#[inline(always)]
fn round(sum: i32, max: i16) -> u16 {
    // Vector instructions limit numbers to 16 bits in one step, so this is a good start.
    let value = ((sum + 64) >> 7).clamp(-(1 << 15), (1 << 15) - 1) as i16;
    value.clamp(0, max) as u16
}

/// Mixes a second prediction with the first one, half and half.
pub(crate) fn mix<S: Sample>(second: &[S], output: &mut [S], stride: usize, width: usize) {
    for (second, output) in second.chunks_exact(width).zip(output.chunks_mut(stride)) {
        for (output, &second) in output[..width].iter_mut().zip(second) {
            // There is a vector instruction for exactly this.
            *output = S::new((output.get() + second.get() + 1) >> 1);
        }
    }
}

/// How many samples are filtered side by side.
const LANES: usize = 8;

/// A filter that computes a weighted sum of 8 samples for each output.
struct Filter<'a> {
    taps: &'a [i16; 8],
    bit_depth: u8,
}

impl Filter<'_> {
    /// Filters the lines horizontally (`ACROSS`), or vertically. The samples for an output start
    /// at its own place in the lines, and go on to the right or downwards.
    fn apply<const ACROSS: bool, S: Sample>(
        &self,
        lines: &[&[S]],
        output: &mut [S],
        stride: usize,
        (width, height): (usize, usize),
    ) {
        match width {
            4 => self.apply_width::<ACROSS, S, 4, 4>(lines, output, stride, height),
            8 => self.apply_width::<ACROSS, S, 8, LANES>(lines, output, stride, height),
            16 => self.apply_width::<ACROSS, S, 16, LANES>(lines, output, stride, height),
            32 => self.apply_width::<ACROSS, S, 32, LANES>(lines, output, stride, height),
            _ => self.apply_width::<ACROSS, S, 64, LANES>(lines, output, stride, height),
        }
    }

    /// Filters `L` samples at a time of blocks with the width `W`. With both known, the compiler
    /// uses vector instructions.
    fn apply_width<const ACROSS: bool, S: Sample, const W: usize, const L: usize>(
        &self,
        lines: &[&[S]],
        output: &mut [S],
        stride: usize,
        height: usize,
    ) {
        match (S::IS_BYTE, self.taps) {
            // The bilinear filter
            (true, [0, 0, 0, a, b, 0, 0, 0]) => {
                filter_bytes::<ACROSS, S, 2, W>(lines, 3, &[*a, *b], output, stride, height)
            }
            (true, taps) => filter_bytes::<ACROSS, S, 8, W>(lines, 0, taps, output, stride, height),
            _ => self.filter_deep::<ACROSS, S, W, L>(lines, output, stride, height),
        }
    }

    /// Filters samples with more than 8 bits.
    #[inline(never)]
    fn filter_deep<const ACROSS: bool, S: Sample, const W: usize, const L: usize>(
        &self,
        lines: &[&[S]],
        output: &mut [S],
        stride: usize,
        height: usize,
    ) {
        // Reading copies of the factors from memory with the samples lets the compiler use the
        // instructions for products of 16-bit numbers, which are much faster than those for 32
        // bits.
        let taps = self.taps.map(|tap| [tap; L]);
        let max = (1 << self.bit_depth) - 1;
        for (y, output) in output.chunks_mut(stride).take(height).enumerate() {
            let parts = parts::<ACROSS, S, 8, W>(&lines[y..], 0);
            for (i, output) in output[..W].chunks_exact_mut(L).enumerate() {
                for l in 0..L {
                    let product = |k: usize| {
                        i32::from(parts[k][i * L + l].get() as i16) * i32::from(taps[k][l])
                    };
                    output[l] = S::new(round((0..8).map(product).sum(), max));
                }
            }
        }
    }
}

/// The samples for each factor of a filter, for one line.
#[inline(always)]
fn parts<'a, const ACROSS: bool, S: Sample, const N: usize, const W: usize>(
    lines: &[&'a [S]],
    first: usize,
) -> [&'a [S; W]; N] {
    std::array::from_fn(|k| {
        let (line, start) = if ACROSS { (0, first + k) } else { (first + k, 0) };
        lines[line][start..].first_chunk().expect("there are enough samples")
    })
}

/// Filters samples with 8 bits, with `N` factors from the one with the number `first` on. This
/// needs no numbers with more than 16 bits, although the sums do not fit into signed ones.
#[inline(never)]
fn filter_bytes<const ACROSS: bool, S: Sample, const N: usize, const W: usize>(
    lines: &[&[S]],
    first: usize,
    taps: &[i16; N],
    output: &mut [S],
    stride: usize,
    height: usize,
) {
    // This keeps the sums positive. The negative factors of a filter add up to -64 at most, and
    // the positive ones to 192, so there is no overflow.
    const OFFSET: u16 = 128;
    let taps = taps.map(|tap| tap as u16);
    for (y, output) in output.chunks_mut(stride).take(height).enumerate() {
        let parts = parts::<ACROSS, S, N, W>(&lines[y..], first);
        let mut results = [S::default(); W];
        for x in 0..W {
            let mut sum = (OFFSET << 7) + 64;
            for k in 0..N {
                sum = sum.wrapping_add(parts[k][x].get().wrapping_mul(taps[k]));
            }
            results[x] = S::new(((sum >> 7).saturating_sub(OFFSET) as i16).min(255) as u16);
        }
        output[..W].copy_from_slice(&results);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_fit_into_16_bits() {
        for taps in SUBPEL_FILTERS.iter().flatten() {
            let sum = |sign: i32| taps.iter().map(|&tap| (sign * i32::from(tap)).max(0)).sum();
            let (positive, negative): (i32, i32) = (sum(1), sum(-1));
            assert!(positive * 255 + 64 + (128 << 7) < 1 << 16);
            assert!(negative * 255 <= 128 << 7);
        }
    }
}
