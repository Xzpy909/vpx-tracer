//! Prediction from other frames: fetching samples and interpolating between them.

use crate::vp9::block::Mv;
use crate::vp9::header::FrameSize;
use crate::vp9::picture::Picture;
use crate::vp9::tables::filters::SUBPEL_FILTERS;

/// The largest width and height of a block.
pub(crate) const MAX_SIZE: usize = 64;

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

    /// Gives samples of a rectangle and the distance between its rows. This needs a copy if the
    /// rows are not all in one band, and behind the edges of the plane, where its outermost samples
    /// are repeated.
    pub fn fetch(
        &self,
        (row, rows): (isize, usize),
        (column, columns): (isize, usize),
        buffer: &'a mut [u16],
    ) -> (&'a [u16], usize) {
        let last_row = self.height as isize - 1;
        let is_inside = row >= 0 && row + rows as isize - 1 <= last_row;
        let has_columns = column >= 0 && column as usize + columns <= self.width;
        let clamp = |row: isize| row.clamp(0, last_row) as usize;
        let band_of = |row: usize| self.picture.band_of(row, self.shift_y);
        let mut band = band_of(clamp(row));
        let mut samples = &self.picture.band(band)[self.plane];
        if is_inside && has_columns && band_of(clamp(row + rows as isize - 1)) == band {
            return (samples.tail(row as usize, column as usize), samples.stride());
        }
        let last = self.width as isize - 1;
        // How many samples lie before, in and behind the plane
        let before = (-column).clamp(0, columns as isize) as usize;
        let behind = (column + columns as isize - 1 - last).clamp(0, columns as isize) as usize;
        for (i, output) in buffer.chunks_exact_mut(columns).take(rows).enumerate() {
            let row = clamp(row + i as isize);
            if band_of(row) != band {
                band = band_of(row);
                samples = &self.picture.band(band)[self.plane];
            }
            if has_columns {
                let start = column as usize;
                output.copy_from_slice(samples.row(row, start..start + columns));
                continue;
            }
            let row = samples.row(row, 0..self.width);
            output[..before].fill(row[0]);
            if before + behind < columns {
                let start = (column + before as isize) as usize;
                let count = columns - before - behind;
                output[before..before + count].copy_from_slice(&row[start..start + count]);
            }
            output[columns - behind..].fill(row[last as usize]);
        }
        (buffer, columns)
    }
}

/// Space for intermediate results
pub(crate) struct Buffers {
    fetched: Vec<u16>,
    filtered: Vec<u16>,
}

impl Default for Buffers {
    fn default() -> Self {
        // Scaled blocks need up to twice as many samples in each direction.
        let side = 2 * MAX_SIZE + 9;
        Buffers { fetched: vec![0; side * side], filtered: vec![0; side * MAX_SIZE] }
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
pub(crate) fn predict(
    source: &Source,
    motion: &Motion,
    bit_depth: u8,
    buffers: &mut Buffers,
    output: &mut [u16],
    stride: usize,
) {
    let (width, height) = (motion.width, motion.height);
    let x = Position::new(motion.column, motion.mv.1, motion.shifts.0, motion.scale.x);
    let y = Position::new(motion.row, motion.mv.0, motion.shifts.1, motion.scale.y);
    let filters = &SUBPEL_FILTERS[usize::from(motion.filter)];
    let (columns, rows) = (x.range(width), y.range(height));
    let (input, input_stride) = source.fetch(rows, columns, &mut buffers.fetched);
    let max = (1 << bit_depth) - 1;
    let round = |sum: i32| to_i16((sum + 64) >> 7).clamp(0, max) as u16;
    let phase = |position: i32| (position & 15) as usize;

    if (x.step, y.step) != (16, 16) {
        let filtered = &mut buffers.filtered[..rows.1 * width];
        for (input, output) in input.chunks(input_stride).zip(filtered.chunks_exact_mut(width)) {
            for (i, value) in output.iter_mut().enumerate() {
                let position = x.offset() + i as i32 * x.step;
                let samples = &input[(position >> 4) as usize..][..8];
                let products = samples
                    .iter()
                    .zip(&filters[phase(position)])
                    .map(|(&sample, &tap)| i32::from(sample) * i32::from(tap));
                *value = round(products.sum());
            }
        }
        for (i, output) in output.chunks_mut(stride).take(height).enumerate() {
            let position = y.offset() + i as i32 * y.step;
            let input = &filtered[(position >> 4) as usize * width..];
            let taps = Taps::new(&filters[phase(position)]);
            taps.filter(input, (width, width), output, stride, (width, 1), round);
        }
        return;
    }

    let taps_x = Taps::new(&filters[phase(x.start)]);
    let taps_y = Taps::new(&filters[phase(y.start)]);
    let size = (width, height);
    match (phase(x.start), phase(y.start)) {
        (0, 0) => {
            let input = input[3 * input_stride..].chunks(input_stride);
            for (input, output) in input.zip(output.chunks_mut(stride)).take(height) {
                output[..width].copy_from_slice(&input[3..3 + width]);
            }
        }
        (0, _) => {
            let distances = (input_stride, input_stride);
            taps_y.filter(&input[3..], distances, output, stride, size, round);
        }
        (_, 0) => {
            let input = &input[3 * input_stride..];
            taps_x.filter(input, (1, input_stride), output, stride, size, round);
        }
        _ => {
            // Shorter filters do not need all rows.
            let skipped = taps_y.first;
            let rows = height + taps_y.count - 1;
            let filtered = &mut buffers.filtered[skipped * width..(skipped + rows) * width];
            let input = &input[skipped * input_stride..];
            taps_x.filter(input, (1, input_stride), filtered, width, (width, rows), round);
            taps_y.filter(&buffers.filtered, (width, width), output, stride, size, round);
        }
    }
}

/// Limits a number to 16 bits. Vector instructions do this in one step, so it is a good start for
/// other limits.
#[inline(always)]
fn to_i16(value: i32) -> i16 {
    value.clamp(-(1 << 15), (1 << 15) - 1) as i16
}

/// Mixes a second prediction with the first one, half and half.
pub(crate) fn mix(second: &[u16], output: &mut [u16], stride: usize, width: usize) {
    for (second, output) in second.chunks_exact(width).zip(output.chunks_mut(stride)) {
        for (output, &second) in output[..width].iter_mut().zip(second) {
            *output = (*output + second + 1) >> 1;
        }
    }
}

/// How many samples are filtered side by side.
const LANES: usize = 8;

/// The factors of a filter.
struct Taps {
    /// Copies of each factor. Reading them from memory with the samples lets the compiler use the
    /// instructions for products of 16-bit numbers, which are much faster than those for 32 bits.
    values: [[i16; LANES]; 8],
    /// Which factors are not zero.
    first: usize,
    count: usize,
}

impl Taps {
    #[inline]
    fn new(taps: &[i16; 8]) -> Self {
        let count = match taps {
            [0, 0, 0, _, _, 0, 0, 0] => 2,
            [0, 0, _, _, _, _, 0, 0] => 4,
            [0, _, _, _, _, _, _, 0] => 6,
            _ => 8,
        };
        Taps { values: taps.map(|tap| [tap; LANES]), first: 4 - count / 2, count }
    }

    /// Computes a weighted sum of 8 values for each output. The distances are those between the
    /// 8 values, and between the rows of the input.
    #[inline(always)]
    fn filter(
        &self,
        input: &[u16],
        distances: (usize, usize),
        output: &mut [u16],
        stride: usize,
        size: (usize, usize),
        round: impl Fn(i32) -> u16 + Copy,
    ) {
        match self.count {
            2 => self.filter_with::<2>(input, distances, output, stride, size, round),
            4 => self.filter_with::<4>(input, distances, output, stride, size, round),
            6 => self.filter_with::<6>(input, distances, output, stride, size, round),
            _ => self.filter_with::<8>(input, distances, output, stride, size, round),
        }
    }

    #[inline(never)]
    fn filter_with<const N: usize>(
        &self,
        input: &[u16],
        distances: (usize, usize),
        output: &mut [u16],
        stride: usize,
        size: (usize, usize),
        round: impl Fn(i32) -> u16 + Copy,
    ) {
        let input = &input[self.first * distances.0..];
        let taps = self.values[self.first..].first_chunk::<N>().expect("there are 8 factors");
        match size.0 {
            4 => filter_blocks::<N, 4>(input, distances, taps, output, stride, size, round),
            _ => filter_blocks::<N, LANES>(input, distances, taps, output, stride, size, round),
        }
    }
}

/// Filters `L` samples at a time, with `N` factors.
#[inline(always)]
fn filter_blocks<const N: usize, const L: usize>(
    input: &[u16],
    (distance, input_stride): (usize, usize),
    taps: &[[i16; LANES]; N],
    output: &mut [u16],
    stride: usize,
    (width, height): (usize, usize),
    round: impl Fn(i32) -> u16,
) {
    for (y, output) in output.chunks_mut(stride).take(height).enumerate() {
        let input = &input[y * input_stride..];
        let parts: [&[u16]; N] = std::array::from_fn(|k| &input[k * distance..][..width]);
        for (x, output) in output[..width].chunks_exact_mut(L).enumerate() {
            let start = x * L;
            let samples: [&[u16]; N] = std::array::from_fn(|k| &parts[k][start..start + L]);
            for i in 0..L {
                let products =
                    (0..N).map(|k| i32::from(samples[k][i] as i16) * i32::from(taps[k][i]));
                output[i] = round(products.sum());
            }
        }
    }
}
