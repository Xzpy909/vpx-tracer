//! Reading the coefficients of transforms.

use super::plan::Coefficient;
use crate::bool_reader::BoolReader;
use crate::vp9::block::TxSize;
use crate::vp9::probabilities::{CoefficientCounts, CoefficientProbabilities};
use crate::vp9::tables::{pareto::PARETO, scan};
use crate::vp9::transform::TxType;

/// The position of a coefficient, and those of two earlier ones which hint at its size. In
/// contrast to the specification, a position is the column times the height, plus the row, because
/// that is what the transforms need.
type Place = [u16; 3];

/// Which earlier coefficients to look at.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Both,
    Above,
    Left,
}

const fn places<const N: usize>(order: &[u16; N], log2: u32, direction: Direction) -> [Place; N] {
    let side = 1 << log2;
    let mut places = [[0; 3]; N];
    let mut i = 1;
    while i < N {
        let (row, column) = (order[i] >> log2, order[i] & (side - 1));
        let position = column * side + row;
        let above = position.wrapping_sub(1);
        let left = position.wrapping_sub(side);
        places[i] = if column == 0 || (row > 0 && matches!(direction, Direction::Above)) {
            [position, above, above]
        } else if row == 0 || matches!(direction, Direction::Left) {
            [position, left, left]
        } else {
            [position, above, left]
        };
        i += 1;
    }
    places
}

static DEFAULT_4X4: [Place; 16] = places(&scan::DEFAULT_4X4, 2, Direction::Both);
static COL_4X4: [Place; 16] = places(&scan::COL_4X4, 2, Direction::Above);
static ROW_4X4: [Place; 16] = places(&scan::ROW_4X4, 2, Direction::Left);
static DEFAULT_8X8: [Place; 64] = places(&scan::DEFAULT_8X8, 3, Direction::Both);
static COL_8X8: [Place; 64] = places(&scan::COL_8X8, 3, Direction::Above);
static ROW_8X8: [Place; 64] = places(&scan::ROW_8X8, 3, Direction::Left);
static DEFAULT_16X16: [Place; 256] = places(&scan::DEFAULT_16X16, 4, Direction::Both);
static COL_16X16: [Place; 256] = places(&scan::COL_16X16, 4, Direction::Above);
static ROW_16X16: [Place; 256] = places(&scan::ROW_16X16, 4, Direction::Left);
static DEFAULT_32X32: [Place; 1024] = places(&scan::DEFAULT_32X32, 5, Direction::Both);

fn order(size: TxSize, kind: TxType) -> &'static [Place] {
    match (size, kind) {
        (TxSize::T4x4, TxType::AdstVertical) => &ROW_4X4,
        (TxSize::T4x4, TxType::AdstHorizontal) => &COL_4X4,
        (TxSize::T4x4, _) => &DEFAULT_4X4,
        (TxSize::T8x8, TxType::AdstVertical) => &ROW_8X8,
        (TxSize::T8x8, TxType::AdstHorizontal) => &COL_8X8,
        (TxSize::T8x8, _) => &DEFAULT_8X8,
        (TxSize::T16x16, TxType::AdstVertical) => &ROW_16X16,
        (TxSize::T16x16, TxType::AdstHorizontal) => &COL_16X16,
        (TxSize::T16x16, _) => &DEFAULT_16X16,
        (TxSize::T32x32, _) => &DEFAULT_32X32,
    }
}

/// The bands of the coefficients in 4x4 transforms
const BANDS_4X4: [u8; 22] = bands([1, 2, 3, 4, 3, 9]);
/// The bands of the first coefficients in other transforms. All later ones are in the last band.
const BANDS: [u8; 22] = bands([1, 2, 3, 4, 11, 1]);

const fn bands(lengths: [usize; 6]) -> [u8; 22] {
    let mut bands = [0; 22];
    let (mut i, mut band, mut end) = (0, 0, lengths[0]);
    while i < 22 {
        if i == end {
            band += 1;
            end += lengths[band];
        }
        bands[i] = band as u8;
        i += 1;
    }
    bands
}

/// The probabilities for the sizes of larger coefficients, by the one that a coefficient is one.
static LARGER: [[u8; 8]; 256] = {
    let mut table = [[128; 8]; 256];
    let mut i = 1;
    while i < 256 {
        let row = (i - 1) / 2;
        let mut k = 0;
        while k < 8 {
            let value = PARETO[row][k] as u16;
            let next = PARETO[if row < 127 { row + 1 } else { row }][k] as u16;
            table[i][k] = if i % 2 == 1 { value as u8 } else { ((value + next) >> 1) as u8 };
            k += 1;
        }
        i += 1;
    }
    table
};

/// For each position in a transform, roughly the logarithm of the coefficient. This can have old
/// values where nothing was read yet.
pub(super) type Sizes = [u8; 1024];

/// What is the same for all transforms of a kind in a plane.
#[derive(Clone, Copy)]
pub(super) struct Settings<'a> {
    pub size: TxSize,
    pub kind: TxType,
    /// The step sizes for the first coefficient and for the others.
    pub steps: [i32; 2],
    pub bit_depth: u8,
    pub probabilities: &'a CoefficientProbabilities,
}

/// Which coefficients a transform has.
pub(super) struct Found {
    /// How many are not zero.
    pub count: u16,
    /// All others have a larger column or row.
    pub columns: u8,
    pub rows: u8,
    /// Whether anything was stored. There can also be only zeros.
    pub has_any: bool,
}

/// Reads the coefficients of a transform, and adds them to a list. `context` is how many of the
/// blocks above and to the left have any.
pub(super) fn read(
    reader: &mut BoolReader,
    settings: &Settings,
    counts: &mut CoefficientCounts,
    mut context: usize,
    sizes: &mut Sizes,
    output: &mut Vec<Coefficient>,
) -> Found {
    let &Settings { size, kind, bit_depth, probabilities, steps } = settings;
    let order = order(size, kind);
    let bands = if size == TxSize::T4x4 { &BANDS_4X4 } else { &BANDS };
    let shift = u32::from(size == TxSize::T32x32);
    let start = output.len();
    // The compiler can keep a copy in registers.
    let mut r = reader.clone();
    let mut step = steps[0];
    let mut positions = 0;
    let mut can_end = true;
    let mut index = 0;
    while index < order.len() {
        let [position, a, b] = order[index];
        if index > 0 {
            let sum = sizes[usize::from(a & 1023)] + sizes[usize::from(b & 1023)];
            context = usize::from((1 + sum) >> 1);
        }
        let band = usize::from(bands[index.min(bands.len() - 1)]);
        let probabilities = &probabilities[band][context];
        let counts = &mut counts[band][context];
        if can_end {
            let has_more = r.read(probabilities[0]);
            counts[usize::from(has_more)] += 1;
            if !has_more {
                break;
            }
        }
        index += 1;
        can_end = r.read(probabilities[1]);
        if can_end {
            let (value, size) = if r.read(probabilities[2]) {
                counts[4] += 1;
                read_larger(&mut r, &LARGER[usize::from(probabilities[2])], bit_depth)
            } else {
                counts[3] += 1;
                (1, 1)
            };
            sizes[usize::from(position & 1023)] = size;
            let value = r.read_sign((value.wrapping_mul(step) as u32 >> shift) as i32);
            // Correct files have no values that need more bits.
            let value = if bit_depth == 8 { i32::from(value as i16) } else { value };
            positions |= position;
            output.push(Coefficient::new(usize::from(position), value));
        } else {
            counts[2] += 1;
            sizes[usize::from(position & 1023)] = 0;
        }
        step = steps[1];
    }
    *reader = r;
    let log2 = size.log2();
    Found {
        count: (output.len() - start) as u16,
        // The next power of two after the largest one
        columns: (positions >> log2) as u8 + 1,
        rows: (positions & ((1 << log2) - 1)) as u8 + 1,
        has_any: index > 0,
    }
}

/// Reads a coefficient that is larger than one. Returns it, and a number for how large it is.
#[inline]
fn read_larger(r: &mut BoolReader, probabilities: &[u8; 8], bit_depth: u8) -> (i32, u8) {
    let mut extra = |first: i32, probabilities: &[u8]| {
        first + probabilities.iter().fold(0, |value, &p| value << 1 | i32::from(r.read(p)))
    };
    let mut choose = |index: usize| extra(0, &probabilities[index..=index]) != 0;
    if !choose(0) {
        if !choose(1) {
            return (2, 2);
        }
        return (3 + i32::from(choose(2)), 3);
    }
    if !choose(3) {
        return match choose(4) {
            false => (extra(5, &[159]), 4),
            true => (extra(7, &[165, 145]), 4),
        };
    }
    let value = match (choose(5), ()) {
        (false, ()) => match choose(6) {
            false => extra(11, &[173, 148, 140]),
            true => extra(19, &[176, 155, 140, 135]),
        },
        (true, ()) => match choose(7) {
            false => extra(35, &[180, 157, 141, 134, 130]),
            true => {
                const BITS: [u8; 18] = [
                    255, 255, 255, 255, 254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133,
                    130, 129,
                ];
                extra(67, &BITS[usize::from(12 - bit_depth)..])
            }
        },
    };
    (value, 5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbors_come_earlier() {
        for size in [TxSize::T4x4, TxSize::T8x8, TxSize::T16x16, TxSize::T32x32] {
            for kind in [TxType::Dct, TxType::AdstVertical, TxType::AdstHorizontal] {
                let order = order(size, kind);
                let mut is_known = vec![false; order.len()];
                for (i, places) in order.iter().enumerate() {
                    let [position, a, b] = places.map(usize::from);
                    assert!(i == 0 || is_known[a] && is_known[b]);
                    is_known[position] = true;
                }
                assert!(is_known.iter().all(|&known| known));
            }
        }
    }
}
