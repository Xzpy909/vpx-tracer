//! The coefficients of the difference between the prediction and the frame.

use super::header::Steps;
use super::tables::{CoefficientProbabilities, TOKENS};
use super::transform::{add_dc, add_inverse_dct, inverse_wht, Block};
use crate::bool_reader::BoolReader;

/// Whether the blocks at the side of a macroblock have coefficients, which tells how likely the
/// ones next to them have some.
#[derive(Clone, Copy, Debug, Default)]
pub struct Neighbours {
    luma: [bool; 4],
    chroma: [[bool; 2]; 2],
    luma_dc: bool,
}

impl Neighbours {
    /// Notes a macroblock without coefficients.
    pub fn clear(&mut self, has_luma_dc: bool) {
        // Only macroblocks that have this kind of block change its state.
        *self = Neighbours { luma_dc: self.luma_dc && !has_luma_dc, ..Default::default() };
    }
}

/// Reads the size of a coefficient that is larger than one.
fn read_large_value(bits: &mut BoolReader, p: &[u8; 11]) -> i32 {
    if !bits.read(p[3]) {
        return if !bits.read(p[4]) { 2 } else { 3 + i32::from(bits.read(p[5])) };
    }
    if !bits.read(p[6]) {
        return if !bits.read(p[7]) {
            5 + i32::from(bits.read(159))
        } else {
            7 + 2 * i32::from(bits.read(165)) + i32::from(bits.read(145))
        };
    }
    let high = bits.read(p[8]);
    let low = bits.read(p[9 + usize::from(high)]);
    let (first, extra_bits) = TOKENS[7 + 2 * usize::from(high) + usize::from(low)];
    let extra = extra_bits.iter().fold(0, |value, &p| value << 1 | i32::from(bits.read(p)));
    first + extra
}

/// The order of the coefficients in the data.
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
/// Which probabilities the coefficient at each place in that order uses.
const BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

/// Reads the coefficients of a block from number `first` on.
///
/// Returns the number after the last one in the data, or `first` when there are none.
fn read_coefficients(
    bits: &mut BoolReader,
    bands: &[[[u8; 11]; 3]; 8],
    neighbours_with_coefficients: usize,
    steps: [i32; 2],
    first: usize,
    block: &mut Block,
) -> usize {
    // A copy can stay in registers, which makes this much faster.
    let mut local = bits.clone();
    let end = read_all(&mut local, bands, neighbours_with_coefficients, steps, first, block);
    *bits = local;
    end
}

#[inline(always)]
fn read_all(
    bits: &mut BoolReader,
    bands: &[[[u8; 11]; 3]; 8],
    neighbours_with_coefficients: usize,
    steps: [i32; 2],
    first: usize,
    block: &mut Block,
) -> usize {
    let mut context = neighbours_with_coefficients;
    let mut at = first;
    while at < 16 {
        let mut p = &bands[BANDS[at]][context];
        if !bits.read(p[0]) {
            return at;
        }
        while !bits.read(p[1]) {
            at += 1;
            if at == 16 {
                return 16;
            }
            p = &bands[BANDS[at]][0];
        }
        let value = if bits.read(p[2]) {
            context = 2;
            read_large_value(bits, p)
        } else {
            context = 1;
            1
        };
        let value = bits.read_sign(value);
        block[ZIGZAG[at]] = (value * steps[usize::from(at > 0)]) as i16;
        at += 1;
    }
    16
}

/// The coefficients of a block and which of them can be other than zero.
#[derive(Clone, Copy, Default)]
pub struct Residual {
    coefficients: Block,
    /// Whether any but the first one may be set.
    has_ac: bool,
}

impl Residual {
    /// Adds the difference to the 4x4 pixels at the start of `pixels`.
    pub fn add_to(&self, pixels: &mut [u16], stride: usize) {
        if self.has_ac {
            add_inverse_dct(&self.coefficients, pixels, stride);
        } else if self.coefficients[0] != 0 {
            add_dc(self.coefficients[0], pixels, stride);
        }
    }
}

/// The residuals of a macroblock: 16 blocks of luma, then 4 for each chroma channel.
pub type Residuals = [Residual; 24];

/// Reads the residuals of a macroblock. Gives `None` if no block has any coefficients.
pub fn read_residuals(
    bits: &mut BoolReader,
    probabilities: &CoefficientProbabilities,
    steps: &Steps,
    has_luma_dc: bool,
    top: &mut Neighbours,
    left: &mut Neighbours,
) -> Option<Residuals> {
    let mut residuals = [Residual::default(); 24];
    let (luma, chroma) = residuals.split_at_mut(16);
    let mut has_any = false;
    let (first, luma_type) = if has_luma_dc {
        // The first coefficients of all the luma blocks are transformed once more.
        let mut block = [0; 16];
        let context = usize::from(top.luma_dc) + usize::from(left.luma_dc);
        let end = read_coefficients(bits, &probabilities[1], context, steps.luma_dc, 0, &mut block);
        top.luma_dc = end > 0;
        left.luma_dc = end > 0;
        has_any = end > 0;
        for (residual, dc) in luma.iter_mut().zip(inverse_wht(&block)) {
            residual.coefficients[0] = dc;
        }
        (1, 0)
    } else {
        (0, 3)
    };

    let mut read =
        |residual: &mut Residual, block_type, first, steps, top: &mut bool, left: &mut bool| {
            let bands = &probabilities[block_type];
            let context = usize::from(*top) + usize::from(*left);
            let end =
                read_coefficients(bits, bands, context, steps, first, &mut residual.coefficients);
            residual.has_ac = end > 1;
            *top = end > first;
            *left = end > first;
            has_any |= end > first;
        };
    for (row, left) in luma.chunks_exact_mut(4).zip(&mut left.luma) {
        for (residual, top) in row.iter_mut().zip(&mut top.luma) {
            read(residual, luma_type, first, steps.luma, top, left);
        }
    }
    for (channel, blocks) in chroma.chunks_exact_mut(4).enumerate() {
        for (row, left) in blocks.chunks_exact_mut(2).zip(&mut left.chroma[channel]) {
            for (residual, top) in row.iter_mut().zip(&mut top.chroma[channel]) {
                read(residual, 2, 0, steps.chroma, top, left);
            }
        }
    }
    has_any.then_some(residuals)
}
