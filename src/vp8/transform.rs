//! The transforms between pixels and coefficients.

/// The coefficients or residuals of a 4x4 block, row by row.
pub type Block = [i16; 16];

/// Turns the coefficients of the second luma level into the first coefficient of each block.
pub fn inverse_wht(input: &Block) -> Block {
    let input = input.map(i32::from);
    let mut columns = [0; 16];
    for i in 0..4 {
        let outer = input[i] + input[12 + i];
        let inner = input[4 + i] + input[8 + i];
        let inner_difference = input[4 + i] - input[8 + i];
        let outer_difference = input[i] - input[12 + i];
        columns[i] = outer + inner;
        columns[4 + i] = outer_difference + inner_difference;
        columns[8 + i] = outer - inner;
        columns[12 + i] = outer_difference - inner_difference;
    }
    let mut output = [0; 16];
    for (row, out) in columns.chunks_exact(4).zip(output.chunks_exact_mut(4)) {
        let rounded = row[0] + 3;
        let outer = rounded + row[3];
        let inner = row[1] + row[2];
        let inner_difference = row[1] - row[2];
        let outer_difference = rounded - row[3];
        out[0] = ((outer + inner) >> 3) as i16;
        out[1] = ((outer_difference + inner_difference) >> 3) as i16;
        out[2] = ((outer - inner) >> 3) as i16;
        out[3] = ((outer_difference - inner_difference) >> 3) as i16;
    }
    output
}

/// Multiplies by the square root of 2 times the cosine of an eighth of a turn's half.
///
/// Damaged files can have coefficients that are too large for this and for [`times_sin`]. Their
/// pixels are meaningless anyway, so the products just wrap around.
#[inline]
fn times_cos(x: i32) -> i32 {
    (x.wrapping_mul(20091) >> 16) + x
}

/// Multiplies by the square root of 2 times the sine of the same angle.
#[inline]
fn times_sin(x: i32) -> i32 {
    x.wrapping_mul(35468) >> 16
}

#[inline]
fn butterfly(a: i32, b: i32, c: i32, d: i32) -> [i32; 4] {
    let (even, odd) = (a + c, a - c);
    let low = times_sin(b) - times_cos(d);
    let high = times_cos(b) + times_sin(d);
    [even + high, odd + low, odd - low, even - high]
}

/// Transforms the coefficients and adds them to the 4x4 pixels at the start of `pixels`.
pub fn add_inverse_dct(coefficients: &Block, pixels: &mut [u16], stride: usize) {
    let input = coefficients.map(i32::from);
    // Column by column first.
    let columns: [[i32; 4]; 4] =
        std::array::from_fn(|i| butterfly(input[i], input[4 + i], input[8 + i], input[12 + i]));
    for (y, row) in pixels.chunks_mut(stride).take(4).enumerate() {
        let [a, b, c, d] = [0, 1, 2, 3].map(|x: usize| columns[x][y]);
        let residuals = butterfly(a + 4, b, c, d);
        for (p, residual) in row[..4].iter_mut().zip(residuals) {
            *p = (i32::from(*p) + (residual >> 3)).clamp(0, 255) as u16;
        }
    }
}

/// The same as [`add_inverse_dct`], for a block that has only its first coefficient.
pub fn add_dc(coefficient: i16, pixels: &mut [u16], stride: usize) {
    let residual = (i32::from(coefficient) + 4) >> 3;
    for row in pixels.chunks_mut(stride).take(4) {
        for p in &mut row[..4] {
            *p = (i32::from(*p) + residual).clamp(0, 255) as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_is_like_the_whole_transform() {
        for dc in (i16::MIN..=i16::MAX).step_by(7) {
            let mut block = [0; 16];
            block[0] = dc;
            let (mut a, mut b) = ([100; 16], [100; 16]);
            add_inverse_dct(&block, &mut a, 4);
            add_dc(dc, &mut b, 4);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn huge_coefficients_do_not_overflow() {
        for signs in 0..1 << 16 {
            let coefficients: Block =
                std::array::from_fn(|i| if signs >> i & 1 == 0 { i16::MIN } else { i16::MAX });
            add_inverse_dct(&coefficients, &mut [100; 16], 4);
            inverse_wht(&coefficients);
        }
    }
}
