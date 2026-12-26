//! Inverse transforms: they turn coefficients into differences from the predicted samples.
//!
//! Several rows or columns are transformed side by side. `L` is how many, and `N` is how many
//! values each of them has. The code for one of them has no branches and only loops with a fixed
//! number of rounds, so that the compiler can use vector instructions.

use super::block::TxSize;
use super::sample::Sample;
use super::transpose;

/// The transform type of a block. The default is the discrete cosine transform (DCT) in both
/// directions. The asymmetric discrete sine transform (ADST) fits areas that were predicted from
/// one side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TxType {
    #[default]
    Dct,
    /// The ADST for columns and the DCT for rows
    AdstVertical,
    /// The ADST for rows and the DCT for columns
    AdstHorizontal,
    /// The ADST in both directions
    Adst,
}

/// The transform of a row or column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Dct,
    Adst,
    /// The transform for lossless blocks
    WalshHadamard,
}

/// The coefficients of one block, and room for values between the two passes.
pub(crate) struct Coefficients {
    /// Column after column
    pub values: Box<[i32; 32 * 32]>,
    between: Box<[i16; 32 * 32]>,
    between_wide: Box<[i32; 32 * 32]>,
}

impl Default for Coefficients {
    fn default() -> Self {
        Coefficients {
            values: Box::new([0; 32 * 32]),
            between: Box::new([0; 32 * 32]),
            between_wide: Box::new([0; 32 * 32]),
        }
    }
}

/// A number in a transform. With 8 bits per sample, 16 bits are enough.
trait Number: Copy + Default {
    /// A type for sums of products
    type Wide: Copy + Default;

    fn from_i32(value: i32) -> Self;
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn half(self) -> Self;
    fn times(self, factor: i16) -> Self::Wide;
    fn add(a: Self::Wide, b: Self::Wide) -> Self::Wide;
    fn sub(a: Self::Wide, b: Self::Wide) -> Self::Wide;
    /// Divides by `1 << 14` and rounds.
    fn round(value: Self::Wide) -> Self;
    /// Adds a result of the second pass to a sample. The result is divided by `1 << shift`.
    fn add_to<S: Sample>(self, sample: S, shift: u32, max: u16) -> S;
}

macro_rules! number {
    ($narrow:ty, $wide:ty) => {
        impl Number for $narrow {
            type Wide = $wide;

            #[inline(always)]
            fn from_i32(value: i32) -> Self {
                value as $narrow
            }

            #[inline(always)]
            fn plus(self, other: Self) -> Self {
                self.wrapping_add(other)
            }

            #[inline(always)]
            fn minus(self, other: Self) -> Self {
                self.wrapping_sub(other)
            }

            #[inline(always)]
            fn half(self) -> Self {
                self >> 1
            }

            #[inline(always)]
            fn times(self, factor: i16) -> $wide {
                <$wide>::from(self) * <$wide>::from(factor)
            }

            #[inline(always)]
            fn add(a: $wide, b: $wide) -> $wide {
                a.wrapping_add(b)
            }

            #[inline(always)]
            fn sub(a: $wide, b: $wide) -> $wide {
                a.wrapping_sub(b)
            }

            #[inline(always)]
            fn round(value: $wide) -> Self {
                // The first shift removes the bits that do not fit into the result, so vector
                // instructions can shorten the numbers in one step.
                let shift = <$wide>::BITS - <$narrow>::BITS;
                (value.wrapping_add(1 << 13) << (shift - 14) >> shift) as $narrow
            }

            #[inline(always)]
            fn add_to<S: Sample>(self, sample: S, shift: u32, max: u16) -> S {
                // Shifting twice avoids an overflow when rounding.
                let value = if shift > 0 { ((self >> (shift - 1)) + 1) >> 1 } else { self };
                let sum = value.wrapping_add(sample.get() as $narrow);
                S::new(sum.clamp(0, max as $narrow) as u16)
            }
        }
    };
}

number!(i16, i32);
number!(i32, i64);

/// How to transform a block.
pub(crate) struct Transform {
    pub size: TxSize,
    pub kind: TxType,
    pub lossless: bool,
    /// Only the first columns and rows, as many as given here, have coefficients.
    pub columns: usize,
    pub rows: usize,
    pub bit_depth: u8,
}

impl Transform {
    /// Adds the transformed coefficients to the samples in `output`, and clears them.
    pub fn add<S: Sample>(&self, coefficients: &mut Coefficients, output: &mut [S], stride: usize) {
        let Coefficients { values, between, between_wide } = coefficients;
        let is_constant = self.columns == 1 && self.rows == 1;
        if is_constant && self.kind == TxType::Dct && !self.lossless {
            let value = std::mem::take(&mut values[0]);
            if self.bit_depth == 8 {
                self.add_constant(constant(value as i16), output, stride);
            } else {
                self.add_constant(constant(value), output, stride);
            }
        } else if self.bit_depth == 8 && !self.lossless {
            self.add_all::<i16, S>(&mut values[..], &mut between[..], output, stride);
        } else {
            self.add_all::<i32, S>(&mut values[..], &mut between_wide[..], output, stride);
        }
    }

    /// The results of the second pass are divided by this power of two.
    fn shift(&self) -> u32 {
        if self.lossless {
            0
        } else {
            (self.size as u32 + 4).min(6)
        }
    }

    fn add_constant<T: Number, S: Sample>(&self, value: T, output: &mut [S], stride: usize) {
        let (shift, max) = (self.shift(), (1 << self.bit_depth) - 1);
        let side = self.size.side();
        for row in output.chunks_mut(stride).take(side) {
            for sample in &mut row[..side] {
                *sample = value.add_to(*sample, shift, max);
            }
        }
    }

    fn add_all<T: Number, S: Sample>(
        &self,
        values: &mut [i32],
        between: &mut [T],
        output: &mut [S],
        stride: usize,
    ) {
        match self.size {
            TxSize::T4x4 => self.add_size::<T, S, 4, 4>(values, between, output, stride),
            TxSize::T8x8 => self.add_size::<T, S, 8, 8>(values, between, output, stride),
            TxSize::T16x16 => self.add_size::<T, S, 16, 8>(values, between, output, stride),
            TxSize::T32x32 => self.add_size::<T, S, 32, 8>(values, between, output, stride),
        }
    }

    fn add_size<T: Number, S: Sample, const N: usize, const L: usize>(
        &self,
        input: &mut [i32],
        between: &mut [T],
        output: &mut [S],
        stride: usize,
    ) {
        let (columns, rows) = match self.kind {
            _ if self.lossless => (Kernel::WalshHadamard, Kernel::WalshHadamard),
            TxType::Dct => (Kernel::Dct, Kernel::Dct),
            TxType::AdstVertical => (Kernel::Adst, Kernel::Dct),
            TxType::AdstHorizontal => (Kernel::Dct, Kernel::Adst),
            TxType::Adst => (Kernel::Adst, Kernel::Adst),
        };
        let input = &mut input[..self.columns * N];
        // Strips with `L` columns, row after row
        let between = &mut between[..N * N];
        let mut values = [[T::default(); L]; N];
        let mut results = [[T::default(); L]; N];
        for y in (0..self.rows).step_by(L) {
            for (values, column) in values.iter_mut().zip(input.chunks_exact(N)) {
                for (value, &coefficient) in values.iter_mut().zip(&column[y..y + L]) {
                    *value =
                        T::from_i32(if self.lossless { coefficient >> 2 } else { coefficient });
                }
            }
            rows.apply(&values, &mut results, self.columns);
            let strips = between.chunks_exact_mut(N * L);
            for (strip, results) in strips.zip(results.chunks_exact(L)) {
                turn(results, &mut strip[y * L..][..L * L]);
            }
        }
        input.fill(0);
        values = [[T::default(); L]; N];

        let max = (1 << self.bit_depth) - 1;
        let coded_rows = self.rows.next_multiple_of(L);
        for (i, strip) in between.chunks_exact(N * L).enumerate() {
            for (values, row) in values.iter_mut().zip(strip[..coded_rows * L].chunks_exact(L)) {
                values.copy_from_slice(row);
            }
            columns.apply(&values, &mut results, coded_rows);
            for (y, results) in results.iter().enumerate() {
                let samples = &mut output[y * stride + i * L..][..L];
                for (sample, &value) in samples.iter_mut().zip(results) {
                    *sample = value.add_to(*sample, self.shift(), max);
                }
            }
        }
    }
}

/// Swaps the rows and columns of a square.
fn turn<T: Number, const L: usize>(input: &[[T; L]], output: &mut [T]) {
    if let (Some(input), Some(output)) =
        (input.as_flattened().first_chunk(), output.first_chunk_mut())
    {
        transpose(input, output);
        return;
    }
    for (x, values) in input.iter().enumerate() {
        for (y, &value) in values.iter().enumerate() {
            output[y * L + x] = value;
        }
    }
}

/// If only the first coefficient is there, all results are the same.
fn constant<T: Number>(coefficient: T) -> T {
    let scale = |value: T| T::round(value.times(COSINES[16]));
    scale(scale(coefficient))
}

impl Kernel {
    /// Transforms each lane. Only the first `used` values can be different from zero.
    fn apply<T: Number, const N: usize, const L: usize>(
        self,
        input: &[[T; L]; N],
        output: &mut [[T; L]; N],
        used: usize,
    ) {
        match self {
            // Most coefficients of large blocks are often zero. The closures let the compiler put
            // the transforms into the loop.
            Kernel::Dct if N == 32 && used <= 8 => {
                each_lane::<T, N, L, 8>(input, output, |values| dct(values))
            }
            Kernel::Dct => each_lane::<T, N, L, N>(input, output, |values| dct(values)),
            Kernel::Adst if N == 4 => {
                each_lane::<T, N, L, N>(input, output, |values| adst4(values))
            }
            Kernel::Adst if N == 8 => {
                each_lane::<T, N, L, N>(input, output, |values| adst8(values))
            }
            Kernel::Adst => each_lane::<T, N, L, N>(input, output, |values| adst16(values)),
            Kernel::WalshHadamard => {
                each_lane::<T, N, L, N>(input, output, |values| walsh_hadamard(values))
            }
        }
    }
}

/// Transforms each lane. Only the first `USED` values of the input matter.
#[inline(never)]
fn each_lane<T: Number, const N: usize, const L: usize, const USED: usize>(
    input: &[[T; L]; N],
    output: &mut [[T; L]; N],
    transform: impl Fn(&mut [T; N]),
) {
    for lane in 0..L {
        let mut values = [T::default(); N];
        for i in 0..USED {
            values[i] = input[i][lane];
        }
        transform(&mut values);
        for i in 0..N {
            output[i][lane] = values[i];
        }
    }
}

/// 16384 times the cosine of `i` / 64 half turns.
const COSINES: [i16; 33] = [
    16384, 16364, 16305, 16207, 16069, 15893, 15679, 15426, 15137, 14811, 14449, 14053, 13623,
    13160, 12665, 12140, 11585, 11003, 10394, 9760, 9102, 8423, 7723, 7005, 6270, 5520, 4756, 3981,
    3196, 2404, 1606, 804, 0,
];

/// The cosine and sine of an angle between -32 and 128, both times 16384.
#[inline(always)]
fn cos_sin(angle: i32) -> (i16, i16) {
    let cos = |angle: i32| match angle.unsigned_abs() as usize {
        angle @ 0..=32 => COSINES[angle],
        angle @ 33..=95 => -COSINES[angle.abs_diff(64)],
        angle => COSINES[angle.abs_diff(128)],
    };
    (cos(angle), cos(angle - 32))
}

/// Rotates the point (`values[a]`, `values[b]`) by an angle.
#[inline(always)]
fn rotate<T: Number>(values: &mut [T], a: usize, b: usize, angle: i32) {
    let (cos, sin) = cos_sin(angle);
    let (x, y) = (values[a], values[b]);
    values[a] = T::round(T::sub(x.times(cos), y.times(sin)));
    values[b] = T::round(T::add(x.times(sin), y.times(cos)));
}

/// Like `rotate`, but the two results change places.
#[inline(always)]
fn rotate_and_swap<T: Number>(values: &mut [T], a: usize, b: usize, angle: i32) {
    rotate(values, a, b, angle);
    values.swap(a, b);
}

/// Replaces `values[a]` with the sum and `values[b]` with the difference of both.
#[inline(always)]
fn butterfly<T: Number>(values: &mut [T], a: usize, b: usize) {
    let (x, y) = (values[a], values[b]);
    values[a] = x.plus(y);
    values[b] = x.minus(y);
}

/// The steps are written out one by one, because the compiler uses no vector instructions if it
/// has to resolve more complicated loops.
#[inline(always)]
fn dct<T: Number, const N: usize>(values: &mut [T; N]) {
    reverse_bits(values);
    // The transform for 4 values
    rotate_and_swap(values, 0, 1, 16);
    rotate(values, 2, 3, 24);
    butterfly(values, 0, 3);
    butterfly(values, 1, 2);
    // Each step doubles the size. The first half is the transform of half the size.
    if N >= 8 {
        double_dct4(values);
    }
    if N >= 16 {
        double_dct8(values);
    }
    if N >= 32 {
        double_dct16(values);
    }
}

/// Swaps the values whose indices have the same bits in the opposite order.
#[inline(always)]
fn reverse_bits<T: Number, const N: usize>(values: &mut [T; N]) {
    match N {
        4 => values.swap(1, 2),
        8 => {
            values.swap(1, 4);
            values.swap(3, 6);
        }
        16 => {
            values.swap(1, 8);
            values.swap(2, 4);
            values.swap(3, 12);
            values.swap(5, 10);
            values.swap(7, 14);
            values.swap(11, 13);
        }
        _ => {
            values.swap(1, 16);
            values.swap(2, 8);
            values.swap(3, 24);
            values.swap(5, 20);
            values.swap(6, 12);
            values.swap(7, 28);
            values.swap(9, 18);
            values.swap(11, 26);
            values.swap(13, 22);
            values.swap(15, 30);
            values.swap(19, 25);
            values.swap(23, 29);
        }
    }
}

#[inline(always)]
fn double_dct4<T: Number>(values: &mut [T]) {
    rotate(values, 4, 7, 28);
    rotate(values, 5, 6, 12);
    butterfly(values, 4, 5);
    butterfly(values, 7, 6);
    rotate_and_swap(values, 6, 5, 16);
    for i in 0..4 {
        butterfly(values, i, 7 - i);
    }
}

#[inline(always)]
fn double_dct8<T: Number>(values: &mut [T]) {
    rotate(values, 8, 15, 30);
    rotate(values, 9, 14, 14);
    rotate(values, 10, 13, 22);
    rotate(values, 11, 12, 6);
    butterfly(values, 8, 9);
    butterfly(values, 11, 10);
    butterfly(values, 12, 13);
    butterfly(values, 15, 14);
    rotate_and_swap(values, 14, 9, 24);
    rotate_and_swap(values, 13, 10, 56);
    for i in 0..2 {
        butterfly(values, 8 + i, 11 - i);
        butterfly(values, 15 - i, 12 + i);
    }
    rotate_and_swap(values, 13, 10, 16);
    rotate_and_swap(values, 12, 11, 16);
    for i in 0..8 {
        butterfly(values, i, 15 - i);
    }
}

#[inline(always)]
fn double_dct16<T: Number>(values: &mut [T]) {
    rotate(values, 16, 31, 31);
    rotate(values, 17, 30, 15);
    rotate(values, 18, 29, 23);
    rotate(values, 19, 28, 7);
    rotate(values, 20, 27, 27);
    rotate(values, 21, 26, 11);
    rotate(values, 22, 25, 19);
    rotate(values, 23, 24, 3);
    butterfly(values, 16, 17);
    butterfly(values, 19, 18);
    butterfly(values, 20, 21);
    butterfly(values, 23, 22);
    butterfly(values, 24, 25);
    butterfly(values, 27, 26);
    butterfly(values, 28, 29);
    butterfly(values, 31, 30);
    rotate_and_swap(values, 30, 17, 28);
    rotate_and_swap(values, 29, 18, 60);
    rotate_and_swap(values, 26, 21, 12);
    rotate_and_swap(values, 25, 22, 44);
    for i in 0..2 {
        butterfly(values, 16 + i, 19 - i);
        butterfly(values, 23 - i, 20 + i);
    }
    for i in 0..2 {
        butterfly(values, 24 + i, 27 - i);
        butterfly(values, 31 - i, 28 + i);
    }
    rotate_and_swap(values, 29, 18, 24);
    rotate_and_swap(values, 28, 19, 24);
    rotate_and_swap(values, 27, 20, 56);
    rotate_and_swap(values, 26, 21, 56);
    for i in 0..4 {
        butterfly(values, 16 + i, 23 - i);
        butterfly(values, 31 - i, 24 + i);
    }
    rotate_and_swap(values, 27, 20, 16);
    rotate_and_swap(values, 26, 21, 16);
    rotate_and_swap(values, 25, 22, 16);
    rotate_and_swap(values, 24, 23, 16);
    for i in 0..16 {
        butterfly(values, i, 31 - i);
    }
}

#[inline(always)]
fn adst4<T: Number, const N: usize>(values: &mut [T; N]) {
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| values[i]);
    let first = T::add(T::add(a.times(5283), c.times(15212)), d.times(9929));
    let second = T::sub(T::sub(a.times(9929), c.times(5283)), d.times(15212));
    let third = b.times(13377);
    values[0] = T::round(T::add(first, third));
    values[1] = T::round(T::add(second, third));
    values[2] = T::round(a.minus(c).plus(d).times(13377));
    values[3] = T::round(T::sub(T::add(first, second), third));
}

/// Rotates two points by different angles, and gives the rounded sum and difference of the
/// results. `points` has the places of both.
#[inline(always)]
fn rotate_both<T: Number>(values: &mut [T], points: [(usize, usize); 2], angles: [i32; 2]) {
    let turn = |values: &[T], (x, y): (usize, usize), angle: i32| {
        let (cos, sin) = cos_sin(angle);
        let (x, y) = (values[x], values[y]);
        (T::add(x.times(sin), y.times(cos)), T::sub(x.times(cos), y.times(sin)))
    };
    let (a, b) = turn(values, points[0], angles[0]);
    let (c, d) = turn(values, points[1], angles[1]);
    values[points[0].0] = T::round(T::add(a, c));
    values[points[0].1] = T::round(T::add(b, d));
    values[points[1].0] = T::round(T::sub(a, c));
    values[points[1].1] = T::round(T::sub(b, d));
}

#[inline(always)]
fn negative<T: Number>(value: T) -> T {
    T::default().minus(value)
}

#[inline(always)]
fn adst8<T: Number, const N: usize>(values: &mut [T; N]) {
    let Some(v) = values.first_chunk_mut::<8>() else { return };
    *v = [v[7], v[0], v[5], v[2], v[3], v[4], v[1], v[6]];
    rotate_both(v, [(0, 1), (4, 5)], [30, 14]);
    rotate_both(v, [(2, 3), (6, 7)], [22, 6]);
    rotate_both(v, [(4, 5), (6, 7)], [24, -8]);
    butterfly(v, 0, 2);
    butterfly(v, 1, 3);
    rotate_and_swap(v, 2, 3, 16);
    rotate_and_swap(v, 6, 7, 16);
    let (b, d, f, h) = (negative(v[4]), negative(v[2]), negative(v[7]), negative(v[1]));
    *v = [v[0], b, v[6], d, v[3], f, v[5], h];
}

#[inline(always)]
fn adst16<T: Number, const N: usize>(values: &mut [T; N]) {
    let Some(v) = values.first_chunk_mut::<16>() else { return };
    *v = [
        v[15], v[0], v[13], v[2], v[11], v[4], v[9], v[6], v[7], v[8], v[5], v[10], v[3], v[12],
        v[1], v[14],
    ];
    rotate_both(v, [(0, 1), (8, 9)], [31, 15]);
    rotate_both(v, [(2, 3), (10, 11)], [27, 11]);
    rotate_both(v, [(4, 5), (12, 13)], [23, 7]);
    rotate_both(v, [(6, 7), (14, 15)], [19, 3]);
    rotate_both(v, [(8, 9), (12, 13)], [28, -4]);
    rotate_both(v, [(10, 11), (14, 15)], [12, -20]);
    for i in 0..4 {
        butterfly(v, i, i + 4);
    }
    rotate_both(v, [(4, 5), (6, 7)], [24, -8]);
    rotate_both(v, [(12, 13), (14, 15)], [24, -8]);
    butterfly(v, 0, 2);
    butterfly(v, 1, 3);
    butterfly(v, 8, 10);
    butterfly(v, 9, 11);
    rotate(v, 2, 3, 48);
    rotate(v, 6, 7, 112);
    rotate(v, 10, 11, 112);
    rotate(v, 14, 15, 48);
    let (b, d, n, p) = (negative(v[8]), negative(v[4]), negative(v[13]), negative(v[1]));
    *v = [v[0], b, v[12], d, v[6], v[14], v[10], v[2], v[3], v[11], v[15], v[7], v[5], n, v[9], p];
}

/// The same for rows and columns, apart from the scale of the input.
#[inline(always)]
fn walsh_hadamard<T: Number, const N: usize>(values: &mut [T; N]) {
    let [mut a, mut c, mut d, mut b] = [0, 1, 2, 3].map(|i| values[i]);
    a = a.plus(c);
    d = d.minus(b);
    let e = a.minus(d).half();
    b = e.minus(b);
    c = e.minus(c);
    a = a.minus(b);
    d = d.plus(c);
    (values[0], values[1], values[2], values[3]) = (a, b, c, d);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cos64(angle: i32) -> i64 {
        i64::from(cos_sin((angle + 256) % 128).0)
    }

    fn round(value: i64) -> i64 {
        (value + (1 << 13)) >> 14
    }

    /// The transforms as the specification describes them
    struct Slow(Vec<i64>);

    impl Slow {
        fn turned(&self, a: usize, b: usize, angle: i32) -> (i64, i64) {
            let (x, y) = (self.0[a], self.0[b]);
            let (cos, sin) = (cos64(angle), cos64(angle - 32));
            (x * cos - y * sin, x * sin + y * cos)
        }

        fn b(&mut self, a: usize, b: usize, angle: i32, swap: bool) {
            let (x, y) = self.turned(a, b, angle);
            (self.0[a], self.0[b]) = if swap { (round(y), round(x)) } else { (round(x), round(y)) };
        }

        fn h(&mut self, a: usize, b: usize, swap: usize) {
            let (a, b) = if swap == 1 { (b, a) } else { (a, b) };
            (self.0[a], self.0[b]) = (self.0[a] + self.0[b], self.0[a] - self.0[b]);
        }

        fn dct(&mut self, n: usize) {
            let brev = |x: usize| (x.reverse_bits() >> (usize::BITS - 5)) as i32;
            let (n0, n1, n2, n3) = (1 << n, 1 << (n - 1), 1 << (n - 2), (1 << n) >> 3);
            if n == 2 {
                self.b(0, 1, 16, true);
            } else {
                self.dct(n - 1);
            }
            (0..n2).for_each(|i| self.b(n1 + i, n0 - 1 - i, 32 - brev(n1 + i), false));
            for (i, j) in (0..n3).flat_map(|i| [(i, 0), (i, 1)]) {
                self.h(n1 + 4 * i + 2 * j, n1 + 1 + 4 * i + 2 * j, j);
            }
            if n == 5 {
                for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (a, b) = (n0 - n + 3 - n2 * j - 4 * i, n1 + n - 4 + n2 * j + 4 * i);
                    self.b(a, b, 28 - 16 * i as i32 + 56 * j as i32, true);
                }
                for (i, j) in (0..4).flat_map(|j| [(0, j), (1, j)]) {
                    self.h(n1 + n3 * j + i, n1 + n2 - 5 + n3 * j - i, j & 1);
                }
            }
            if n >= 4 {
                for (i, j) in (0..=usize::from(n == 5)).flat_map(|i| [(i, 0), (i, 1)]) {
                    let (a, b) = (n0 - n + 2 - i - n2 * j, n1 + n - 3 + i + n2 * j);
                    self.b(a, b, 24 + 48 * j as i32, true);
                }
                for (i, j) in (0..2 * n - 6).flat_map(|i| [(i, 0), (i, 1)]) {
                    self.h(n1 + n2 * j + i, n1 + n2 - 1 + n2 * j - i, j & 1);
                }
            }
            if n >= 3 {
                (0..n3).for_each(|i| self.b(n0 - n3 - 1 - i, n1 + n3 + i, 16, true));
            }
            (0..n1).for_each(|i| self.h(i, n0 - 1 - i, 0));
        }

        /// Rotates points and swaps the results, and then gives rounded sums and differences.
        fn sb_sh(&mut self, points: &[(usize, usize, i32)], pairs: &[(usize, usize)]) {
            let mut s = [0; 16];
            for &(a, b, angle) in points {
                (s[b], s[a]) = self.turned(a, b, angle);
            }
            for &(a, b) in pairs {
                (self.0[a], self.0[b]) = (round(s[a] + s[b]), round(s[a] - s[b]));
            }
        }

        fn adst(&mut self, n: usize) {
            let input = self.0.clone();
            let length = 1 << n;
            for i in 0..length / 2 {
                self.0[2 * i] = input[length - 1 - 2 * i];
                self.0[2 * i + 1] = input[2 * i];
            }
            let points = |count: usize, make: &dyn Fn(usize) -> (usize, usize, i32)| {
                (0..count).map(make).collect::<Vec<_>>()
            };
            let pairs = |start: usize, distance: usize| {
                (start..start + distance).map(|i| (i, i + distance)).collect::<Vec<_>>()
            };
            if n == 3 {
                self.sb_sh(&points(4, &|i| (2 * i, 2 * i + 1, 30 - 8 * i as i32)), &pairs(0, 4));
                self.sb_sh(&[(4, 5, 24), (7, 6, 8)], &pairs(4, 2));
                (0..2).for_each(|i| self.h(i, 2 + i, 0));
                (0..2).for_each(|i| self.b(2 + 4 * i, 3 + 4 * i, 16, true));
            } else {
                self.sb_sh(&points(8, &|i| (2 * i, 2 * i + 1, 31 - 4 * i as i32)), &pairs(0, 8));
                let second = points(4, &|i| (8 + 2 * i, 9 + 2 * i, 28 - 16 * i as i32));
                self.sb_sh(&second, &pairs(8, 4));
                (0..4).for_each(|i| self.h(i, 4 + i, 0));
                self.sb_sh(&[(4, 5, 24), (7, 6, 8)], &pairs(4, 2));
                self.sb_sh(&[(12, 13, 24), (15, 14, 8)], &pairs(12, 2));
                let places = [(0, 0), (0, 1), (1, 0), (1, 1)];
                places.iter().for_each(|&(i, j)| self.h(8 * j + i, 2 + 8 * j + i, 0));
                for (i, j) in places {
                    let angle = 48 + 64 * (i ^ j) as i32;
                    self.b(2 + 4 * j + 8 * i, 3 + 4 * j + 8 * i, angle, false);
                }
            }
            let input = self.0.clone();
            for (i, value) in self.0.iter_mut().enumerate() {
                // The bits in reverse order, combined with their neighbors
                let bit = |k: usize| i >> (n - 1 - k) & 1;
                let mut index = bit(0);
                for k in 1..n {
                    index |= (bit(k) ^ bit(k - 1)) << k;
                }
                *value = input[index];
            }
            let negative: &[usize] = if n == 3 { &[1, 3, 5, 7] } else { &[1, 3, 13, 15] };
            negative.iter().for_each(|&i| self.0[i] = -self.0[i]);
        }
    }

    fn compare<T: Number + Into<i64>, const N: usize>(range: i64) {
        let mut state = 1u64;
        for round in 0..200 {
            let input: [i64; N] = std::array::from_fn(|i| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let value = (state >> 33) as i64 % range - range / 2;
                if i > round % N {
                    0
                } else {
                    value
                }
            });
            let start = input.map(|value| [T::from_i32(value as i32)]);
            for kernel in [Kernel::Dct, Kernel::Adst] {
                if kernel == Kernel::Adst && (N == 4 || N == 32) {
                    continue;
                }
                let mut fast = [[T::default()]; N];
                kernel.apply(&start, &mut fast, round % N + 1);
                let mut slow = Slow(input.to_vec());
                let n = N.ilog2() as usize;
                if kernel == Kernel::Dct {
                    let length = u32::BITS - n as u32;
                    slow.0 = (0..N)
                        .map(|i| input[((i as u32).reverse_bits() >> length) as usize])
                        .collect();
                    slow.dct(n);
                } else {
                    slow.adst(n);
                }
                let fast: Vec<_> = fast.iter().map(|value| value[0].into()).collect();
                assert_eq!(fast, slow.0, "{kernel:?}");
            }
        }
    }

    #[test]
    fn matches_the_specification() {
        compare::<i16, 4>(16000);
        compare::<i16, 8>(8000);
        compare::<i16, 16>(5000);
        compare::<i16, 32>(3000);
        compare::<i32, 8>(100_000);
        compare::<i32, 16>(80_000);
        compare::<i32, 32>(50_000);
    }

    #[test]
    fn one_coefficient() {
        for size in [TxSize::T4x4, TxSize::T8x8, TxSize::T16x16, TxSize::T32x32] {
            for bit_depth in [8, 12] {
                let mut coefficients = Coefficients::default();
                let mut output = [vec![100u16; 1024], vec![100; 1024]];
                for (output, rows) in output.iter_mut().zip([1, 2]) {
                    coefficients.values[0] = 777;
                    let kind = TxType::Dct;
                    let lossless = false;
                    Transform { size, kind, lossless, columns: 1, rows, bit_depth }.add(
                        &mut coefficients,
                        output,
                        32,
                    );
                }
                assert_eq!(output[0], output[1]);
                assert_ne!(output[0][0], 100);
            }
        }
    }
}
