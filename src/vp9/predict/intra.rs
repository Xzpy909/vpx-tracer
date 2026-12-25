//! Prediction from the samples above and to the left.

use crate::vp9::block::mode;
use crate::vp9::sample::Sample;

/// The largest width and height of a transform.
const MAX_SIZE: usize = 32;

/// Predicts a square area from the samples around it.
pub(crate) struct IntraPredictor {
    size: usize,
    bit_depth: u8,
    /// Whether the samples on a side are real ones.
    pub have_above: bool,
    pub have_left: bool,
    /// The sample at the corner.
    pub corner: u16,
    /// The samples above, and then those to the right of them.
    above: [u16; 2 * MAX_SIZE],
    left: [u16; MAX_SIZE],
}

#[inline(always)]
fn average(a: u16, b: u16) -> u16 {
    (a + b + 1) >> 1
}

/// Fills a row.
#[inline(always)]
fn copy<S: Sample>(row: &mut [S], values: &[u16]) {
    for (sample, &value) in row.iter_mut().zip(values) {
        *sample = S::new(value);
    }
}

/// The average of three samples. The one in the middle counts twice.
#[inline(always)]
fn smooth(a: u16, b: u16, c: u16) -> u16 {
    (a + 2 * b + c + 2) >> 2
}

impl IntraPredictor {
    pub fn new(size: usize, bit_depth: u8) -> Self {
        IntraPredictor {
            size,
            bit_depth,
            have_above: false,
            have_left: false,
            corner: 0,
            above: [0; 2 * MAX_SIZE],
            left: [0; MAX_SIZE],
        }
    }

    pub fn above_mut(&mut self) -> &mut [u16] {
        &mut self.above[..2 * self.size]
    }

    pub fn left_mut(&mut self) -> &mut [u16] {
        &mut self.left[..self.size]
    }

    /// Fills the rows of `output` that belong to the area.
    pub fn predict<S: Sample>(&self, mode: u8, output: &mut [S], stride: usize) {
        match self.size {
            4 => self.predict_size::<S, 4>(mode, output, stride),
            8 => self.predict_size::<S, 8>(mode, output, stride),
            16 => self.predict_size::<S, 16>(mode, output, stride),
            _ => self.predict_size::<S, MAX_SIZE>(mode, output, stride),
        }
    }

    fn predict_size<S: Sample, const N: usize>(&self, mode: u8, output: &mut [S], stride: usize) {
        let above = &self.above[..2 * N];
        let left = &self.left[..N];
        let rows = output.chunks_mut(stride).take(N).map(|row| &mut row[..N]);
        match mode {
            mode::V => rows.for_each(|row| copy(row, &above[..N])),
            mode::H => rows.zip(left).for_each(|(row, &left)| row.fill(S::new(left))),
            mode::TM => {
                let max = (1 << self.bit_depth) - 1;
                for (y, row) in rows.enumerate() {
                    let change = left[y] as i16 - self.corner as i16;
                    for (sample, &above) in row.iter_mut().zip(above) {
                        *sample = S::new((above as i16 + change).clamp(0, max) as u16);
                    }
                }
            }
            mode::D45 => {
                let mut line = [above[2 * N - 1]; 2 * MAX_SIZE];
                for (value, samples) in line.iter_mut().zip(above.windows(3)) {
                    *value = smooth(samples[0], samples[1], samples[2]);
                }
                rows.enumerate().for_each(|(y, row)| copy(row, &line[y..y + N]));
            }
            mode::D63 => {
                let mut lines = [[0; 2 * MAX_SIZE]; 2];
                for (i, samples) in above.windows(3).enumerate() {
                    lines[0][i] = average(samples[0], samples[1]);
                    lines[1][i] = smooth(samples[0], samples[1], samples[2]);
                }
                rows.enumerate().for_each(|(y, row)| copy(row, &lines[y % 2][y / 2..][..N]));
            }
            mode::D207 => {
                // Averages of two and of three samples take turns, down to the last sample.
                let mut line = [left[N - 1]; 3 * MAX_SIZE];
                let at = |i: usize| left[i.min(N - 1)];
                for (i, values) in line.chunks_exact_mut(2).enumerate().take(N) {
                    values[0] = average(at(i), at(i + 1));
                    values[1] = smooth(at(i), at(i + 1), at(i + 2));
                }
                rows.enumerate().for_each(|(y, row)| copy(row, &line[2 * y..2 * y + N]));
            }
            mode::D117 | mode::D135 | mode::D153 => {
                // All samples from the bottom left to the top right
                let mut edge = [0; 2 * MAX_SIZE + 1];
                for (value, &sample) in edge[..N].iter_mut().rev().zip(left) {
                    *value = sample;
                }
                edge[N] = self.corner;
                edge[N + 1..=2 * N].copy_from_slice(&above[..N]);
                let mut averages = [0; 2 * MAX_SIZE];
                let mut smoothed = [0; 2 * MAX_SIZE];
                for (i, samples) in edge[..=2 * N].windows(2).enumerate() {
                    averages[i] = average(samples[0], samples[1]);
                }
                for (i, samples) in edge[..=2 * N].windows(3).enumerate() {
                    smoothed[i + 1] = smooth(samples[0], samples[1], samples[2]);
                }
                match mode {
                    mode::D135 => {
                        rows.enumerate().for_each(|(y, row)| copy(row, &smoothed[N - y..][..N]));
                    }
                    mode::D117 => {
                        // Two rows further down, everything moves by one sample. Those that come
                        // in on the left are from every second place.
                        let mut lines = [[0; 2 * MAX_SIZE]; 2];
                        let half = N / 2;
                        for i in 0..half {
                            lines[0][i] = smoothed[2 * i + 1];
                            lines[1][i] = smoothed[2 * i];
                        }
                        lines[0][half..half + N].copy_from_slice(&averages[N..2 * N]);
                        lines[1][half..half + N].copy_from_slice(&smoothed[N..2 * N]);
                        rows.enumerate().for_each(|(y, row)| {
                            copy(row, &lines[y % 2][half - y / 2..][..N]);
                        });
                    }
                    _ => {
                        // Each row down, everything moves by two samples.
                        let mut line = [0; 3 * MAX_SIZE];
                        for i in 0..N {
                            line[2 * i] = averages[i];
                            line[2 * i + 1] = smoothed[i + 1];
                        }
                        line[2 * N..3 * N - 2].copy_from_slice(&smoothed[N + 1..2 * N - 1]);
                        rows.enumerate().for_each(|(y, row)| {
                            copy(row, &line[2 * (N - 1 - y)..][..N]);
                        });
                    }
                }
            }
            _ => {
                let value = self.average_around(&above[..N], left);
                rows.for_each(|row| row.fill(S::new(value)));
            }
        }
    }

    /// The average of all samples on the sides that exist.
    fn average_around(&self, above: &[u16], left: &[u16]) -> u16 {
        let sum = |samples: &[u16]| samples.iter().map(|&sample| u32::from(sample)).sum::<u32>();
        let (sum, count) = match (self.have_above, self.have_left) {
            (true, true) => (sum(above) + sum(left), 2 * self.size),
            (true, false) => (sum(above), self.size),
            (false, true) => (sum(left), self.size),
            (false, false) => return 1 << (self.bit_depth - 1),
        };
        let count = count as u32;
        ((sum + count / 2) >> count.ilog2()) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The formulas of the specification, for modes whose samples depend on each other there
    fn slow(p: &IntraPredictor, mode: u8) -> Vec<u16> {
        let n = p.size as isize;
        let above = |i: isize| if i < 0 { p.corner } else { p.above[i as usize] };
        let left = |i: isize| p.left[i as usize];
        let last = left(n - 1);
        let mut pred = vec![0; p.size * p.size];
        for i in 0..n {
            // For one mode, later rows come first.
            let i = if mode == mode::D207 { n - 1 - i } else { i };
            for j in 0..n {
                let known = |i: isize, j: isize| pred[(i * n + j) as usize];
                let value = match mode {
                    mode::D207 => match (i, j) {
                        _ if i == n - 1 => last,
                        (_, 0) => average(left(i), left(i + 1)),
                        (_, 1) if i == n - 2 => smooth(left(i), last, last),
                        (_, 1) => smooth(left(i), left(i + 1), left(i + 2)),
                        _ => known(i + 1, j - 2),
                    },
                    mode::D117 => match (i, j) {
                        (0, _) => average(above(j - 1), above(j)),
                        (1, 0) => smooth(left(0), above(-1), above(0)),
                        (1, _) => smooth(above(j - 2), above(j - 1), above(j)),
                        (2, 0) => smooth(above(-1), left(0), left(1)),
                        (_, 0) => smooth(left(i - 3), left(i - 2), left(i - 1)),
                        _ => known(i - 2, j - 1),
                    },
                    mode::D135 => match (i, j) {
                        (0, 0) => smooth(left(0), above(-1), above(0)),
                        (0, _) => smooth(above(j - 2), above(j - 1), above(j)),
                        (1, 0) => smooth(above(-1), left(0), left(1)),
                        (_, 0) => smooth(left(i - 2), left(i - 1), left(i)),
                        _ => known(i - 1, j - 1),
                    },
                    _ => match (i, j) {
                        (0, 0) => average(left(0), above(-1)),
                        (_, 0) => average(left(i - 1), left(i)),
                        (0, 1) => smooth(left(0), above(-1), above(0)),
                        (1, 1) => smooth(above(-1), left(0), left(1)),
                        (_, 1) => smooth(left(i - 2), left(i - 1), left(i)),
                        (0, _) => smooth(above(j - 3), above(j - 2), above(j - 1)),
                        _ => known(i - 1, j - 2),
                    },
                };
                pred[(i * n + j) as usize] = value;
            }
        }
        pred
    }

    #[test]
    fn directions_match_the_formulas() {
        for size in [4, 8, 16, 32] {
            let mut predictor = IntraPredictor::new(size, 12);
            let mut state = 7u32;
            let mut random = || {
                state = state.wrapping_mul(1103515245).wrapping_add(12345);
                (state >> 16) as u16 & 4095
            };
            predictor.above_mut().fill_with(&mut random);
            predictor.left_mut().fill_with(&mut random);
            predictor.corner = random();
            for mode in [mode::D207, mode::D117, mode::D135, mode::D153] {
                let mut output = vec![0; size * size];
                predictor.predict(mode, &mut output, size);
                assert_eq!(output, slow(&predictor, mode), "mode {mode}, size {size}");
            }
        }
    }

    #[test]
    fn averages() {
        let mut predictor = IntraPredictor::new(4, 8);
        predictor.above_mut().fill(10);
        predictor.left_mut().fill(21);
        for (above, left, expected) in
            [(false, false, 128), (true, false, 10), (false, true, 21), (true, true, 16)]
        {
            (predictor.have_above, predictor.have_left) = (above, left);
            let mut output = [0u16; 16];
            predictor.predict(mode::DC, &mut output, 4);
            assert_eq!(output, [expected; 16]);
        }
    }
}
