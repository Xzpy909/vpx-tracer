//! Predicting blocks from other frames.

use super::modes::Motion;
use super::tables::SIX_TAPS;
use crate::frame::Samples;

/// The weights of six pixels in a row for each place between two of them. The place is in
/// eighths of a pixel after the third one.
pub type Filters = [[i16; 6]; 8];

/// The filters for version 0.
pub const SHARP: &Filters = &SIX_TAPS;

/// The filters for the other versions, which only use the two pixels next to the place.
pub const LINEAR: &Filters = &{
    let mut filters = [[0; 6]; 8];
    let mut i = 0;
    while i < 8 {
        filters[i][2] = 128 - 16 * i as i16;
        filters[i][3] = 16 * i as i16;
        i += 1;
    }
    filters
};

/// How many pixels the filters need before and after a block.
const BEFORE: usize = 2;
const AFTER: usize = 3;
/// The size of the largest block with the pixels around it.
const MAX_SIZE: usize = BEFORE + 16 + AFTER;

/// Predicts a block of `N` x `N` pixels at `x` and `y`. The motion is in eighths of a pixel of
/// this plane.
///
/// Outside of the reference frame, the pixels at its sides go on forever.
pub fn predict<const N: usize>(
    to: &mut Samples,
    from: &Samples,
    (x, y): (usize, usize),
    motion: Motion,
    filters: &Filters,
) {
    let at = y * to.stride + x;
    let to_rows = to.data[at..].chunks_mut(to.stride).take(N).map(first_mut::<N>);

    let (width, height) = (from.stride, from.data.len() / from.stride);
    // Where the block with the pixels around it starts
    let left = x as isize + isize::from(motion.x >> 3) - BEFORE as isize;
    let top = y as isize + isize::from(motion.y >> 3) - BEFORE as isize;
    let size = BEFORE + N + AFTER;
    let is_inside = |start: isize, end: usize| start >= 0 && start as usize + size <= end;
    let mut copy = [0; MAX_SIZE * MAX_SIZE];
    let (pixels, stride) = if is_inside(left, width) && is_inside(top, height) {
        (&from.data[top as usize * width + left as usize..], width)
    } else {
        copy_with_sides(&mut copy, from, (left, top), size);
        (&copy[..], MAX_SIZE)
    };

    let (across, down) = ((motion.x & 7) as usize, (motion.y & 7) as usize);
    let rows = pixels.chunks(stride);
    match (across, down) {
        (0, 0) => {
            for (to, row) in to_rows.zip(rows.skip(BEFORE)) {
                *to = *first(&row[BEFORE..]);
            }
        }
        (_, 0) => {
            for (to, row) in to_rows.zip(rows.skip(BEFORE)) {
                filter(to, neighbours(row), &filters[across]);
            }
        }
        (0, _) => {
            for (i, to) in to_rows.enumerate() {
                let lines = std::array::from_fn(|k| first(&pixels[(i + k) * stride + BEFORE..]));
                filter(to, lines, &filters[down]);
            }
        }
        _ => {
            let mut lines = [[0; N]; MAX_SIZE];
            for (line, row) in lines.iter_mut().zip(rows).take(size) {
                filter(line, neighbours(row), &filters[across]);
            }
            for (to, lines) in to_rows.zip(lines.windows(BEFORE + 1 + AFTER)) {
                filter(to, std::array::from_fn(|k| &lines[k]), &filters[down]);
            }
        }
    }
}

/// Copies a square whose top left corner is at `left` and `top`, which can be outside.
#[cold]
fn copy_with_sides(
    to: &mut [u16; MAX_SIZE * MAX_SIZE],
    from: &Samples,
    (left, top): (isize, isize),
    size: usize,
) {
    let (width, height) = (from.stride, from.data.len() / from.stride);
    for (y, to) in to.chunks_exact_mut(MAX_SIZE).take(size).enumerate() {
        let y = (top + y as isize).clamp(0, height as isize - 1) as usize;
        let row = &from.data[y * width..][..width];
        for (x, to) in to[..size].iter_mut().enumerate() {
            *to = row[(left + x as isize).clamp(0, width as isize - 1) as usize];
        }
    }
}

#[inline(always)]
fn first<const N: usize>(row: &[u16]) -> &[u16; N] {
    row.first_chunk().expect("rows are long enough")
}

#[inline(always)]
fn first_mut<const N: usize>(row: &mut [u16]) -> &mut [u16; N] {
    row.first_chunk_mut().expect("rows are long enough")
}

/// The six pixels around each place in a row, with all the first ones together and so on.
#[inline(always)]
fn neighbours<const N: usize>(row: &[u16]) -> [&[u16; N]; 6] {
    std::array::from_fn(|k| first(&row[k..]))
}

#[inline(always)]
fn filter<const N: usize>(to: &mut [u16; N], lines: [&[u16; N]; 6], weights: &[i16; 6]) {
    // The sums are between -8160 and 40800. With something added, they fit into 16 bits, and the
    // compiler can work on more of them at once.
    const ADDED: u16 = 64;
    let [a, b, c, d, e, f] = lines;
    let w = weights.map(|weight| weight as u16);
    for i in 0..N {
        let sum = (ADDED << 7)
            .wrapping_add(64)
            .wrapping_add(a[i].wrapping_mul(w[0]))
            .wrapping_add(b[i].wrapping_mul(w[1]))
            .wrapping_add(c[i].wrapping_mul(w[2]))
            .wrapping_add(d[i].wrapping_mul(w[3]))
            .wrapping_add(e[i].wrapping_mul(w[4]))
            .wrapping_add(f[i].wrapping_mul(w[5]));
        to[i] = ((sum >> 7) as i16 - ADDED as i16).clamp(0, 255) as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value at a place outside or between the pixels, calculated in the plain way.
    fn expected(from: &Samples, x: i32, y: i32, motion: Motion, filters: &Filters) -> u16 {
        let (width, height) = (from.stride as i32, (from.data.len() / from.stride) as i32);
        let apply = |weights: [i16; 6], values: [i32; 6]| {
            let sum: i32 = weights.iter().zip(values).map(|(&w, v)| i32::from(w) * v).sum();
            ((sum + 64) >> 7).clamp(0, 255)
        };
        let pixel = |x: i32, y: i32| {
            i32::from(from.data[(y.clamp(0, height - 1) * width + x.clamp(0, width - 1)) as usize])
        };
        let (x, y) = (x + i32::from(motion.x >> 3), y + i32::from(motion.y >> 3));
        let (across, down) = ((motion.x & 7) as usize, (motion.y & 7) as usize);
        let line = |y| apply(filters[across], [-2, -1, 0, 1, 2, 3].map(|i| pixel(x + i, y)));
        apply(filters[down], [-2, -1, 0, 1, 2, 3].map(|i| line(y + i))) as u16
    }

    fn check<const N: usize>(from: &Samples, at: (usize, usize), motion: Motion, f: &Filters) {
        let mut to = Samples { data: vec![999; from.data.len()], stride: from.stride };
        predict::<N>(&mut to, from, at, motion, f);
        for (i, &value) in to.data.iter().enumerate() {
            let (x, y) = (i % from.stride, i / from.stride);
            let is_inside = (at.0..at.0 + N).contains(&x) && (at.1..at.1 + N).contains(&y);
            let expected = match is_inside {
                true => expected(from, x as i32, y as i32, motion, f),
                false => 999,
            };
            assert_eq!(value, expected, "{N}x{N} at {at:?} with {motion:?}, pixel {x}, {y}");
        }
    }

    #[test]
    fn like_the_plain_way() {
        // Only the darkest and the brightest pixels, for the largest sums
        let data = (0..48 * 32u32).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 31) as u16 * 255);
        let from = Samples { data: data.collect(), stride: 48 };
        for filters in [SHARP, LINEAR] {
            for y in (-300..300).step_by(23).chain(0..8) {
                for x in (-420..420).step_by(29).chain(0..8) {
                    let motion = Motion { x, y };
                    check::<16>(&from, (16, 0), motion, filters);
                    check::<8>(&from, (8, 16), motion, filters);
                    check::<4>(&from, (44, 28), motion, filters);
                }
            }
        }
        for motion in [i16::MIN, i16::MAX] {
            check::<16>(&from, (16, 0), Motion { x: motion, y: motion }, SHARP);
        }
    }
}
