//! Smoothing the edges between blocks.

use crate::frame::Samples;

/// How strongly to filter the edges of a macroblock.
#[derive(Clone, Copy, Default)]
pub struct Strength {
    /// The overall level. Zero turns the filter off.
    pub level: u8,
    /// The largest difference between neighbours inside a block that still counts as smooth.
    pub interior: u8,
    /// A step above this next to the edge counts as detail that has to stay.
    pub detail: u8,
    /// Whether to filter the edges of the 4x4 blocks inside as well.
    pub inner_edges: bool,
}

impl Strength {
    pub fn new(level: u8, sharpness: u8, is_key_frame: bool, inner_edges: bool) -> Self {
        let mut interior = level;
        if sharpness > 0 {
            interior >>= if sharpness > 4 { 2 } else { 1 };
            interior = interior.min(9 - sharpness);
        }
        let detail = match (level, is_key_frame) {
            (40.., true) => 2,
            (40.., false) => 3,
            (20.., false) => 2,
            (15.., _) => 1,
            _ => 0,
        };
        Strength { level, interior: interior.max(1), detail, inner_edges }
    }
}

/// The thresholds for one kind of edge.
#[derive(Clone, Copy)]
struct Limits {
    edge: i16,
    interior: i16,
    /// A step above this next to the edge counts as detail that has to stay.
    detail: i16,
}

/// Limits the value to the range of a signed byte.
#[inline(always)]
fn signed(x: i16) -> i16 {
    x.clamp(-128, 127)
}

#[inline(always)]
fn pixel(x: i16) -> u16 {
    x.clamp(0, 255) as u16
}

#[inline(always)]
fn is_step_small(p1: i16, p0: i16, q0: i16, q1: i16, limits: Limits) -> bool {
    4 * (p0 - q0).abs() + (p1 - q1).abs() <= limits.edge
}

/// How far to move the pixel after the edge back, and the one before it forward.
#[inline(always)]
fn narrow_steps(a: i16) -> (i16, i16) {
    (((a + 4) >> 3).clamp(-16, 15), ((a + 3) >> 3).clamp(-16, 15))
}

/// Filters across an edge at `N` places, given the lines of pixels parallel to it: four on each
/// side. The first and the last line never change.
///
/// Everything is computed for every place and then selected, so that the compiler can use
/// vector instructions.
#[inline]
fn filter_normal<const N: usize>(lines: &mut [[u16; N]; 8], limits: Limits, is_outer: bool) {
    let [l0, l1, l2, l3, l4, l5, l6, l7] = lines;
    for i in 0..N {
        let [p3, p2, p1, p0] = [l0[i], l1[i], l2[i], l3[i]].map(|p| p as i16);
        let [q0, q1, q2, q3] = [l4[i], l5[i], l6[i], l7[i]].map(|p| p as i16);
        let is_flat = |a: i16, b: i16| (a - b).abs() <= limits.interior;
        let is_smooth = is_flat(p3, p2)
            & is_flat(p2, p1)
            & is_flat(p1, p0)
            & is_flat(q3, q2)
            & is_flat(q2, q1)
            & is_flat(q1, q0)
            & is_step_small(p1, p0, q0, q1, limits);
        let has_detail = ((p1 - p0).abs() > limits.detail) | ((q1 - q0).abs() > limits.detail);

        let step = 3 * (q0 - p0);
        let step_with_sides = step + signed(p1 - q1);
        // How much to move the three pixels on each side, from the edge outwards.
        let (narrow_q, narrow_p) = narrow_steps(step_with_sides);
        let (wide_q, wide_p) = if is_outer {
            let a = signed(step_with_sides);
            let steps = [27, 18, 9].map(|weight| (weight * a + 63) >> 7);
            (steps, steps)
        } else {
            let (to_q, to_p) = narrow_steps(step);
            let outside = (to_q + 1) >> 1;
            ([to_q, outside, 0], [to_p, outside, 0])
        };
        let choose = |narrow: i16, wide: i16| {
            let step = if has_detail { narrow } else { wide };
            if is_smooth {
                step
            } else {
                0
            }
        };
        l1[i] = pixel(p2 + choose(0, wide_p[2]));
        l2[i] = pixel(p1 + choose(0, wide_p[1]));
        l3[i] = pixel(p0 + choose(narrow_p, wide_p[0]));
        l4[i] = pixel(q0 - choose(narrow_q, wide_q[0]));
        l5[i] = pixel(q1 - choose(0, wide_q[1]));
        l6[i] = pixel(q2 - choose(0, wide_q[2]));
    }
}

/// Like [`filter_normal`], but with a simpler rule, two lines on each side and changes to the
/// two lines at the edge only.
#[inline]
fn filter_simple<const N: usize>(lines: &mut [[u16; N]; 4], limits: Limits) {
    let [l0, l1, l2, l3] = lines;
    for i in 0..N {
        let [p1, p0, q0, q1] = [l0[i], l1[i], l2[i], l3[i]].map(|p| p as i16);
        let (to_q, to_p) = narrow_steps(3 * (q0 - p0) + signed(p1 - q1));
        let is_smooth = is_step_small(p1, p0, q0, q1, limits);
        l1[i] = pixel(p0 + if is_smooth { to_p } else { 0 });
        l2[i] = pixel(q0 - if is_smooth { to_q } else { 0 });
    }
}

/// Runs a filter over the edge to the left of `x`, with `L / 2` pixels on each side, for `N` rows
/// from `y`.
#[inline]
fn vertical_edge<const N: usize, const L: usize>(
    plane: &mut Samples,
    (x, y): (usize, usize),
    filter: impl Fn(&mut [[u16; N]; L]),
) {
    let start = y * plane.stride + x - L / 2;
    let mut lines = [[0; N]; L];
    let rows = plane.data[start..].chunks(plane.stride);
    for (i, row) in rows.take(N).enumerate() {
        for (line, &p) in lines.iter_mut().zip(&row[..L]) {
            line[i] = p;
        }
    }
    filter(&mut lines);
    let rows = plane.data[start..].chunks_mut(plane.stride);
    for (i, row) in rows.take(N).enumerate() {
        for (line, p) in lines.iter().zip(&mut row[..L]) {
            *p = line[i];
        }
    }
}

/// Runs a filter over the edge above `y`, with `L / 2` pixels on each side, for `N` columns from
/// `x`.
#[inline]
fn horizontal_edge<const N: usize, const L: usize>(
    plane: &mut Samples,
    (x, y): (usize, usize),
    filter: impl Fn(&mut [[u16; N]; L]),
) {
    let start = (y - L / 2) * plane.stride + x;
    let mut lines = [[0; N]; L];
    let rows = plane.data[start..].chunks(plane.stride);
    for (line, row) in lines.iter_mut().zip(rows) {
        line.copy_from_slice(&row[..N]);
    }
    filter(&mut lines);
    let rows = plane.data[start..].chunks_mut(plane.stride);
    for (line, row) in lines.iter().zip(rows) {
        row[..N].copy_from_slice(line);
    }
}

/// The thresholds inside a macroblock and at its sides.
fn limits(strength: Strength) -> (Limits, Limits) {
    let level = i16::from(strength.level);
    let interior = i16::from(strength.interior);
    let inner = Limits {
        edge: 2 * (2 * level + interior) + 1,
        interior,
        detail: i16::from(strength.detail),
    };
    let outer = Limits { edge: inner.edge + 8, ..inner };
    (inner, outer)
}

/// Filters the edges of a macroblock in one plane, where it has `N` pixels on each side.
fn filter_plane<const N: usize>(plane: &mut Samples, mb_x: usize, mb_y: usize, strength: Strength) {
    let (inner, outer) = limits(strength);
    let (x, y) = (mb_x * N, mb_y * N);
    let offsets = || (4..N).step_by(4).filter(|_| strength.inner_edges);
    if mb_x > 0 {
        vertical_edge::<N, 8>(plane, (x, y), |l| filter_normal(l, outer, true));
    }
    for offset in offsets() {
        vertical_edge::<N, 8>(plane, (x + offset, y), |l| filter_normal(l, inner, false));
    }
    if mb_y > 0 {
        horizontal_edge::<N, 8>(plane, (x, y), |l| filter_normal(l, outer, true));
    }
    for offset in offsets() {
        horizontal_edge::<N, 8>(plane, (x, y + offset), |l| filter_normal(l, inner, false));
    }
}

/// Filters all the edges of a macroblock in the three planes.
pub fn filter_normally(planes: &mut [Samples; 3], mb_x: usize, mb_y: usize, strength: Strength) {
    let [luma, u, v] = planes;
    filter_plane::<16>(luma, mb_x, mb_y, strength);
    filter_plane::<8>(u, mb_x, mb_y, strength);
    filter_plane::<8>(v, mb_x, mb_y, strength);
}

/// Filters the edges of a macroblock in the luma plane only, with a simpler rule.
pub fn filter_simply(luma: &mut Samples, mb_x: usize, mb_y: usize, strength: Strength) {
    let (inner, outer) = limits(strength);
    let (x, y) = (mb_x * 16, mb_y * 16);
    let offsets = || [4, 8, 12].into_iter().filter(|_| strength.inner_edges);
    if mb_x > 0 {
        vertical_edge::<16, 4>(luma, (x, y), |l| filter_simple(l, outer));
    }
    for offset in offsets() {
        vertical_edge::<16, 4>(luma, (x + offset, y), |l| filter_simple(l, inner));
    }
    if mb_y > 0 {
        horizontal_edge::<16, 4>(luma, (x, y), |l| filter_simple(l, outer));
    }
    for offset in offsets() {
        horizontal_edge::<16, 4>(luma, (x, y + offset), |l| filter_simple(l, inner));
    }
}
