//! Turns the modes and coefficients into pixels.

use super::header::{FilterHeader, FrameHeader};
use super::inter::{self, Filters};
use super::intra::{
    load_edges, load_top_right, predict, predict_block, store_block, Mode, Workspace, ORIGIN,
    STRIDE,
};
use super::loop_filter::{filter_normally, filter_simply, Strength};
use super::modes::{Macroblock, Motion, Prediction};
use super::residual::{Residual, Residuals};
use crate::frame::{Picture, Samples};
use std::sync::Arc;

/// A frame that is being drawn.
pub struct Drawing<'a> {
    planes: [Samples; 3],
    /// The last, the golden and the alternate frame. Key frames have none.
    references: Option<&'a [Arc<Picture>; 3]>,
    filters: &'static Filters,
    /// Whether chroma motion is rounded to whole pixels.
    has_whole_chroma_motion: bool,
    is_key_frame: bool,
    filter: FilterHeader,
    /// How to filter the macroblocks of this row and the one before.
    strengths: Vec<Strength>,
    last_strengths: Vec<Strength>,
}

impl<'a> Drawing<'a> {
    pub fn new(
        planes: [Samples; 3],
        references: Option<&'a [Arc<Picture>; 3]>,
        header: &FrameHeader,
        version: u8,
    ) -> Self {
        Drawing {
            planes,
            references,
            filters: if version == 0 { inter::SHARP } else { inter::LINEAR },
            has_whole_chroma_motion: version == 3,
            is_key_frame: header.inter.is_none(),
            filter: header.filter,
            strengths: Vec::new(),
            last_strengths: Vec::new(),
        }
    }

    /// Draws a macroblock, without the loop filter.
    pub fn draw(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        macroblock: &Macroblock,
        residuals: Option<&Residuals>,
    ) {
        match &macroblock.prediction {
            Prediction::Whole(luma, chroma) => {
                let mut work: Workspace = [0; 17 * STRIDE];
                let (x, y) = (mb_x * 16, mb_y * 16);
                load_edges(&mut work, &self.planes[0], x, y, 16);
                predict(&mut work, 16, *luma, mb_y > 0, mb_x > 0);
                if let Some(residuals) = residuals {
                    add_blocks(&residuals[..16], &mut work[ORIGIN..], STRIDE, 4);
                }
                store_block(&work, &mut self.planes[0], x, y, 16);
                self.draw_chroma(mb_x, mb_y, *chroma, residuals);
            }
            Prediction::Blocks(modes, chroma) => {
                let mut work: Workspace = [0; 17 * STRIDE];
                let (x, y) = (mb_x * 16, mb_y * 16);
                load_edges(&mut work, &self.planes[0], x, y, 16);
                load_top_right(&mut work, &self.planes[0], x, y);
                for (i, &mode) in modes.iter().enumerate() {
                    let at = ORIGIN + (i / 4 * STRIDE + i % 4) * 4;
                    predict_block(&mut work, at, mode);
                    if let Some(residuals) = residuals {
                        residuals[i].add_to(&mut work[at..], STRIDE);
                    }
                }
                store_block(&work, &mut self.planes[0], x, y, 16);
                self.draw_chroma(mb_x, mb_y, *chroma, residuals);
            }
            Prediction::Still => {
                self.predict_whole(mb_x, mb_y, macroblock, Motion::ZERO);
                self.add_residuals(mb_x, mb_y, residuals);
            }
            Prediction::Moved(motion) => {
                self.predict_whole(mb_x, mb_y, macroblock, *motion);
                self.add_residuals(mb_x, mb_y, residuals);
            }
            Prediction::Split(motion, has_quarters) => {
                self.predict_split(mb_x, mb_y, macroblock, motion, *has_quarters);
                self.add_residuals(mb_x, mb_y, residuals);
            }
        }

        if self.filter.level > 0 {
            let segment = usize::from(macroblock.segment);
            let reference = usize::from(macroblock.reference);
            let level = self.filter.levels[segment][reference][macroblock.filter_mode()];
            let inner_edges = residuals.is_some() || !macroblock.has_luma_dc();
            let sharpness = self.filter.sharpness;
            self.strengths.push(Strength::new(level, sharpness, self.is_key_frame, inner_edges));
        }
    }

    fn draw_chroma(&mut self, mb_x: usize, mb_y: usize, mode: Mode, residuals: Option<&Residuals>) {
        let (x, y) = (mb_x * 8, mb_y * 8);
        for (channel, plane) in self.planes[1..].iter_mut().enumerate() {
            let mut work: Workspace = [0; 17 * STRIDE];
            load_edges(&mut work, plane, x, y, 8);
            predict(&mut work, 8, mode, mb_y > 0, mb_x > 0);
            if let Some(residuals) = residuals {
                let blocks = &residuals[16 + 4 * channel..][..4];
                add_blocks(blocks, &mut work[ORIGIN..], STRIDE, 2);
            }
            store_block(&work, plane, x, y, 8);
        }
    }

    /// Predicts a block of one plane from the reference frame of the macroblock.
    fn predict<const N: usize>(
        &mut self,
        macroblock: &Macroblock,
        plane: usize,
        at: (usize, usize),
        motion: Motion,
    ) {
        let references = self.references.expect("only frames with references have motion");
        let from = &references[usize::from(macroblock.reference) - 1].planes[plane];
        inter::predict::<N>(&mut self.planes[plane], from, at, motion, self.filters);
    }

    fn predict_whole(&mut self, mb_x: usize, mb_y: usize, macroblock: &Macroblock, luma: Motion) {
        self.predict::<16>(macroblock, 0, (mb_x * 16, mb_y * 16), luma);
        // The color planes are half as large. Luma motion is always even, so this is exact.
        let chroma = self.round_chroma([luma.x, luma.y].map(|v| i32::from(v) / 2));
        for plane in [1, 2] {
            self.predict::<8>(macroblock, plane, (mb_x * 8, mb_y * 8), chroma);
        }
    }

    fn predict_split(
        &mut self,
        mb_x: usize,
        mb_y: usize,
        macroblock: &Macroblock,
        motion: &[Motion; 16],
        has_quarters: bool,
    ) {
        let (x, y) = (mb_x * 16, mb_y * 16);
        if has_quarters {
            for i in [0, 2, 8, 10] {
                let at = (x + i % 4 * 4, y + i / 4 * 4);
                self.predict::<8>(macroblock, 0, at, motion[i]);
            }
        } else {
            for (i, &motion) in motion.iter().enumerate() {
                let at = (x + i % 4 * 4, y + i / 4 * 4);
                self.predict::<4>(macroblock, 0, at, motion);
            }
        }
        for (i, first) in [0, 2, 8, 10].into_iter().enumerate() {
            // The average of the four blocks of luma that cover the same area
            let blocks = [0, 1, 4, 5].map(|offset| motion[first + offset]);
            let average = |sum: i32| (sum + if sum < 0 { -4 } else { 4 }) / 8;
            let motion = self.round_chroma([
                average(blocks.iter().map(|motion| i32::from(motion.x)).sum()),
                average(blocks.iter().map(|motion| i32::from(motion.y)).sum()),
            ]);
            let at = (mb_x * 8 + i % 2 * 4, mb_y * 8 + i / 2 * 4);
            for plane in [1, 2] {
                self.predict::<4>(macroblock, plane, at, motion);
            }
        }
    }

    fn round_chroma(&self, motion: [i32; 2]) -> Motion {
        let mask = if self.has_whole_chroma_motion { !7 } else { !0 };
        let [x, y] = motion.map(|v| (v & mask) as i16);
        Motion { y, x }
    }

    fn add_residuals(&mut self, mb_x: usize, mb_y: usize, residuals: Option<&Residuals>) {
        let Some(residuals) = residuals else { return };
        let (luma, chroma) = residuals.split_at(16);
        let [y_plane, u_plane, v_plane] = &mut self.planes;
        let at = (mb_y * y_plane.stride + mb_x) * 16;
        add_blocks(luma, &mut y_plane.data[at..], y_plane.stride, 4);
        for (plane, blocks) in [u_plane, v_plane].into_iter().zip(chroma.chunks_exact(4)) {
            let at = (mb_y * plane.stride + mb_x) * 8;
            add_blocks(blocks, &mut plane.data[at..], plane.stride, 2);
        }
    }

    /// Filters the row before this one. This row cannot be filtered yet, because the next one is
    /// predicted from the pixels before the filter.
    pub fn finish_row(&mut self, mb_y: usize) {
        if mb_y > 0 {
            self.filter_row(mb_y - 1);
        }
        std::mem::swap(&mut self.strengths, &mut self.last_strengths);
        self.strengths.clear();
    }

    /// Finishes the last row, and gives the planes.
    pub fn finish(mut self, rows: usize) -> [Samples; 3] {
        self.filter_row(rows - 1);
        self.planes
    }

    fn filter_row(&mut self, mb_y: usize) {
        for (mb_x, &strength) in self.last_strengths.iter().enumerate() {
            if strength.level == 0 {
                continue;
            }
            if self.filter.is_simple {
                filter_simply(&mut self.planes[0], mb_x, mb_y, strength);
            } else {
                filter_normally(&mut self.planes, mb_x, mb_y, strength);
            }
        }
    }
}

/// Adds the differences of 4x4 blocks to the pixels, with `wide` blocks in a row.
fn add_blocks(blocks: &[Residual], pixels: &mut [u16], stride: usize, wide: usize) {
    for (i, block) in blocks.iter().enumerate() {
        block.add_to(&mut pixels[(i / wide * stride + i % wide) * 4..], stride);
    }
}
