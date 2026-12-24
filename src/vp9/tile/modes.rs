//! Reading how blocks are predicted.

use super::references::Neighbors;
use super::{Block, Tile};
use crate::error::{DecodeError, Result};
use crate::vp9::block::{mode, BlockSize, Mv, TxSize, ALTREF, GOLDEN, LAST, NONE};
use crate::vp9::probabilities::{read_tree, tree, ReferenceMode, TxMode};
use crate::vp9::tables::intra_frame;

/// Vectors must be shorter than this in each direction.
const MV_LIMIT: i32 = 1 << 14;

impl Tile<'_> {
    /// Reads everything about a block except for its coefficients.
    pub(super) fn read_modes(&mut self, block: &mut Block) -> Result<()> {
        if self.frame.header.is_intra {
            self.read_intra_frame_modes(block);
            return Ok(());
        }
        self.read_inter_segment(block);
        let has_reference =
            self.frame.header.segmentation.feature(block.info.segment, |f| f.reference);
        block.info.skip = self.read_skip(block);
        let is_inter = match has_reference {
            Some(reference) => reference != NONE,
            None => {
                let context = self.neighbors(block).is_inter();
                let is_inter = self.r.read(self.frame.probabilities.is_inter[context]);
                self.counts.is_inter[context][usize::from(is_inter)] += 1;
                is_inter
            }
        };
        block.info.tx_size = self.read_tx_size(block, !block.info.skip || !is_inter);
        if is_inter {
            self.read_inter_modes(block, has_reference)
        } else {
            self.read_intra_modes(block);
            Ok(())
        }
    }

    fn neighbors(&self, block: &Block) -> Neighbors<'_> {
        let blocks = &self.output.blocks;
        Neighbors {
            above: (block.row > 0).then(|| &blocks[(block.row - 1, block.column)]),
            left: (block.column > self.columns.start)
                .then(|| &blocks[(block.row, block.column - 1)]),
        }
    }

    fn read_intra_frame_modes(&mut self, block: &mut Block) {
        if let Some(update) = &self.frame.header.segmentation.update {
            block.info.segment = read_tree(&mut self.r, &tree::SEGMENT, &update.tree) as u8;
        }
        block.info.skip = self.read_skip(block);
        block.info.tx_size = self.read_tx_size(block, true);
        let Neighbors { above, left } = self.neighbors(block);
        let above = above.map_or([mode::DC; 4], |block| block.modes);
        let left = left.map_or([mode::DC; 4], |block| block.modes);
        for (part, copies) in parts(block.info.size) {
            let modes = &block.info.modes;
            let above = if part < 2 { above[part + 2] } else { modes[part - 2] };
            let left = if part % 2 == 0 { left[part + 1] } else { modes[part - 1] };
            let probabilities = &intra_frame::Y_MODE[usize::from(above)][usize::from(left)];
            let mode = read_tree(&mut self.r, &tree::INTRA_MODE, probabilities) as u8;
            copies.iter().for_each(|&part| block.info.modes[part] = mode);
        }
        block.info.mode = block.info.modes[3];
        let probabilities = &intra_frame::UV_MODE[usize::from(block.info.mode)];
        block.info.uv_mode = read_tree(&mut self.r, &tree::INTRA_MODE, probabilities) as u8;
    }

    /// The modes of a block that is predicted within the frame, although others are not.
    fn read_intra_modes(&mut self, block: &mut Block) {
        const SIZE_GROUPS: [usize; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
        let p = self.frame.probabilities;
        let context = SIZE_GROUPS[block.info.size as usize];
        for (_, copies) in parts(block.info.size) {
            let mode = read_tree(&mut self.r, &tree::INTRA_MODE, &p.y_mode[context]);
            self.counts.y_mode[context][mode] += 1;
            copies.iter().for_each(|&part| block.info.modes[part] = mode as u8);
        }
        block.info.mode = block.info.modes[3];
        let context = usize::from(block.info.mode);
        let mode = read_tree(&mut self.r, &tree::INTRA_MODE, &p.uv_mode[context]);
        self.counts.uv_mode[context][mode] += 1;
        block.info.uv_mode = mode as u8;
    }

    fn read_inter_segment(&mut self, block: &mut Block) {
        let segmentation = &self.frame.header.segmentation;
        if !segmentation.enabled {
            return;
        }
        let Some(update) = &segmentation.update else {
            block.info.segment = self.predicted_segment(block);
            return;
        };
        if let Some(probabilities) = &update.prediction {
            let above = &mut self.above.segment_predicted[block.column..];
            let left = &mut self.left.segment_predicted[block.row % 8..];
            let context = usize::from(above[0]) + usize::from(left[0]);
            let is_predicted = self.r.read(probabilities[context]);
            let size = block.info.size;
            above.iter_mut().take(size.width8()).for_each(|value| *value = is_predicted);
            left.iter_mut().take(size.height8()).for_each(|value| *value = is_predicted);
            if is_predicted {
                block.info.segment = self.predicted_segment(block);
                return;
            }
        }
        block.info.segment = read_tree(&mut self.r, &tree::SEGMENT, &update.tree) as u8;
    }

    /// The smallest segment number that the area of the block had before.
    fn predicted_segment(&self, block: &Block) -> u8 {
        let Some(segments) = self.frame.previous_segments else { return 0 };
        let (rows, columns) = self.visible_area(block);
        rows.map(|row| segments.row(row, columns.clone()).iter().copied().min().unwrap_or(0))
            .min()
            .unwrap_or(0)
    }

    fn read_skip(&mut self, block: &Block) -> bool {
        if self.frame.header.segmentation.has_skip(block.info.segment) {
            return true;
        }
        let context = self.neighbors(block).skip();
        let skip = self.r.read(self.frame.probabilities.skip[context]);
        self.counts.skip[context][usize::from(skip)] += 1;
        skip
    }

    fn read_tx_size(&mut self, block: &Block, can_choose: bool) -> TxSize {
        let max = block.info.size.max_tx_size();
        if !can_choose || self.frame.settings.tx_mode != TxMode::Select || max == TxSize::T4x4 {
            return max.min(self.frame.settings.tx_mode.largest());
        }
        let Neighbors { above, left } = self.neighbors(block);
        let size =
            |block: &crate::vp9::block::BlockInfo| if block.skip { max } else { block.tx_size };
        let sum = match (above.map(size), left.map(size)) {
            (Some(above), Some(left)) => above as usize + left as usize,
            (Some(size), None) | (None, Some(size)) => 2 * size as usize,
            (None, None) => 2 * max as usize,
        };
        let context = usize::from(sum > max as usize);
        let (r, p) = (&mut self.r, self.frame.probabilities);
        let size;
        match max {
            TxSize::T8x8 => {
                size = read_tree(r, &tree::TX_8, &p.tx_8[context]);
                self.counts.tx_8[context][size] += 1;
            }
            TxSize::T16x16 => {
                size = read_tree(r, &tree::TX_16, &p.tx_16[context]);
                self.counts.tx_16[context][size] += 1;
            }
            _ => {
                size = read_tree(r, &tree::TX_32, &p.tx_32[context]);
                self.counts.tx_32[context][size] += 1;
            }
        }
        [TxSize::T4x4, TxSize::T8x8, TxSize::T16x16, TxSize::T32x32][size]
    }

    fn read_inter_modes(&mut self, block: &mut Block, reference: Option<u8>) -> Result<()> {
        block.info.references = match reference {
            Some(reference) => [reference, NONE],
            None => self.read_references(block),
        };
        let references = block.info.references;
        if references.iter().any(|&reference| !self.frame.is_usable[usize::from(reference)]) {
            return Err(DecodeError::Invalid("a reference frame has a size that is not allowed"));
        }
        let is_small = block.info.size.is_small();
        let context = self.mode_context(block);
        block.info.mode = mode::ZERO;
        if self.frame.header.segmentation.has_skip(block.info.segment) {
            if is_small {
                return Err(DecodeError::Invalid("a small block without motion"));
            }
        } else if !is_small {
            block.info.mode = self.read_inter_mode(context);
        }
        block.info.filter = match self.frame.header.filter {
            Some(filter) => filter,
            None => {
                let context = self.neighbors(block).filter();
                let p = &self.frame.probabilities.filter[context];
                let filter = read_tree(&mut self.r, &tree::FILTER, p);
                self.counts.filter[context][filter] += 1;
                filter as u8
            }
        };
        if !is_small && block.info.mode == mode::ZERO {
            return Ok(());
        }

        let lists = if block.info.is_compound() { 2 } else { 1 };
        let mut nearest = [[Mv::default(); 2]; 2];
        for (nearest, &reference) in nearest.iter_mut().zip(&references).take(lists) {
            *nearest = self.nearest_mvs(block, reference);
        }
        let best = nearest.map(|mvs| mvs[0]);
        for (part, copies) in parts(block.info.size) {
            if is_small {
                block.info.mode = self.read_inter_mode(context);
                if matches!(block.info.mode, mode::NEAREST | mode::NEAR) {
                    for (list, nearest) in nearest.iter_mut().enumerate().take(lists) {
                        *nearest = self.nearest_mvs_of_part(block, list, part);
                    }
                }
            }
            for (list, nearest) in nearest.iter().enumerate().take(lists) {
                let mv = match block.info.mode {
                    mode::NEAREST => nearest[0],
                    mode::NEAR => nearest[1],
                    mode::NEW => self.read_mv(best[list])?,
                    _ => Mv::default(),
                };
                copies.iter().for_each(|&part| block.info.mvs[list][part] = mv);
            }
        }
        Ok(())
    }

    fn read_inter_mode(&mut self, context: usize) -> u8 {
        let probabilities = &self.frame.probabilities.inter_mode[context];
        let mode = read_tree(&mut self.r, &tree::INTER_MODE, probabilities);
        self.counts.inter_mode[context][mode] += 1;
        mode::NEAREST + mode as u8
    }

    fn read_references(&mut self, block: &Block) -> [u8; 2] {
        let p = self.frame.probabilities;
        let compound = self.frame.header.compound_references();
        let compound = match (self.frame.settings.reference_mode, compound) {
            (ReferenceMode::Single, _) | (_, None) => None,
            (ReferenceMode::Compound, compound) => compound,
            (ReferenceMode::Select, Some(references)) => {
                let context = self.neighbors(block).is_compound(&references);
                let is_compound = self.r.read(p.compound[context]);
                self.counts.compound[context][usize::from(is_compound)] += 1;
                is_compound.then_some(references)
            }
        };
        if let Some(compound) = compound {
            let fixed = usize::from(self.frame.header.sign_bias[usize::from(compound.fixed)]);
            let context = self.neighbors(block).compound_reference(&compound, 1 - fixed);
            let choice = usize::from(self.r.read(p.compound_reference[context]));
            self.counts.compound_reference[context][choice] += 1;
            let mut references = [compound.fixed; 2];
            references[1 - fixed] = compound.variable[choice];
            return references;
        }
        let context = self.neighbors(block).is_not_last();
        let is_not_last = self.r.read(p.single_reference[context][0]);
        self.counts.single_reference[context][0][usize::from(is_not_last)] += 1;
        if !is_not_last {
            return [LAST, NONE];
        }
        let context = self.neighbors(block).is_not_golden();
        let is_not_golden = self.r.read(p.single_reference[context][1]);
        self.counts.single_reference[context][1][usize::from(is_not_golden)] += 1;
        [if is_not_golden { ALTREF } else { GOLDEN }, NONE]
    }

    /// Reads the difference to another vector, and adds it.
    fn read_mv(&mut self, best: Mv) -> Result<Mv> {
        let has_eighths = self.has_eighths(best);
        let joint = read_tree(&mut self.r, &tree::MV_JOINT, &self.frame.probabilities.mv.joint);
        self.counts.mv_joint[joint] += 1;
        let mut row = i32::from(best.row);
        let mut column = i32::from(best.column);
        if joint >= 2 {
            row += self.read_mv_component(0, has_eighths);
        }
        if joint % 2 == 1 {
            column += self.read_mv_component(1, has_eighths);
        }
        if row.abs() >= MV_LIMIT || column.abs() >= MV_LIMIT {
            return Err(DecodeError::Invalid("a motion vector is too long"));
        }
        Ok(Mv { row: row as i16, column: column as i16 })
    }

    fn read_mv_component(&mut self, component: usize, has_eighths: bool) -> i32 {
        let r = &mut self.r;
        let p = &self.frame.probabilities.mv.components[component];
        let counts = &mut self.counts.mv_components[component];
        let is_negative = r.read(p.sign);
        counts.sign[usize::from(is_negative)] += 1;
        let class = read_tree(r, &tree::MV_CLASS, &p.class);
        counts.class[class] += 1;
        let mut integer = 0;
        let (fraction, eighth);
        if class == 0 {
            integer = usize::from(r.read(p.small));
            counts.small[integer] += 1;
            fraction = read_tree(r, &tree::MV_FRACTION, &p.small_fraction[integer]);
            counts.small_fraction[integer][fraction] += 1;
            eighth = !has_eighths || r.read(p.small_eighth);
            counts.small_eighth[usize::from(eighth)] += 1;
        } else {
            for (i, (&p, counts)) in p.bits.iter().zip(&mut counts.bits).enumerate().take(class) {
                let bit = usize::from(r.read(p));
                counts[bit] += 1;
                integer |= bit << i;
            }
            integer += 1 << class;
            fraction = read_tree(r, &tree::MV_FRACTION, &p.fraction);
            counts.fraction[fraction] += 1;
            eighth = !has_eighths || r.read(p.eighth);
            counts.eighth[usize::from(eighth)] += 1;
        }
        let value = (integer << 3 | fraction << 1 | usize::from(eighth)) as i32 + 1;
        if is_negative {
            -value
        } else {
            value
        }
    }
}

/// The parts of a block that have modes of their own. Each one covers some of the four quarters.
fn parts(size: BlockSize) -> impl Iterator<Item = (usize, &'static [usize])> {
    let parts: &[&[usize]] = match size {
        BlockSize::B4x4 => &[&[0], &[1], &[2], &[3]],
        BlockSize::B4x8 => &[&[0, 2], &[1, 3]],
        BlockSize::B8x4 => &[&[0, 1], &[2, 3]],
        _ => &[&[0, 1, 2, 3]],
    };
    parts.iter().map(|copies| (copies[0], *copies))
}
