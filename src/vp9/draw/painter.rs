//! Predicting blocks and adding what the transforms give.

use super::{Drawing, Part, Scratch};
use crate::vp9::block::{BlockInfo, Mv, TxSize, NONE};
use crate::vp9::filter::Edges;
use crate::vp9::grid::Grid;
use crate::vp9::predict::inter::{
    mix, plane_mv, predict, Buffers, Motion, Placement, Source, MAX_SIZE,
};
use crate::vp9::predict::intra::IntraPredictor;
use crate::vp9::sample::Sample;
use crate::vp9::tile::{Plan, PlannedBlock, PlannedTransform, SUPERBLOCK};
use crate::vp9::transform::{Coefficients, Transform};

/// Space for predictions from other frames
pub(crate) struct Predictions<S> {
    buffers: Buffers<S>,
    /// The second prediction of a block, until it is mixed with the first
    second: Vec<S>,
}

impl<S: Sample> Default for Predictions<S> {
    fn default() -> Self {
        Predictions { buffers: Buffers::default(), second: vec![S::default(); MAX_SIZE * MAX_SIZE] }
    }
}

/// Makes the samples of a row of superblocks, before the loop filter.
pub(super) struct Painter<'a, S> {
    drawing: &'a Drawing<S>,
    /// The number of the row
    index: usize,
    planes: &'a mut [Grid<S>],
    predictions: &'a mut Predictions<S>,
    coefficients: &'a mut Coefficients,
    /// Notes about the blocks for the loop filter
    edges: &'a mut Grid<Edges>,
    /// How much of the line above the row is there, in units of 8 luma samples.
    known_above: usize,
}

/// Takes the first items from a list.
fn take<'a, T>(list: &mut &'a [T], count: usize) -> &'a [T] {
    let (first, rest) = list.split_at(count);
    *list = rest;
    first
}

impl<'a, S: Sample> Painter<'a, S> {
    pub fn new(
        drawing: &'a Drawing<S>,
        index: usize,
        planes: &'a mut [Grid<S>],
        Scratch { edges, bytes, words, coefficients }: &'a mut Scratch,
    ) -> Self {
        let predictions = S::choose(bytes, words);
        Painter { drawing, index, planes, predictions, coefficients, edges, known_above: 0 }
    }

    /// Makes the blocks of a tile.
    pub fn draw(&mut self, plan: &Plan) {
        let mut transforms = &plan.transforms[..];
        let mut coefficients = &plan.coefficients[..];
        let mut superblock = plan.columns.start;
        for block in &plan.blocks {
            let column = usize::from(block.column);
            if column >= superblock + SUPERBLOCK {
                self.finish_superblock(superblock, plan);
                superblock += SUPERBLOCK;
            }
            self.note_edges(block);
            let is_inter = block.info.is_inter();
            if is_inter {
                self.predict_inter(block);
            }
            for transform in take(&mut transforms, usize::from(block.transforms)) {
                if !is_inter {
                    self.predict_intra(block, transform, plan.columns.start);
                }
                if transform.count > 0 {
                    for coefficient in take(&mut coefficients, usize::from(transform.count)) {
                        self.coefficients.values[coefficient.position()] = coefficient.value();
                    }
                    self.add_transform(transform);
                }
            }
        }
        if !plan.columns.is_empty() {
            self.finish_superblock(superblock, plan);
        }
    }

    fn note_edges(&mut self, block: &PlannedBlock) {
        let Drawing { filter, header, .. } = self.drawing;
        if filter.is_used() {
            let edges = filter.edges(&block.info, header.color.layout.shifts());
            let (row, column) = (usize::from(block.row), usize::from(block.column));
            let end_row = (row + block.info.size.height8()).min(header.size.rows);
            let end_column = (column + block.info.size.width8()).min(header.size.columns);
            self.edges.fill(row..end_row, column..end_column, edges);
        }
    }

    /// Lets the row below use the last line of a superblock.
    fn finish_superblock(&self, column: usize, plan: &Plan) {
        let columns = column..(column + SUPERBLOCK).min(plan.columns.end);
        self.drawing.hand_over(Part::Line, self.index, self.planes, columns);
    }

    /// Adds the transformed coefficients.
    fn add_transform(&mut self, planned: &PlannedTransform) {
        let transform = Transform {
            size: planned.size,
            kind: planned.kind,
            lossless: self.drawing.header.quantization.is_lossless(),
            columns: usize::from(planned.columns),
            rows: usize::from(planned.rows),
            bit_depth: self.drawing.header.color.bit_depth,
        };
        let output = &mut self.planes[usize::from(planned.plane)];
        let stride = output.stride();
        let (row, column) = (usize::from(planned.row) * 4, usize::from(planned.column) * 4);
        transform.add(self.coefficients, output.tail_mut(row, column), stride);
    }

    /// Predicts the area of a transform from the samples around it. `first_column` is where the tile
    /// starts.
    fn predict_intra(
        &mut self,
        block: &PlannedBlock,
        transform: &PlannedTransform,
        first_column: usize,
    ) {
        let plane = usize::from(transform.plane);
        let (shift_x, shift_y) = self.drawing.shifts(plane);
        let (row, column) = (usize::from(transform.row), usize::from(transform.column));
        let size = transform.size.side();
        let (y, x) = (row * 4, column * 4);
        let frame = &self.drawing.header.size;
        let end_x = (frame.columns * 8) >> shift_x;
        let end_y = (frame.rows * 8) >> shift_y;
        let block_column = usize::from(block.column);
        let have_above = row > 0;
        let have_left = block_column > first_column || column > (2 * block_column) >> shift_x;

        // Only the smallest transforms look at the samples to the right of those above, and only
        // if they are above the same block.
        let block_end = ((2 * (block_column + block.info.size.width8())) >> shift_x) * 4;
        let has_more = transform.size == TxSize::T4x4 && x + size < block_end;
        let count = if has_more { 2 * size } else { size };
        let count = count.min(end_x - x);

        if have_above && row == (self.index * 2 * SUPERBLOCK) >> shift_y {
            // The line above belongs to another task.
            let end = ((x + count) << shift_x).div_ceil(8).min(frame.columns);
            if self.known_above < end {
                let known = self.known_above;
                self.known_above =
                    self.drawing.take(Part::Line, self.index, self.planes, known, end);
            }
        }

        let bit_depth = self.drawing.header.color.bit_depth;
        let base = 1 << (bit_depth - 1);
        let mut predictor = IntraPredictor::new(size, bit_depth);
        predictor.have_above = have_above;
        predictor.have_left = have_left;
        let samples = &self.planes[plane];
        let edge = predictor.above_mut();
        if have_above {
            let line = samples.row(y - 1, x..x + count);
            for (value, &sample) in edge.iter_mut().zip(line) {
                *value = sample.get();
            }
            edge[count..].fill(line[count - 1].get());
        } else {
            edge.fill(base - 1);
        }
        let edge = predictor.left_mut();
        if have_left {
            let count = size.min(end_y - y);
            let column = samples.tail(y, x - 1).iter().step_by(samples.stride());
            for (value, &sample) in edge[..count].iter_mut().zip(column) {
                *value = sample.get();
            }
            let last = edge[count - 1];
            edge[count..].fill(last);
        } else {
            edge.fill(base + 1);
        }
        predictor.corner = match (have_above, have_left) {
            (true, true) => samples[(y - 1, x - 1)].get(),
            (true, false) => base + 1,
            _ => base - 1,
        };
        let output = &mut self.planes[plane];
        let stride = output.stride();
        predictor.predict(transform.mode, output.tail_mut(y, x), stride);
    }

    /// Predicts all planes of a block from other frames.
    fn predict_inter(&mut self, block: &PlannedBlock) {
        let info = &block.info;
        let (row, column) = (usize::from(block.row) * 8, usize::from(block.column) * 8);
        let (width, height) = (info.size.width8() * 8, info.size.height8() * 8);
        let bit_depth = self.drawing.header.color.bit_depth;
        let placement = Placement { row, column, width, height, frame: &self.drawing.header.size };
        for (list, &reference) in info.references.iter().enumerate() {
            if reference == NONE {
                continue;
            }
            let picture = self.drawing.references[usize::from(reference)].as_deref();
            let picture = picture.expect("missing reference frames were found earlier");
            let scale = self.drawing.scales[usize::from(reference)];
            for (plane, output) in self.planes.iter_mut().enumerate() {
                let source = Source::new(picture, plane);
                let shifts = self.drawing.shifts(plane);
                let mut motion = Motion {
                    row: row >> shifts.1,
                    column: column >> shifts.0,
                    width: width >> shifts.0,
                    height: height >> shifts.1,
                    mv: (0, 0),
                    shifts,
                    scale,
                    filter: info.filter,
                };
                let stride = output.stride();
                let buffers = &mut self.predictions.buffers;
                let second = &mut self.predictions.second;
                let mut predict_part = |motion: &Motion| {
                    let output = output.tail_mut(motion.row, motion.column);
                    if list == 0 {
                        predict(&source, motion, bit_depth, buffers, output, stride);
                    } else {
                        let area = motion.width * motion.height;
                        predict(&source, motion, bit_depth, buffers, second, motion.width);
                        mix(&second[..area], output, stride, motion.width);
                    }
                };
                if !info.size.is_small() {
                    motion.mv = plane_mv(info.mvs[list][0], placement, shifts);
                    predict_part(&motion);
                    continue;
                }
                let (rows, columns) = (motion.height / 4, motion.width / 4);
                let (first_row, first_column) = (motion.row, motion.column);
                (motion.width, motion.height) = (4, 4);
                for index in 0..rows * columns {
                    motion.row = first_row + index / columns * 4;
                    motion.column = first_column + index % columns * 4;
                    motion.mv = plane_mv(part_mv(info, list, shifts, index), placement, shifts);
                    predict_part(&motion);
                }
            }
        }
    }
}

/// The motion of an area of 4x4 samples in a plane of a small block. Larger color planes have
/// averages of the parts that they cover.
fn part_mv(info: &BlockInfo, list: usize, shifts: (usize, usize), index: usize) -> Mv {
    let mvs = &info.mvs[list];
    let average = |parts: &[usize]| {
        let count = parts.len() as i32;
        // Rounded to the nearest number, and away from zero in the middle
        let divide = |sum: i32| ((sum + sum.signum() * (count / 2)) / count) as i16;
        Mv {
            row: divide(parts.iter().map(|&part| i32::from(mvs[part].row)).sum()),
            column: divide(parts.iter().map(|&part| i32::from(mvs[part].column)).sum()),
        }
    };
    match shifts {
        (0, 0) => mvs[index],
        (0, _) => average(&[index, index + 2]),
        // For the lower half this is not what one would expect, but it is how the format works.
        (_, 0) => average(&[index, index + 1]),
        _ => average(&[0, 1, 2, 3]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn averages_are_rounded_away_from_zero() {
        let mv = |row, column| Mv { row, column };
        let mut info = BlockInfo::default();
        info.mvs[0] = [mv(1, -1), mv(2, -2), mv(3, -3), mv(4, -4)];
        assert_eq!(part_mv(&info, 0, (0, 0), 2), mv(3, -3));
        assert_eq!(part_mv(&info, 0, (0, 1), 1), mv(3, -3));
        assert_eq!(part_mv(&info, 0, (1, 0), 1), mv(3, -3));
        assert_eq!(part_mv(&info, 0, (1, 1), 0), mv(3, -3));
    }
}
