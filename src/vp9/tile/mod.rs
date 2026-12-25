//! Reading tiles, the parts of a frame that are stored on their own.
//!
//! This finds out everything about the blocks. Their samples are made later, by `draw`.
//!
//! All positions called `row` and `column` are in units of 8 luma samples and start at the corner
//! of the frame, unless a comment says something else.

mod candidates;
mod coefficients;
mod modes;
mod plan;
mod references;

use super::block::{mode, BlockInfo, BlockSize, TxSize};
use super::grid::Grid;
use super::header::{FrameHeader, MAX_SEGMENTS};
use super::pool::Queue;
use super::probabilities::{read_tree, tree, CompressedHeader, Counts, Probabilities};
use super::tables::{intra_frame, quantizer};
use super::transform::TxType;
use crate::bool_reader::BoolReader;
use crate::error::{DecodeError, Result};
use coefficients::{Settings, Sizes};
pub(crate) use plan::{Plan, PlannedBlock, PlannedTransform};
use std::ops::Range;

/// The width and height of a superblock in units of 8 luma samples.
pub(crate) const SUPERBLOCK: usize = 8;

/// What all tiles of a frame have in common.
pub(crate) struct FrameContext<'a> {
    pub header: &'a FrameHeader,
    pub settings: CompressedHeader,
    pub probabilities: &'a Probabilities,
    /// The segments of the blocks in earlier frames.
    pub previous_segments: Option<&'a Grid<u8>>,
    /// The blocks of the last frame, if they help to guess motion vectors.
    pub previous_blocks: Option<&'a Grid<BlockInfo>>,
    /// Which reference frames blocks can use, by their numbers.
    pub is_usable: [bool; 4],
}

/// What the tiles of a frame say about its blocks.
pub(crate) struct Decoded {
    /// The block at each place.
    pub blocks: Grid<BlockInfo>,
    /// The segments of all blocks, if the frame has new ones.
    pub segments: Option<Grid<u8>>,
    /// For each row of superblocks, the blocks of all tiles from left to right.
    pub plans: Vec<Vec<Plan>>,
    pub counts: Box<Counts>,
}

/// What the blocks above leave behind for the next ones, for the whole width of the frame.
struct Above {
    /// Whether there are coefficients, for each 4 samples of a plane.
    has_coefficients: [Vec<bool>; 3],
    /// How large the blocks are, as a number with fewer bits for larger ones.
    sizes: Vec<u8>,
    /// Whether the segment was the predicted one.
    segment_predicted: Vec<bool>,
}

/// The same for the blocks to the left, within a superblock.
#[derive(Default)]
struct Left {
    has_coefficients: [[bool; 2 * SUPERBLOCK]; 3],
    sizes: [u8; SUPERBLOCK],
    segment_predicted: [bool; SUPERBLOCK],
}

/// The state while reading a tile.
struct Tile<'a> {
    frame: &'a FrameContext<'a>,
    columns: Range<usize>,
    /// How much smaller the color planes are, as powers of two.
    shifts: (usize, usize),
    /// The step sizes of luma and color coefficients in each segment, for the first coefficient
    /// and the others.
    steps: &'a [[[i32; 2]; 2]; MAX_SEGMENTS],
    r: BoolReader<'a>,
    counts: &'a mut Counts,
    output: &'a mut Decoded,
    above: &'a mut Above,
    left: Left,
    plan: Plan,
    coefficient_sizes: Sizes,
}

/// A block while it is read.
struct Block {
    row: usize,
    column: usize,
    info: BlockInfo,
}

/// Which rows or columns belong to a tile.
fn tile_range(index: usize, length: usize, count_log2: u32) -> Range<usize> {
    let superblocks = length.div_ceil(SUPERBLOCK);
    let start = |index: usize| (((index * superblocks) >> count_log2) * SUPERBLOCK).min(length);
    start(index)..start(index + 1)
}

fn quantizer_steps(header: &FrameHeader) -> [[[i32; 2]; 2]; MAX_SEGMENTS] {
    let quantization = &header.quantization;
    let table = usize::from((header.color.bit_depth - 8) / 2);
    std::array::from_fn(|segment| {
        let base = quantization.base_index;
        let index = i32::from(header.segmentation.quantizer_index(segment as u8, base));
        let step = |table: &[u16; 256], delta: i8| {
            i32::from(table[(index + i32::from(delta)).clamp(0, 255) as usize])
        };
        let (dc, ac) = (&quantizer::DC[table], &quantizer::AC[table]);
        [
            [step(dc, quantization.luma_dc), step(ac, 0)],
            [step(dc, quantization.chroma_dc), step(ac, quantization.chroma_ac)],
        ]
    })
}

/// Reads all tiles of a frame.
pub(crate) fn decode_tiles(
    mut data: &[u8],
    frame: &FrameContext,
    blocks: Grid<BlockInfo>,
    queue: &Queue,
) -> Result<Decoded> {
    let header = frame.header;
    let size = &header.size;
    let updates_segments = header.segmentation.update.is_some();
    let superblock_rows = size.rows.div_ceil(SUPERBLOCK);
    let mut output = Decoded {
        blocks,
        segments: updates_segments.then(|| Grid::new(0..size.rows, 0..size.columns, 0)),
        plans: (0..superblock_rows).map(|_| Vec::new()).collect(),
        counts: Box::default(),
    };
    let mut counts = Box::<Counts>::default();
    let width = size.columns.next_multiple_of(SUPERBLOCK);
    let mut above = Above {
        has_coefficients: [0; 3].map(|_| vec![false; 2 * width]),
        sizes: vec![0; width],
        segment_predicted: vec![false; width],
    };
    let steps = quantizer_steps(header);
    let (tile_columns, tile_rows) = (1 << header.tile_columns_log2, 1 << header.tile_rows_log2);
    for tile_row in 0..tile_rows {
        let rows = tile_range(tile_row, size.rows, header.tile_rows_log2);
        for tile_column in 0..tile_columns {
            let is_last = tile_row + 1 == tile_rows && tile_column + 1 == tile_columns;
            let tile_data = if is_last { data } else { take_tile(&mut data)? };
            let mut r = BoolReader::new(tile_data);
            if r.read_flag() {
                return Err(DecodeError::Invalid("a tile does not start as it should"));
            }
            let mut tile = Tile {
                frame,
                columns: tile_range(tile_column, size.columns, header.tile_columns_log2),
                shifts: header.color.layout.shifts(),
                steps: &steps,
                r,
                counts: &mut counts,
                output: &mut output,
                above: &mut above,
                left: Left::default(),
                plan: Plan::default(),
                coefficient_sizes: [0; 1024],
            };
            tile.decode(rows.clone(), queue)?;
        }
    }
    output.counts = counts;
    Ok(output)
}

/// Splits off the first tile. Its size comes before it.
fn take_tile<'a>(data: &mut &'a [u8]) -> Result<&'a [u8]> {
    const ERROR: DecodeError = DecodeError::Invalid("a tile is cut off");
    let (size, rest) = data.split_first_chunk::<4>().ok_or(ERROR)?;
    let (tile, rest) = rest.split_at_checked(u32::from_be_bytes(*size) as usize).ok_or(ERROR)?;
    *data = rest;
    Ok(tile)
}

impl Tile<'_> {
    fn decode(&mut self, rows: Range<usize>, queue: &Queue) -> Result<()> {
        for row in rows.step_by(SUPERBLOCK) {
            self.plan = queue.plan();
            self.plan.columns = self.columns.clone();
            self.left = Left::default();
            for column in self.columns.clone().step_by(SUPERBLOCK) {
                self.decode_partition(row, column, 3)?;
            }
            if self.r.is_overrun() {
                return Err(DecodeError::Invalid("a tile is cut off"));
            }
            let plan = std::mem::take(&mut self.plan);
            self.output.plans[row / SUPERBLOCK].push(plan);
        }
        Ok(())
    }

    /// Reads how a square is divided into blocks, and the blocks. The square has `1 << log2` units
    /// on each side.
    fn decode_partition(&mut self, row: usize, column: usize, log2: usize) -> Result<()> {
        let header = self.frame.header;
        if row >= header.size.rows || column >= header.size.columns {
            return Ok(());
        }
        let length = 1 << log2;
        let half = length >> 1;
        let (has_rows, has_columns) =
            (row + half < header.size.rows, column + half < header.size.columns);

        let left_row = row % SUPERBLOCK;
        let is_divided = |sizes: &[u8]| {
            let bits = sizes[..length].iter().fold(0, |bits, size| bits | size);
            usize::from(bits >> (3 - log2) & 1)
        };
        let above = is_divided(&self.above.sizes[column..]);
        let left = is_divided(&self.left.sizes[left_row..]);
        let context = log2 * 4 + left * 2 + above;
        let probabilities = match header.is_intra {
            true => &intra_frame::PARTITION[context],
            false => &self.frame.probabilities.partition[context],
        };
        let partition = match (has_rows, has_columns) {
            (true, true) => read_tree(&mut self.r, &tree::PARTITION, probabilities),
            (false, true) => 1 + 2 * usize::from(self.r.read(probabilities[1])),
            (true, false) => 2 + usize::from(self.r.read(probabilities[2])),
            (false, false) => 3,
        };
        self.counts.partition[context][partition] += 1;

        // The logarithms of the width and height in samples
        let (whole, part) = (log2 + 3, log2 + 2);
        let (width, height) =
            [(whole, whole), (whole, part), (part, whole), (part, part)][partition];
        let size = BlockSize::from_log2(width, height).expect("blocks are nearly square");
        if log2 > 0 || partition == 0 {
            // Color planes can have fewer samples in one direction, but not very narrow blocks.
            let (shift_x, shift_y) = self.shifts;
            if !size.is_small() && BlockSize::from_log2(width - shift_x, height - shift_y).is_none()
            {
                return Err(DecodeError::Invalid("a block is too narrow"));
            }
        }
        match partition {
            _ if log2 == 0 => self.decode_block(row, column, size)?,
            0 => self.decode_block(row, column, size)?,
            1 => {
                self.decode_block(row, column, size)?;
                if has_rows {
                    self.decode_block(row + half, column, size)?;
                }
            }
            2 => {
                self.decode_block(row, column, size)?;
                if has_columns {
                    self.decode_block(row, column + half, size)?;
                }
            }
            _ => {
                for (y, x) in [(0, 0), (0, half), (half, 0), (half, half)] {
                    self.decode_partition(row + y, column + x, log2 - 1)?;
                }
                return Ok(());
            }
        }
        self.above.sizes[column..column + length].fill(15 >> (width - 2));
        self.left.sizes[left_row..left_row + length].fill(15 >> (height - 2));
        Ok(())
    }

    /// The part of a block that lies inside the frame.
    fn visible_area(&self, block: &Block) -> (Range<usize>, Range<usize>) {
        let size = &self.frame.header.size;
        (
            block.row..(block.row + block.info.size.height8()).min(size.rows),
            block.column..(block.column + block.info.size.width8()).min(size.columns),
        )
    }

    fn decode_block(&mut self, row: usize, column: usize, size: BlockSize) -> Result<()> {
        let info = BlockInfo { size, ..BlockInfo::default() };
        let mut block = Block { row, column, info };
        self.read_modes(&mut block)?;
        let transforms = self.plan.transforms.len();
        self.read_coefficients(&mut block);
        self.plan.blocks.push(PlannedBlock {
            row: row as u16,
            column: column as u16,
            transforms: (self.plan.transforms.len() - transforms) as u16,
            info: block.info,
        });
        let (rows, columns) = self.visible_area(&block);
        if let Some(segments) = &mut self.output.segments {
            segments.fill(rows.clone(), columns.clone(), block.info.segment);
        }
        self.output.blocks.fill(rows, columns, block.info);
        Ok(())
    }

    /// Lists the transforms of a block, and reads their coefficients.
    fn read_coefficients(&mut self, block: &mut Block) {
        let info = &mut block.info;
        let is_inter = info.is_inter();
        let skip = info.skip;
        let mut has_any = false;
        for plane in 0..3 {
            let (shift_x, shift_y) = if plane > 0 { self.shifts } else { (0, 0) };
            let size = if plane > 0 {
                info.size.uv_tx_size(info.tx_size, self.shifts)
            } else {
                info.tx_size
            };
            // Everything here is in units of 4 samples of the plane.
            let (width, height) =
                ((2 * info.size.width8()) >> shift_x, (2 * info.size.height8()) >> shift_y);
            let (first_row, first_column) =
                ((2 * block.row) >> shift_y, (2 * block.column) >> shift_x);
            let left_row = first_row % ((2 * SUPERBLOCK) >> shift_y);
            if skip {
                self.above.has_coefficients[plane][first_column..first_column + width].fill(false);
                self.left.has_coefficients[plane][left_row..left_row + height].fill(false);
                if is_inter {
                    continue;
                }
            }
            let frame = &self.frame.header.size;
            let end_row = height.min(((2 * frame.rows) >> shift_y) - first_row);
            let end_column = width.min(((2 * frame.columns) >> shift_x) - first_column);
            let side = size.side4();
            let mut kind = TxType::Dct;
            let mut settings = None;
            let mut mode = if plane > 0 { info.uv_mode } else { info.mode };
            for y in (0..end_row).step_by(side) {
                for x in (0..end_column).step_by(side) {
                    if plane == 0 && !is_inter {
                        if info.size.is_small() {
                            mode = info.modes[2 * y + x];
                        }
                        kind = self.tx_type(size, mode);
                    }
                    let mut transform = PlannedTransform {
                        plane: plane as u8,
                        size,
                        kind,
                        mode,
                        columns: 0,
                        rows: 0,
                        row: (first_row + y) as u16,
                        column: (first_column + x) as u16,
                        count: 0,
                    };
                    if !skip {
                        let above = &mut self.above.has_coefficients[plane][first_column + x..];
                        let above = &mut above[..side];
                        let left = &mut self.left.has_coefficients[plane][left_row + y..][..side];
                        let context =
                            usize::from(above.contains(&true)) + usize::from(left.contains(&true));
                        let steps = self.steps[usize::from(info.segment)][plane.min(1)];
                        let set = settings.get_or_insert(Settings {
                            size,
                            kind,
                            steps,
                            bit_depth: self.frame.header.color.bit_depth,
                            probabilities: &self.frame.probabilities.coefficients[size as usize]
                                [plane.min(1)][usize::from(is_inter)],
                        });
                        set.kind = kind;
                        let counts = &mut self.counts.coefficients[size as usize][plane.min(1)]
                            [usize::from(is_inter)];
                        let found = coefficients::read(
                            &mut self.r,
                            set,
                            counts,
                            context,
                            &mut self.coefficient_sizes,
                            &mut self.plan.coefficients,
                        );
                        // Nothing behind the edge of the frame has coefficients.
                        let inside = (end_column - x).min(side);
                        above[..inside].fill(found.has_any);
                        above[inside..].fill(false);
                        let inside = (end_row - y).min(side);
                        left[..inside].fill(found.has_any);
                        left[inside..].fill(false);
                        has_any |= found.has_any;
                        transform.count = found.count;
                        transform.columns = found.columns;
                        transform.rows = found.rows;
                    }
                    if !is_inter || transform.count > 0 {
                        self.plan.transforms.push(transform);
                    }
                }
            }
            if !skip {
                // Transforms that are not there have no coefficients either.
                let row = end_row.next_multiple_of(side).min(height);
                let column = end_column.next_multiple_of(side).min(width);
                self.left.has_coefficients[plane][left_row + row..left_row + height].fill(false);
                self.above.has_coefficients[plane][first_column + column..first_column + width]
                    .fill(false);
            }
        }
        if is_inter && !has_any && !info.size.is_small() {
            info.skip = true;
        }
    }

    /// The kind of a luma transform of an intra block.
    fn tx_type(&self, size: TxSize, mode: u8) -> TxType {
        if size == TxSize::T32x32 || self.frame.header.quantization.is_lossless() {
            return TxType::Dct;
        }
        match mode {
            mode::V | mode::D117 | mode::D63 => TxType::AdstVertical,
            mode::H | mode::D153 | mode::D207 => TxType::AdstHorizontal,
            mode::D135 | mode::TM => TxType::Adst,
            _ => TxType::Dct,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_frame() {
        assert_eq!(
            (0..4).map(|i| tile_range(i, 45, 2)).collect::<Vec<_>>(),
            [0..8, 8..24, 24..32, 32..45]
        );
        assert_eq!(
            (0..4).map(|i| tile_range(i, 9, 2)).collect::<Vec<_>>(),
            [0..0, 0..8, 8..8, 8..9]
        );
    }
}
