//! What is kept about the blocks of a tile until their samples are made.

use crate::vp9::block::{BlockInfo, TxSize};
use crate::vp9::transform::TxType;
use std::ops::Range;

/// The blocks in a row of superblocks of one tile, in the order in which they were read. The
/// transforms and coefficients of all of them are in lists of their own, in the same order.
#[derive(Default)]
pub(crate) struct Plan {
    /// Where the tile starts and ends, in units of 8 luma samples.
    pub columns: Range<usize>,
    pub blocks: Vec<PlannedBlock>,
    pub transforms: Vec<PlannedTransform>,
    pub coefficients: Vec<Coefficient>,
}

/// How to make the samples of a block.
#[derive(Clone, Copy)]
pub(crate) struct PlannedBlock {
    /// The position in units of 8 luma samples.
    pub row: u16,
    pub column: u16,
    /// How many transforms are listed for the block: all of an intra block, because each one is
    /// predicted on its own, and otherwise those with coefficients.
    pub transforms: u16,
    pub info: BlockInfo,
}

/// A transform of a block.
#[derive(Clone, Copy)]
pub(crate) struct PlannedTransform {
    pub plane: u8,
    pub size: TxSize,
    pub kind: TxType,
    /// How it is predicted, if the block does not use other frames.
    pub mode: u8,
    /// Only the first columns and rows can have coefficients.
    pub columns: u8,
    pub rows: u8,
    /// The position in units of 4 samples of the plane.
    pub row: u16,
    pub column: u16,
    /// How many coefficients are not zero.
    pub count: u16,
}

/// A coefficient that is not zero, with its position in the transform: the column times the
/// height, plus the row. The position takes the lower 10 bits.
#[derive(Clone, Copy)]
pub(crate) struct Coefficient(i32);

impl Coefficient {
    #[inline(always)]
    pub fn new(position: usize, value: i32) -> Self {
        Coefficient(value << 10 | position as i32)
    }

    #[inline(always)]
    pub fn position(self) -> usize {
        (self.0 & 1023) as usize
    }

    #[inline(always)]
    pub fn value(self) -> i32 {
        self.0 >> 10
    }
}

impl Plan {
    /// Removes everything, but keeps the memory.
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.transforms.clear();
        self.coefficients.clear();
    }
}
