//! The probabilities that the arithmetic coder uses. Each one is that of a zero, in units of 1/256.

mod adapt;
mod defaults;
mod update;

pub(crate) use adapt::{adapt, CoefficientCounts, Counts};
pub(crate) use update::{CompressedHeader, ReferenceMode, TxMode};

use crate::bool_reader::BoolReader;

/// For each band of positions and each context, the probabilities that there are no more
/// coefficients, that one is zero, and that it is one.
pub(crate) type CoefficientProbabilities = [[[u8; 3]; 6]; 6];

/// All probabilities that can change from frame to frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Probabilities {
    /// The size of transforms, if the largest one for the block is 8x8, 16x16 or 32x32.
    pub tx_8: [[u8; 1]; 2],
    pub tx_16: [[u8; 2]; 2],
    pub tx_32: [[u8; 3]; 2],
    /// By the size of the transform, whether it is for a color plane, and whether the block is
    /// predicted from another frame.
    pub coefficients: [[[CoefficientProbabilities; 2]; 2]; 4],
    pub skip: [u8; 3],
    pub inter_mode: [[u8; 3]; 7],
    pub filter: [[u8; 2]; 4],
    pub is_inter: [u8; 4],
    /// Whether a block has two reference frames.
    pub compound: [u8; 5],
    pub single_reference: [[u8; 2]; 5],
    pub compound_reference: [u8; 5],
    /// By the size of the block.
    pub y_mode: [[u8; 9]; 4],
    /// By the luma mode.
    pub uv_mode: [[u8; 9]; 10],
    pub partition: [[u8; 3]; 16],
    pub mv: MvProbabilities,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MvProbabilities {
    /// Which components are not zero.
    pub joint: [u8; 3],
    /// For the vertical and the horizontal component.
    pub components: [ComponentProbabilities; 2],
}

/// The probabilities for one component of a motion vector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ComponentProbabilities {
    pub sign: u8,
    /// How large it is, on a logarithmic scale.
    pub class: [u8; 10],
    /// The integer part in the lowest class.
    pub small: u8,
    /// The bits of the integer part in the other classes.
    pub bits: [u8; 10],
    /// The two upper bits behind the point, in the lowest class and in the others.
    pub small_fraction: [[u8; 3]; 2],
    pub fraction: [u8; 3],
    /// The last bit behind the point.
    pub small_eighth: u8,
    pub eighth: u8,
}

/// Decision trees. A positive number is the place of the next decision, and others are the negated
/// results. The probability of a decision is at half of its place.
pub(crate) mod tree {
    /// Whole, halves on top of each other, halves side by side, quarters.
    pub const PARTITION: [i8; 6] = [0, 2, -1, 4, -2, -3];
    pub const INTRA_MODE: [i8; 18] =
        [0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7];
    pub const SEGMENT: [i8; 14] = [2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7];
    pub const TX_32: [i8; 6] = [0, 2, -1, 4, -2, -3];
    pub const TX_16: [i8; 4] = [0, 2, -1, -2];
    pub const TX_8: [i8; 2] = [0, -1];
    /// The numbers count from the mode `NEAREST`.
    pub const INTER_MODE: [i8; 6] = [-2, 2, 0, 4, -1, -3];
    pub const FILTER: [i8; 4] = [0, 2, -1, -2];
    pub const MV_JOINT: [i8; 6] = [0, 2, -1, 4, -2, -3];
    pub const MV_CLASS: [i8; 20] =
        [0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10];
    pub const MV_FRACTION: [i8; 6] = [0, 2, -1, 4, -2, -3];
}

/// Goes through a decision tree.
#[inline]
pub(crate) fn read_tree(r: &mut BoolReader, tree: &[i8], probabilities: &[u8]) -> usize {
    let mut place = 0;
    loop {
        let next = tree[place + usize::from(r.read(probabilities[place / 2]))];
        if next <= 0 {
            return usize::from(next.unsigned_abs());
        }
        place = next as usize;
    }
}
