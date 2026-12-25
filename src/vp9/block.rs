//! What is known about the blocks of a frame.

/// The size of a block in luma samples: the width first, and then the height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum BlockSize {
    #[default]
    B4x4,
    B4x8,
    B8x4,
    B8x8,
    B8x16,
    B16x8,
    B16x16,
    B16x32,
    B32x16,
    B32x32,
    B32x64,
    B64x32,
    B64x64,
}

impl BlockSize {
    /// All sizes, in the order of their numbers.
    #[cfg(test)]
    pub const ALL: [BlockSize; 13] = {
        use BlockSize::*;
        [
            B4x4, B4x8, B8x4, B8x8, B8x16, B16x8, B16x16, B16x32, B32x16, B32x32, B32x64, B64x32,
            B64x64,
        ]
    };

    /// Finds a size by the logarithms of its sides. The sides must not differ by more than a factor
    /// of two.
    pub fn from_log2(width: usize, height: usize) -> Option<Self> {
        use BlockSize::*;
        Some(match (width, height) {
            (2, 2) => B4x4,
            (2, 3) => B4x8,
            (3, 2) => B8x4,
            (3, 3) => B8x8,
            (3, 4) => B8x16,
            (4, 3) => B16x8,
            (4, 4) => B16x16,
            (4, 5) => B16x32,
            (5, 4) => B32x16,
            (5, 5) => B32x32,
            (5, 6) => B32x64,
            (6, 5) => B64x32,
            (6, 6) => B64x64,
            _ => return None,
        })
    }

    #[inline]
    pub fn width_log2(self) -> usize {
        [2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6][self as usize]
    }

    #[inline]
    pub fn height_log2(self) -> usize {
        [2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6][self as usize]
    }

    /// The width in units of 8 samples. Smaller blocks take a whole one.
    #[inline]
    pub fn width8(self) -> usize {
        1 << (self.width_log2().max(3) - 3)
    }

    #[inline]
    pub fn height8(self) -> usize {
        1 << (self.height_log2().max(3) - 3)
    }

    /// Whether an area of 8x8 samples has several of these blocks. They share most settings.
    pub fn is_small(self) -> bool {
        self < BlockSize::B8x8
    }

    /// The largest transform that fits into the block.
    pub fn max_tx_size(self) -> TxSize {
        TxSize::from_log2(self.width_log2().min(self.height_log2()))
    }

    /// The transforms in the color planes, which are `1 << shift` times smaller than luma.
    #[inline]
    pub fn uv_tx_size(self, luma: TxSize, (shift_x, shift_y): (usize, usize)) -> TxSize {
        if self.is_small() {
            return TxSize::T4x4;
        }
        let side = (self.width_log2() - shift_x).min(self.height_log2() - shift_y);
        luma.min(TxSize::from_log2(side))
    }
}

/// The size of a transform, which is always a square.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum TxSize {
    #[default]
    T4x4,
    T8x8,
    T16x16,
    T32x32,
}

impl TxSize {
    /// The largest size whose side is not longer than `1 << log2`.
    #[inline]
    pub fn from_log2(log2: usize) -> Self {
        match log2 {
            0..=2 => TxSize::T4x4,
            3 => TxSize::T8x8,
            4 => TxSize::T16x16,
            _ => TxSize::T32x32,
        }
    }

    pub fn log2(self) -> usize {
        self as usize + 2
    }

    /// The width and height in samples.
    pub fn side(self) -> usize {
        4 << self as usize
    }

    /// The width and height in units of 4 samples.
    pub fn side4(self) -> usize {
        1 << self as usize
    }
}

/// How a block is predicted. The modes from `NEAREST` on use other frames.
pub(crate) mod mode {
    pub const DC: u8 = 0;
    pub const V: u8 = 1;
    pub const H: u8 = 2;
    pub const D45: u8 = 3;
    pub const D135: u8 = 4;
    pub const D117: u8 = 5;
    pub const D153: u8 = 6;
    pub const D207: u8 = 7;
    pub const D63: u8 = 8;
    pub const TM: u8 = 9;
    /// The first motion vector from the blocks around.
    pub const NEAREST: u8 = 10;
    /// The second one.
    pub const NEAR: u8 = 11;
    /// No motion
    pub const ZERO: u8 = 12;
    /// A difference to the first one is stored.
    pub const NEW: u8 = 13;
}

/// The numbers of the reference frames of a block. For the first one, 0 stands for prediction
/// within the frame, and for the second one it means that there is none.
pub(crate) const NONE: u8 = 0;
pub(crate) const LAST: u8 = 1;
pub(crate) const GOLDEN: u8 = 2;
pub(crate) const ALTREF: u8 = 3;

/// A motion vector in units of 1/8 sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mv {
    pub row: i16,
    pub column: i16,
}

impl Mv {
    /// The vector for the opposite direction.
    pub fn reversed(self) -> Self {
        Mv { row: -self.row, column: -self.column }
    }
}

/// What later blocks, the filter and the next frame need to know about a block.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BlockInfo {
    pub size: BlockSize,
    /// The size of the luma transforms.
    pub tx_size: TxSize,
    /// Whether there are no coefficients.
    pub skip: bool,
    pub segment: u8,
    /// The luma mode. For blocks smaller than 8x8 it is the last one.
    pub mode: u8,
    pub uv_mode: u8,
    pub references: [u8; 2],
    /// The number of the interpolation filter.
    pub filter: u8,
    /// The luma modes of the four quarters, if the block is predicted within the frame.
    pub modes: [u8; 4],
    /// For each reference frame, the motion of the four quarters.
    pub mvs: [[Mv; 4]; 2],
}

impl BlockInfo {
    pub fn is_inter(&self) -> bool {
        self.references[0] != NONE
    }

    /// Whether the block is predicted from two frames.
    pub fn is_compound(&self) -> bool {
        self.references[1] != NONE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        for size in BlockSize::ALL {
            assert_eq!(BlockSize::from_log2(size.width_log2(), size.height_log2()), Some(size));
        }
        assert_eq!(BlockSize::B32x16.max_tx_size(), TxSize::T16x16);
        assert_eq!(BlockSize::B8x16.uv_tx_size(TxSize::T8x8, (1, 1)), TxSize::T4x4);
        assert_eq!(BlockSize::B64x64.uv_tx_size(TxSize::T32x32, (1, 1)), TxSize::T32x32);
        assert_eq!((BlockSize::B4x8.width8(), BlockSize::B16x32.height8()), (1, 4));
    }
}
