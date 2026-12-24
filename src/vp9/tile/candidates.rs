//! Motion vectors of the blocks around, as candidates for the current one.

use super::{Block, Tile};
use crate::vp9::block::{BlockInfo, Mv, NONE};

/// Where to look for motion vectors, by the size of the block: rows and columns relative to its
/// corner, in units of 8 samples.
const PLACES: [[(i8, i8); 8]; 13] = {
    const SMALL: [(i8, i8); 8] =
        [(-1, 0), (0, -1), (-1, -1), (-2, 0), (0, -2), (-2, -1), (-1, -2), (-2, -2)];
    [
        SMALL,
        SMALL,
        SMALL,
        SMALL,
        [(0, -1), (-1, 0), (1, -1), (-1, -1), (0, -2), (-2, 0), (-2, -1), (-1, -2)],
        [(-1, 0), (0, -1), (-1, 1), (-1, -1), (-2, 0), (0, -2), (-1, -2), (-2, -1)],
        [(-1, 0), (0, -1), (-1, 1), (1, -1), (-1, -1), (-3, 0), (0, -3), (-3, -3)],
        [(0, -1), (-1, 0), (2, -1), (-1, -1), (-1, 1), (0, -3), (-3, 0), (-3, -3)],
        [(-1, 0), (0, -1), (-1, 2), (-1, -1), (1, -1), (-3, 0), (0, -3), (-3, -3)],
        [(-1, 1), (1, -1), (-1, 2), (2, -1), (-1, -1), (-3, 0), (0, -3), (-3, -3)],
        [(0, -1), (-1, 0), (4, -1), (-1, 2), (-1, -1), (0, -3), (-3, 0), (2, -1)],
        [(-1, 0), (0, -1), (-1, 4), (2, -1), (-1, -1), (-3, 0), (0, -3), (-1, 2)],
        [(-1, 3), (3, -1), (-1, 4), (4, -1), (-1, -1), (-1, 0), (0, -1), (-1, 6)],
    ]
};

/// How far vectors can point behind the edges of the frame, in units of 1/8 sample.
const BORDER: i32 = 16 << 3;
const LARGE_BORDER: i32 = (160 - 4) << 3;

/// Up to two different vectors. Missing ones are zero.
#[derive(Clone, Copy, Default)]
struct List {
    mvs: [Mv; 2],
    count: usize,
}

impl List {
    /// Adds a vector if it is a new one. Returns whether the list is full.
    #[inline]
    fn add(&mut self, mv: Mv) -> bool {
        if self.count == 0 || self.mvs[0] != mv {
            self.mvs[self.count] = mv;
            self.count += 1;
        }
        self.count == 2
    }
}

impl Tile<'_> {
    /// The block at a place next to the current one, if it is in the same column of tiles.
    #[inline]
    fn candidate(&self, block: &Block, (row, column): (i8, i8)) -> Option<&BlockInfo> {
        let row = block.row.wrapping_add_signed(row.into());
        let column = block.column.wrapping_add_signed(column.into());
        let is_inside = row < self.frame.header.size.rows && self.columns.contains(&column);
        is_inside.then(|| &self.output.blocks[(row, column)])
    }

    /// Which probabilities to use for the inter mode.
    pub(super) fn mode_context(&self, block: &Block) -> usize {
        // By the mode, with those within the frame first
        const WEIGHTS: [u8; 14] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 3, 1];
        let places = &PLACES[block.info.size as usize][..2];
        let candidates = places.iter().filter_map(|&place| self.candidate(block, place));
        match candidates.map(|other| WEIGHTS[usize::from(other.mode)]).sum() {
            0u8 => 2,
            1 | 4 => 3,
            2 => 4,
            3 => 1,
            6 => 0,
            18 => 6,
            _ => 5,
        }
    }

    /// Finds vectors for a reference frame. `part` is one of the quarters of a small block.
    fn find_mvs(&self, block: &Block, reference: u8, part: Option<usize>) -> [Mv; 2] {
        let mut mvs = self.find_raw_mvs(block, reference, part).mvs;
        for mv in &mut mvs {
            *mv = self.clamp_mv(block, *mv, BORDER);
        }
        mvs
    }

    fn find_raw_mvs(&self, block: &Block, reference: u8, part: Option<usize>) -> List {
        let mut list = List::default();
        let places = &PLACES[block.info.size as usize];
        for (i, &place) in places.iter().enumerate() {
            let Some(other) = self.candidate(block, place) else { continue };
            let Some(index) = other.references.iter().position(|&r| r == reference) else {
                continue;
            };
            let quarter = match part {
                Some(part) if i < 2 => {
                    [[1, 2], [1, 3], [3, 2], [3, 3]][part][(place.1 == 0) as usize]
                }
                _ => 3,
            };
            if list.add(other.mvs[index][quarter]) {
                return list;
            }
        }
        let previous = self.frame.previous_blocks.map(|blocks| &blocks[(block.row, block.column)]);
        if let Some(other) = previous {
            if let Some(index) = other.references.iter().position(|&r| r == reference) {
                if list.add(other.mvs[index][3]) {
                    return list;
                }
            }
        }
        // Then those for other reference frames, turned around if necessary
        let candidates = places.iter().filter_map(|&place| self.candidate(block, place));
        for other in candidates.chain(previous) {
            let sign_bias = &self.frame.header.sign_bias;
            let turned = |index: usize| {
                let from = other.references[index];
                let is_same = sign_bias[usize::from(from)] == sign_bias[usize::from(reference)];
                let mv = other.mvs[index][3];
                if is_same {
                    mv
                } else {
                    mv.reversed()
                }
            };
            let [first, second] = other.references;
            if first != NONE && first != reference && list.add(turned(0)) {
                return list;
            }
            let is_different = other.mvs[0][3] != other.mvs[1][3];
            if second != NONE && second != reference && is_different && list.add(turned(1)) {
                return list;
            }
        }
        list
    }

    /// Limits how far a vector points away from the frame.
    fn clamp_mv(&self, block: &Block, mv: Mv, border: i32) -> Mv {
        let size = &self.frame.header.size;
        let clamp = |value: i16, position: usize, length: usize, end: usize| {
            let first = -(position as i32 * 64) - border;
            let last = (end as i32 - length as i32 - position as i32) * 64 + border;
            // The limits fit, because frames are not larger than 65536 samples.
            i32::from(value).max(first).min(last) as i16
        };
        Mv {
            row: clamp(mv.row, block.row, block.info.size.height8(), size.rows),
            column: clamp(mv.column, block.column, block.info.size.width8(), size.columns),
        }
    }

    /// The nearest and the second nearest vector for a block.
    pub(super) fn nearest_mvs(&self, block: &Block, reference: u8) -> [Mv; 2] {
        self.find_mvs(block, reference, None).map(|mut mv| {
            if !self.has_eighths(mv) {
                // Towards zero
                let round = |value: i16| value - (value & 1) * value.signum();
                mv = Mv { row: round(mv.row), column: round(mv.column) };
            }
            self.clamp_mv(block, mv, LARGE_BORDER)
        })
    }

    /// Whether differences to a vector have the highest precision. Large ones never do.
    pub(super) fn has_eighths(&self, mv: Mv) -> bool {
        const LIMIT: u16 = 8 << 3;
        self.frame.header.high_precision_mv
            && mv.row.unsigned_abs() < LIMIT
            && mv.column.unsigned_abs() < LIMIT
    }

    /// The same as `nearest_mvs`, for a quarter of a small block.
    pub(super) fn nearest_mvs_of_part(&self, block: &Block, list: usize, part: usize) -> [Mv; 2] {
        let found = self.find_mvs(block, block.info.references[list], Some(part));
        let known = &block.info.mvs[list];
        let mut mvs = List::default();
        let nearest: &[Mv] = match part {
            0 => return found,
            1 | 2 => &known[..1],
            _ => &[known[2], known[1], known[0]],
        };
        for &mv in nearest.iter().chain(&found) {
            if mvs.add(mv) {
                break;
            }
        }
        mvs.mvs
    }
}
