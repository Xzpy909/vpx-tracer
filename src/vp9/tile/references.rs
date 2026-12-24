//! Which probabilities to use for the choice of reference frames. It depends on the blocks above
//! and to the left.

use crate::vp9::block::{BlockInfo, ALTREF, GOLDEN, LAST};
use crate::vp9::header::CompoundReferences;

/// The blocks above and to the left, if there are any.
#[derive(Clone, Copy)]
pub(super) struct Neighbors<'a> {
    pub above: Option<&'a BlockInfo>,
    pub left: Option<&'a BlockInfo>,
}

fn uses(block: &BlockInfo, reference: u8) -> bool {
    block.references.contains(&reference)
}

impl<'a> Neighbors<'a> {
    fn iter(self) -> impl Iterator<Item = &'a BlockInfo> {
        self.above.into_iter().chain(self.left)
    }

    pub fn skip(self) -> usize {
        self.iter().filter(|block| block.skip).count()
    }

    pub fn is_inter(self) -> usize {
        match (self.above, self.left) {
            (Some(a), Some(b)) => match (a.is_inter(), b.is_inter()) {
                (false, false) => 3,
                (a, b) => usize::from(!(a && b)),
            },
            (Some(block), None) | (None, Some(block)) => 2 * usize::from(!block.is_inter()),
            (None, None) => 0,
        }
    }

    pub fn filter(self) -> usize {
        let filter = |block: Option<&BlockInfo>| match block {
            Some(block) if block.is_inter() => usize::from(block.filter),
            _ => 3,
        };
        match (filter(self.left), filter(self.above)) {
            (left, above) if left == above => left,
            (3, other) | (other, 3) => other,
            _ => 3,
        }
    }

    /// For the choice between one and two reference frames.
    pub fn is_compound(self, references: &CompoundReferences) -> usize {
        let is_fixed = |block: &BlockInfo| block.references[0] == references.fixed;
        match (self.above, self.left) {
            (Some(a), Some(b)) => match (a.is_compound(), b.is_compound()) {
                (false, false) => usize::from(is_fixed(a) != is_fixed(b)),
                (true, true) => 4,
                (a_is_compound, _) => {
                    let single = if a_is_compound { b } else { a };
                    2 + usize::from(is_fixed(single) || !single.is_inter())
                }
            },
            (Some(block), None) | (None, Some(block)) => match block.is_compound() {
                true => 3,
                false => usize::from(is_fixed(block)),
            },
            (None, None) => 1,
        }
    }

    /// For the second frame of a block with two reference frames. `variable` is its place in
    /// the list of the block.
    pub fn compound_reference(self, references: &CompoundReferences, variable: usize) -> usize {
        let [first, second] = references.variable;
        let frame = |block: &BlockInfo| match block.is_compound() {
            true => block.references[variable],
            false => block.references[0],
        };
        let mut inter = self.iter().filter(|block| block.is_inter());
        let (a, b) = match (inter.next(), inter.next()) {
            (Some(a), Some(b)) => (a, b),
            (Some(block), None) => {
                let is_other = usize::from(frame(block) != second);
                return match (self.above.is_some() && self.left.is_some(), block.is_compound()) {
                    (true, _) => 1 + 2 * is_other,
                    (false, false) => 3 * is_other,
                    (false, true) => 4 * is_other,
                };
            }
            _ => return 2,
        };
        let (frame_a, frame_b) = (frame(a), frame(b));
        if frame_a == frame_b && frame_a == second {
            return 0;
        }
        match (a.is_compound(), b.is_compound()) {
            (false, false) => {
                let is_pair = |a, b| a == references.fixed && b == first;
                if is_pair(frame_a, frame_b) || is_pair(frame_b, frame_a) {
                    4
                } else if frame_a == frame_b {
                    3
                } else {
                    1
                }
            }
            (true, true) => {
                if frame_a == frame_b {
                    4
                } else {
                    2
                }
            }
            (a_is_compound, _) => {
                let (compound, single) =
                    if a_is_compound { (frame_a, frame_b) } else { (frame_b, frame_a) };
                match (compound == second, single == second) {
                    (true, false) => 1,
                    (false, true) => 2,
                    _ => 4,
                }
            }
        }
    }

    /// For the choice between the last frame and the other two.
    pub fn is_not_last(self) -> usize {
        let mut inter = self.iter().filter(|block| block.is_inter());
        let (a, b) = match (inter.next(), inter.next()) {
            (Some(a), Some(b)) => (a, b),
            (Some(block), None) => {
                let uses_last = usize::from(uses(block, LAST));
                return if block.is_compound() { 1 + uses_last } else { 4 * uses_last };
            }
            _ => return 2,
        };
        let (a_uses, b_uses) = (uses(a, LAST), uses(b, LAST));
        match (a.is_compound(), b.is_compound()) {
            (false, false) => 2 * usize::from(a_uses) + 2 * usize::from(b_uses),
            (true, true) => 1 + usize::from(a_uses || b_uses),
            (a_is_compound, _) => {
                let (compound, single) =
                    if a_is_compound { (a_uses, b_uses) } else { (b_uses, a_uses) };
                3 * usize::from(single) + usize::from(compound)
            }
        }
    }

    /// For the choice between the golden and the alternative reference frame.
    pub fn is_not_golden(self) -> usize {
        let has_both = self.above.is_some() && self.left.is_some();
        let mut inter = self.iter().filter(|block| block.is_inter());
        let (a, b) = match (inter.next(), inter.next()) {
            (Some(a), Some(b)) => (a, b),
            (Some(block), None) => {
                let uses_golden = usize::from(uses(block, GOLDEN));
                return match (block.is_compound(), has_both) {
                    (false, _) if block.references[0] == LAST => 2 + usize::from(has_both),
                    (false, _) => 4 * uses_golden,
                    (true, true) => 1 + 2 * uses_golden,
                    (true, false) => 3 * uses_golden,
                };
            }
            _ => return 2,
        };
        let (a_uses, b_uses) = (uses(a, GOLDEN), uses(b, GOLDEN));
        match (a.is_compound(), b.is_compound()) {
            (false, false) => match (a.references[0] == LAST, b.references[0] == LAST) {
                (true, true) => 3,
                (true, false) => 4 * usize::from(b_uses),
                (false, true) => 4 * usize::from(a_uses),
                (false, false) => 2 * usize::from(a_uses) + 2 * usize::from(b_uses),
            },
            (true, true) if a.references == b.references => 3 * usize::from(a_uses),
            (true, true) => 2,
            (a_is_compound, _) => {
                let (compound, single) = if a_is_compound { (a, b) } else { (b, a) };
                let uses_golden = usize::from(uses(compound, GOLDEN));
                match single.references[0] {
                    GOLDEN => 3 + uses_golden,
                    ALTREF => uses_golden,
                    _ => 1 + 2 * uses_golden,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(references: [u8; 2]) -> BlockInfo {
        BlockInfo { references, ..BlockInfo::default() }
    }

    #[test]
    fn sides_are_interchangeable() {
        let compound = CompoundReferences { fixed: ALTREF, variable: [LAST, GOLDEN] };
        let kinds = [[0, 0], [1, 0], [2, 0], [3, 0], [1, 3], [2, 3]].map(block);
        for a in &kinds {
            for b in &kinds {
                let contexts = [(a, b), (b, a)].map(|(above, left)| {
                    let around = Neighbors { above: Some(above), left: Some(left) };
                    [
                        around.is_inter(),
                        around.is_compound(&compound),
                        around.compound_reference(&compound, 0),
                        around.is_not_last(),
                        around.is_not_golden(),
                    ]
                });
                assert_eq!(contexts[0], contexts[1]);
                assert!(contexts[0].iter().all(|&context| context < 5));
            }
        }
    }

    #[test]
    fn edges_of_the_frame() {
        let compound = CompoundReferences { fixed: ALTREF, variable: [LAST, GOLDEN] };
        let nothing = Neighbors { above: None, left: None };
        assert_eq!((nothing.is_inter(), nothing.is_compound(&compound)), (0, 1));
        assert_eq!((nothing.is_not_last(), nothing.is_not_golden(), nothing.filter()), (2, 2, 3));
        let last = block([LAST, 0]);
        let around = Neighbors { above: Some(&last), left: None };
        assert_eq!((around.is_not_last(), around.is_not_golden(), around.filter()), (4, 2, 0));
    }
}
