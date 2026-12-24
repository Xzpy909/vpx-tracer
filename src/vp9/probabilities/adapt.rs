//! Adapting the probabilities to what was read.

use super::{tree, CoefficientProbabilities, ComponentProbabilities, Probabilities, TxMode};
use crate::vp9::header::FrameHeader;

/// How often a yes-or-no question had each answer.
pub(crate) type Flags = [u32; 2];

/// For each band and context: how often there were no more coefficients and how often there were
/// some, and then how many were zero, one and larger.
pub(crate) type CoefficientCounts = [[[u32; 5]; 6]; 6];

/// How often each value was read in a frame. The arrays are like those of the probabilities.
#[derive(Clone, Debug, Default)]
pub(crate) struct Counts {
    pub tx_8: [[u32; 2]; 2],
    pub tx_16: [[u32; 3]; 2],
    pub tx_32: [[u32; 4]; 2],
    pub coefficients: [[[CoefficientCounts; 2]; 2]; 4],
    pub skip: [Flags; 3],
    pub inter_mode: [[u32; 4]; 7],
    pub filter: [[u32; 3]; 4],
    pub is_inter: [Flags; 4],
    pub compound: [Flags; 5],
    pub single_reference: [[Flags; 2]; 5],
    pub compound_reference: [Flags; 5],
    pub y_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub partition: [[u32; 4]; 16],
    pub mv_joint: [u32; 4],
    pub mv_components: [ComponentCounts; 2],
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ComponentCounts {
    pub sign: Flags,
    pub class: [u32; 11],
    pub small: Flags,
    pub bits: [Flags; 10],
    pub small_fraction: [[u32; 4]; 2],
    pub fraction: [u32; 4],
    pub small_eighth: Flags,
    pub eighth: Flags,
}

/// How far probabilities move, in units of 1/256, once there are enough values.
#[derive(Clone, Copy)]
struct Rate {
    enough: u32,
    largest: u32,
}

const RATE: Rate = Rate { enough: 20, largest: 128 };

impl Rate {
    /// Moves a probability towards the share of zeros.
    fn adapt(self, probability: &mut u8, [zeros, ones]: Flags) {
        let count = zeros + ones;
        if count == 0 {
            return;
        }
        let share = (u64::from(zeros) * 256 + u64::from(count / 2)) / u64::from(count);
        let share = share.clamp(1, 255) as u32;
        let factor = self.largest * count.min(self.enough) / self.enough;
        let sum = u32::from(*probability) * (256 - factor) + share * factor;
        *probability = ((sum + 128) >> 8) as u8;
    }

    /// Does this for all decisions of a tree, and returns how often one of the values below a place
    /// was read.
    fn adapt_tree(
        self,
        tree: &[i8],
        place: usize,
        probabilities: &mut [u8],
        counts: &[u32],
    ) -> u32 {
        let sides = [tree[place], tree[place + 1]].map(|next| match next {
            1.. => self.adapt_tree(tree, next as usize, probabilities, counts),
            _ => counts[usize::from(next.unsigned_abs())],
        });
        self.adapt(&mut probabilities[place / 2], sides);
        sides[0] + sides[1]
    }
}

fn adapt_flags(probabilities: &mut [u8], counts: &[Flags]) {
    for (probability, &counts) in probabilities.iter_mut().zip(counts) {
        RATE.adapt(probability, counts);
    }
}

fn adapt_trees<const N: usize, const M: usize>(
    tree: &[i8],
    probabilities: &mut [[u8; N]],
    counts: &[[u32; M]],
) {
    for (probabilities, counts) in probabilities.iter_mut().zip(counts) {
        RATE.adapt_tree(tree, 0, probabilities, counts);
    }
}

/// Changes the probabilities at the end of a frame. `current` has those that the frame used, and
/// `previous` those before its compressed header.
pub(crate) fn adapt(
    current: &mut Probabilities,
    previous: &Probabilities,
    counts: &Counts,
    header: &FrameHeader,
    tx_mode: TxMode,
    is_after_key_frame: bool,
) {
    let used = std::mem::replace(current, previous.clone());
    let p = current;
    let largest = if !header.is_intra && is_after_key_frame { 128 } else { 112 };
    let rate = Rate { enough: 24, largest };
    let probabilities = p.coefficients.as_flattened_mut().as_flattened_mut();
    let coefficients = counts.coefficients.as_flattened().as_flattened();
    for (probabilities, counts) in probabilities.iter_mut().zip(coefficients) {
        adapt_coefficients(rate, probabilities, counts);
    }
    if header.is_intra {
        // Only these can be different from before in such a frame.
        (p.tx_8, p.tx_16, p.tx_32, p.skip) = (used.tx_8, used.tx_16, used.tx_32, used.skip);
        return;
    }

    adapt_flags(&mut p.is_inter, &counts.is_inter);
    adapt_flags(&mut p.compound, &counts.compound);
    adapt_flags(&mut p.compound_reference, &counts.compound_reference);
    adapt_flags(p.single_reference.as_flattened_mut(), counts.single_reference.as_flattened());
    adapt_trees(&tree::INTER_MODE, &mut p.inter_mode, &counts.inter_mode);
    adapt_trees(&tree::INTRA_MODE, &mut p.y_mode, &counts.y_mode);
    adapt_trees(&tree::INTRA_MODE, &mut p.uv_mode, &counts.uv_mode);
    adapt_trees(&tree::PARTITION, &mut p.partition, &counts.partition);
    adapt_flags(&mut p.skip, &counts.skip);
    if header.filter.is_none() {
        adapt_trees(&tree::FILTER, &mut p.filter, &counts.filter);
    }
    if tx_mode == TxMode::Select {
        adapt_trees(&tree::TX_8, &mut p.tx_8, &counts.tx_8);
        adapt_trees(&tree::TX_16, &mut p.tx_16, &counts.tx_16);
        adapt_trees(&tree::TX_32, &mut p.tx_32, &counts.tx_32);
    }
    RATE.adapt_tree(&tree::MV_JOINT, 0, &mut p.mv.joint, &counts.mv_joint);
    for (component, counts) in p.mv.components.iter_mut().zip(&counts.mv_components) {
        adapt_component(component, counts, header.high_precision_mv);
    }
}

fn adapt_coefficients(
    rate: Rate,
    probabilities: &mut CoefficientProbabilities,
    counts: &CoefficientCounts,
) {
    let contexts = probabilities.as_flattened_mut().iter_mut().zip(counts.as_flattened());
    for (probabilities, &[end, more, zero, one, larger]) in contexts {
        rate.adapt(&mut probabilities[0], [end, more]);
        rate.adapt(&mut probabilities[1], [zero, one + larger]);
        rate.adapt(&mut probabilities[2], [one, larger]);
    }
}

fn adapt_component(p: &mut ComponentProbabilities, counts: &ComponentCounts, has_eighths: bool) {
    RATE.adapt(&mut p.sign, counts.sign);
    RATE.adapt_tree(&tree::MV_CLASS, 0, &mut p.class, &counts.class);
    RATE.adapt(&mut p.small, counts.small);
    adapt_flags(&mut p.bits, &counts.bits);
    adapt_trees(&tree::MV_FRACTION, &mut p.small_fraction, &counts.small_fraction);
    RATE.adapt_tree(&tree::MV_FRACTION, 0, &mut p.fraction, &counts.fraction);
    if has_eighths {
        RATE.adapt(&mut p.small_eighth, counts.small_eighth);
        RATE.adapt(&mut p.eighth, counts.eighth);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_move_towards_the_counts() {
        let mut probability = 200;
        RATE.adapt(&mut probability, [0, 0]);
        assert_eq!(probability, 200);
        RATE.adapt(&mut probability, [0, 1000]);
        assert_eq!(probability, 101);
        // With half of the values that are enough, the step is half as large.
        RATE.adapt(&mut probability, [10, 0]);
        assert_eq!(probability, 140);
    }

    #[test]
    fn trees() {
        let mut probabilities = [128; 3];
        let total = RATE.adapt_tree(&tree::PARTITION, 0, &mut probabilities, &[30, 0, 0, 30]);
        assert_eq!((total, probabilities), (60, [128, 65, 65]));
    }
}
