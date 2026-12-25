//! The compressed header, which mostly changes probabilities.

use super::Probabilities;
use crate::bool_reader::BoolReader;
use crate::error::{DecodeError, Result};
use crate::vp9::block::TxSize;
use crate::vp9::header::FrameHeader;

/// How large the transforms are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TxMode {
    /// As large as the block, but not larger than this.
    Largest(TxSize),
    /// Each block chooses.
    Select,
}

impl TxMode {
    pub fn largest(self) -> TxSize {
        match self {
            TxMode::Largest(size) => size,
            TxMode::Select => TxSize::T32x32,
        }
    }
}

/// From how many frames blocks are predicted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReferenceMode {
    Single,
    Compound,
    /// Each block chooses.
    Select,
}

/// The settings in the compressed header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CompressedHeader {
    pub tx_mode: TxMode,
    pub reference_mode: ReferenceMode,
}

impl CompressedHeader {
    /// Reads the header, and changes the probabilities as it says.
    pub fn parse(
        data: &[u8],
        header: &FrameHeader,
        probabilities: &mut Probabilities,
    ) -> Result<Self> {
        let mut r = BoolReader::new(data);
        if r.read_flag() {
            return Err(DecodeError::Invalid("the compressed header has a wrong marker"));
        }
        let r = &mut r;
        let p = probabilities;
        let tx_mode = read_tx_mode(r, header.quantization.is_lossless());
        if tx_mode == TxMode::Select {
            update_all(r, p.tx_8.as_flattened_mut());
            update_all(r, p.tx_16.as_flattened_mut());
            update_all(r, p.tx_32.as_flattened_mut());
        }
        for size in &mut p.coefficients[..=tx_mode.largest() as usize] {
            if !r.read_flag() {
                continue;
            }
            for bands in size.as_flattened_mut() {
                for (band, contexts) in bands.iter_mut().enumerate() {
                    let count = if band == 0 { 3 } else { 6 };
                    update_all(r, contexts[..count].as_flattened_mut());
                }
            }
        }
        update_all(r, &mut p.skip);
        let mut reference_mode = ReferenceMode::Single;
        if !header.is_intra {
            update_all(r, p.inter_mode.as_flattened_mut());
            if header.filter.is_none() {
                update_all(r, p.filter.as_flattened_mut());
            }
            update_all(r, &mut p.is_inter);
            if header.compound_references().is_some() && r.read_flag() {
                reference_mode = match r.read_flag() {
                    true => ReferenceMode::Select,
                    false => ReferenceMode::Compound,
                };
            }
            if reference_mode == ReferenceMode::Select {
                update_all(r, &mut p.compound);
            }
            if reference_mode != ReferenceMode::Compound {
                update_all(r, p.single_reference.as_flattened_mut());
            }
            if reference_mode != ReferenceMode::Single {
                update_all(r, &mut p.compound_reference);
            }
            update_all(r, p.y_mode.as_flattened_mut());
            update_all(r, p.partition.as_flattened_mut());
            update_motion(r, p, header.high_precision_mv);
        }
        if r.is_overrun() {
            return Err(DecodeError::Invalid("the compressed header is cut off"));
        }
        Ok(CompressedHeader { tx_mode, reference_mode })
    }
}

fn read_tx_mode(r: &mut BoolReader, is_lossless: bool) -> TxMode {
    if is_lossless {
        return TxMode::Largest(TxSize::T4x4);
    }
    match r.read_number(2) {
        0 => TxMode::Largest(TxSize::T4x4),
        1 => TxMode::Largest(TxSize::T8x8),
        2 => TxMode::Largest(TxSize::T16x16),
        _ if r.read_flag() => TxMode::Select,
        _ => TxMode::Largest(TxSize::T32x32),
    }
}

/// The probability that something stays the same.
const NO_UPDATE: u8 = 252;

fn update_all(r: &mut BoolReader, probabilities: &mut [u8]) {
    for probability in probabilities {
        if r.read(NO_UPDATE) {
            *probability = changed(*probability, read_change(r));
        }
    }
}

/// Reads the number of a change. Smaller ones take fewer bits.
fn read_change(r: &mut BoolReader) -> u32 {
    if !r.read_flag() {
        return r.read_number(4);
    }
    if !r.read_flag() {
        return 16 + r.read_number(4);
    }
    if !r.read_flag() {
        return 32 + r.read_number(5);
    }
    let value = r.read_number(7);
    if value < 65 {
        return 64 + value;
    }
    2 * value - 1 + r.read_number(1)
}

/// Changes a probability. The first 20 numbers stand for larger steps, in all directions, and the
/// others for everything between them.
fn changed(probability: u8, change: u32) -> u8 {
    let distance = match change {
        0..20 => 7 + 13 * change,
        // Damaged files can have numbers that are too high.
        20..254 => {
            let index = change - 20;
            index + 1 + (index + 6) / 12
        }
        _ => 253,
    };
    // Even distances go up and odd ones go down, until one side ends.
    let move_away = |from: u32| {
        if distance > 2 * from {
            distance
        } else if distance % 2 == 1 {
            from - distance.div_ceil(2)
        } else {
            from + distance / 2
        }
    };
    let from = u32::from(probability) - 1;
    let result = if 2 * from <= 255 { 1 + move_away(from) } else { 255 - move_away(254 - from) };
    result as u8
}

fn update_motion(r: &mut BoolReader, p: &mut Probabilities, has_eighths: bool) {
    let mut update = |probabilities: &mut [u8]| {
        for probability in probabilities {
            if r.read(NO_UPDATE) {
                *probability = (r.read_number(7) << 1 | 1) as u8;
            }
        }
    };
    let mv = &mut p.mv;
    update(&mut mv.joint);
    for component in &mut mv.components {
        update(std::slice::from_mut(&mut component.sign));
        update(&mut component.class);
        update(std::slice::from_mut(&mut component.small));
        update(&mut component.bits);
    }
    for component in &mut mv.components {
        update(component.small_fraction.as_flattened_mut());
        update(&mut component.fraction);
    }
    if has_eighths {
        for component in &mut mv.components {
            update(std::slice::from_mut(&mut component.small_eighth));
            update(std::slice::from_mut(&mut component.eighth));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every probability can be changed into every other one, except for large steps in the middle
    /// that would leave the range.
    #[test]
    fn changes_are_different() {
        for probability in 1..=255 {
            let mut found: Vec<u8> = (0..254).map(|change| changed(probability, change)).collect();
            found.push(probability);
            assert!(found.iter().all(|&p| p > 0));
            found.sort_unstable();
            found.dedup();
            assert!(found.len() >= 254, "{probability}: {}", found.len());
        }
        assert_eq!([0, 1, 20, 21, 253].map(|change| changed(100, change)), [96, 110, 99, 101, 254]);
    }
}
