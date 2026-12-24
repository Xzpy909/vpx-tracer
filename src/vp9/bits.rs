//! Reads the part of a frame that is not arithmetic coded.

use crate::error::{DecodeError, Result};

/// Reads bits from the highest to the lowest bit of each byte.
#[derive(Clone)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// In bits, from the start of `data`.
    position: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, position: 0 }
    }

    pub fn flag(&mut self) -> Result<bool> {
        let byte = self
            .data
            .get(self.position / 8)
            .ok_or(DecodeError::Invalid("the frame header is cut off"))?;
        let bit = byte >> (7 - self.position % 8) & 1;
        self.position += 1;
        Ok(bit == 1)
    }

    /// An unsigned number of `count` bits, at most 32.
    pub fn bits(&mut self, count: u32) -> Result<u32> {
        let mut value = 0;
        for _ in 0..count {
            value = value << 1 | u32::from(self.flag()?);
        }
        Ok(value)
    }

    /// Like `bits`, for numbers of at most 8 bits.
    pub fn small(&mut self, count: u32) -> Result<u8> {
        Ok(self.bits(count)? as u8)
    }

    /// A number of `count` bits, and then its sign.
    pub fn signed(&mut self, count: u32) -> Result<i32> {
        let value = self.bits(count)? as i32;
        Ok(if self.flag()? { -value } else { value })
    }

    /// The bytes after the ones read so far.
    pub fn remaining_bytes(&self) -> &'a [u8] {
        &self.data[self.position.div_ceil(8).min(self.data.len())..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        let mut bits = BitReader::new(&[0b0101_1010, 0b1100_0000, 7]);
        assert_eq!(bits.bits(3).unwrap(), 0b010);
        assert_eq!(bits.signed(3).unwrap(), -0b110);
        assert_eq!(bits.signed(3).unwrap(), 0b011);
        assert_eq!(bits.remaining_bytes(), [7]);
        assert!(bits.bits(16).is_err());
    }
}
