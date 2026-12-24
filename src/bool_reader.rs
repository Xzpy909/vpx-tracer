//! The arithmetic decoder that VP8 and VP9 share.

/// Reads bits that were coded with an arithmetic coder, each with its own probability.
#[derive(Clone)]
pub(crate) struct BoolReader<'a> {
    data: &'a [u8],
    value: u64,
    /// The size of the current interval, minus one.
    range: u32,
    /// How many bits of `value` are left below the eight in use. Negative when it needs more.
    bits: i32,
    /// How many bytes were read after the end of the data.
    missing: u32,
}

impl<'a> BoolReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BoolReader { data, value: 0, range: 254, bits: -8, missing: 0 }
    }

    /// Whether much more was read than the data has.
    ///
    /// There are zeros after the end. Some encoders count on that and leave out the last bytes, so
    /// a few missing ones are fine.
    pub fn is_overrun(&self) -> bool {
        self.missing > 8
    }

    #[cold]
    #[inline(never)]
    fn load(&mut self) {
        if let Some((bytes, rest)) = self.data.split_first_chunk::<8>() {
            // Seven of the eight bytes fit.
            self.value = self.value << 56 | u64::from_be_bytes(*bytes) >> 8;
            self.bits += 56;
            self.data = &self.data[self.data.len() - rest.len() - 1..];
        } else {
            let byte = match self.data.split_first() {
                Some((&byte, rest)) => {
                    self.data = rest;
                    byte
                }
                None => {
                    self.missing = self.missing.saturating_add(1);
                    0
                }
            };
            self.value = self.value << 8 | u64::from(byte);
            self.bits += 8;
        }
    }

    /// Reads a bit that is zero with a probability of `probability / 256`.
    #[inline(always)]
    pub fn read(&mut self, probability: u8) -> bool {
        if self.bits < 0 {
            self.load();
        }
        let split = (self.range * u32::from(probability)) >> 8;
        let bit = (self.value >> self.bits) as u32 > split;
        let size = if bit {
            self.value -= u64::from(split + 1) << self.bits;
            self.range - split
        } else {
            split + 1
        };
        // Bring the interval back to at least 128.
        let shift = (size as u8).leading_zeros();
        self.range = (size << shift) - 1;
        self.bits -= shift as i32;
        bit
    }

    /// Gives the value or its negative, depending on a bit that is as often zero as one.
    #[inline(always)]
    pub fn read_sign(&mut self, value: i32) -> i32 {
        if self.bits < 0 {
            self.load();
        }
        // No branches, as nothing can guess where they would go.
        let split = self.range >> 1;
        let bit = u32::from((self.value >> self.bits) as u32 > split);
        let mask = bit.wrapping_neg();
        self.value -= u64::from((split + 1) & mask) << self.bits;
        let size = split + 1 - (mask & (2 * split + 1 - self.range));
        let shift = u32::from(size < 128);
        self.range = (size << shift) - 1;
        self.bits -= shift as i32;
        (value ^ mask as i32) - mask as i32
    }

    #[inline]
    pub fn read_flag(&mut self) -> bool {
        self.read(128)
    }

    /// Reads a number, highest bit first.
    pub fn read_number(&mut self, bits: u32) -> u32 {
        (0..bits).fold(0, |value, _| value << 1 | u32::from(self.read_flag()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_bits() {
        // With even odds, the first bits come out nearly as they are.
        let mut bits = BoolReader::new(&[0b1010_0000, 0, 0, 0]);
        assert_eq!(bits.read_number(3), 0b101);
        assert!(!bits.is_overrun());
    }

    #[test]
    fn signs_are_like_flags() {
        let data: Vec<u8> = (0..64u32).map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8).collect();
        let mut a = BoolReader::new(&data);
        let mut b = a.clone();
        for i in 0..200 {
            let probability = (i * 37 % 255 + 1) as u8;
            assert_eq!(a.read(probability), b.read(probability));
            assert_eq!(a.read_sign(5), if b.read_flag() { -5 } else { 5 });
        }
    }

    #[test]
    fn end_of_the_data() {
        let mut bits = BoolReader::new(&[0xff; 3]);
        assert!((0..16).all(|_| bits.read_flag()));
        bits.read_number(32);
        assert!(!bits.is_overrun());
        bits.read_number(32);
        bits.read_number(32);
        assert!(bits.is_overrun());
    }
}
