//! The types for samples: one byte is enough for 8 bits, and more bits need two.
//!
//! Most of the time for larger videos goes to waiting for the memory, so this makes a difference.

use super::draw::Predictions;
use super::picture::{Bands, Picture};
use super::pool::{Buffers, Queue};

/// A sample of a frame. Videos with 8 bits use `u8`, and all others `u16`.
pub(crate) trait Sample: Copy + Default + Send + Sync + 'static {
    const IS_BYTE: bool;

    fn new(value: u16) -> Self;
    fn get(self) -> u16;

    /// Where a picture has samples of this type.
    fn bands(picture: &Picture) -> &Bands<Self>;
    /// Where to find memory for them.
    fn buffers(queue: &Queue) -> &Buffers<Self>;
    /// Chooses the right one.
    fn choose<'a>(
        bytes: &'a mut Predictions<u8>,
        words: &'a mut Predictions<u16>,
    ) -> &'a mut Predictions<Self>;
}

impl Sample for u8 {
    const IS_BYTE: bool = true;

    #[inline(always)]
    fn new(value: u16) -> Self {
        value as u8
    }

    #[inline(always)]
    fn get(self) -> u16 {
        self.into()
    }

    #[inline]
    fn bands(picture: &Picture) -> &Bands<Self> {
        &picture.bytes
    }

    fn buffers(queue: &Queue) -> &Buffers<Self> {
        &queue.bytes
    }

    fn choose<'a>(
        bytes: &'a mut Predictions<u8>,
        _: &'a mut Predictions<u16>,
    ) -> &'a mut Predictions<Self> {
        bytes
    }
}

impl Sample for u16 {
    const IS_BYTE: bool = false;

    #[inline(always)]
    fn new(value: u16) -> Self {
        value
    }

    #[inline(always)]
    fn get(self) -> u16 {
        self
    }

    #[inline]
    fn bands(picture: &Picture) -> &Bands<Self> {
        &picture.words
    }

    fn buffers(queue: &Queue) -> &Buffers<Self> {
        &queue.words
    }

    fn choose<'a>(
        _: &'a mut Predictions<u8>,
        words: &'a mut Predictions<u16>,
    ) -> &'a mut Predictions<Self> {
        words
    }
}
