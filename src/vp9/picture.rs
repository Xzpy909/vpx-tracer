//! Frames that may still be in the works.

use super::grid::Grid;
use super::header::{ColorConfig, FrameSize};
use super::pool::{lock, wait, Queue};
use super::sample::Sample;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// How far the bands of a frame are shifted up from the superblocks, in luma rows. The filters
/// for the last rows of a superblock need the ones below it. For color planes with half the height,
/// these are 8 rows.
pub(crate) const BAND_OFFSET: usize = 16;

/// The height of a band in luma rows is `1 << BAND_LOG2`, like that of a superblock.
const BAND_LOG2: usize = 6;

/// All planes for the rows of each band. They can have some more rows and columns than the band,
/// whose samples mean nothing.
pub(crate) type Bands<S> = Vec<OnceLock<Vec<Grid<S>>>>;

/// The samples of a frame, which may still be in the works. The planes are divided into bands, and
/// each of them is finished as a whole.
pub(crate) struct Picture {
    pub size: FrameSize,
    pub color: ColorConfig,
    /// The samples, if they have 8 bits
    pub bytes: Bands<u8>,
    /// The samples, if they have more bits. Otherwise these are copies of the bytes, which are
    /// only made if somebody wants to see them.
    pub words: Bands<u16>,
    /// Whether some bands will never be finished, because of a bug.
    has_failed: Mutex<bool>,
    changed: Condvar,
    /// The work that is left. Whoever waits for this picture can help.
    queue: Arc<Queue>,
}

impl Picture {
    /// A picture without samples, for as many bands as there are superblock rows.
    pub fn new(size: FrameSize, color: ColorConfig, queue: &Arc<Queue>) -> Self {
        let count = (size.rows * 8).div_ceil(1 << BAND_LOG2);
        Picture {
            size,
            color,
            bytes: (0..count).map(|_| OnceLock::new()).collect(),
            words: (0..count).map(|_| OnceLock::new()).collect(),
            has_failed: Mutex::new(false),
            changed: Condvar::new(),
            queue: queue.clone(),
        }
    }

    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            self.color.layout.shifts()
        } else {
            (0, 0)
        }
    }

    pub fn band_count(&self) -> usize {
        self.bytes.len()
    }

    /// The width of a plane, rounded up to whole blocks of 8x8 luma samples.
    pub fn band_width(&self, shift_x: usize) -> usize {
        (self.size.columns * 8) >> shift_x
    }

    /// Which band has a row.
    #[inline]
    pub fn band_of(&self, row: usize, shift_y: usize) -> usize {
        (((row << shift_y) + BAND_OFFSET) >> BAND_LOG2).min(self.bytes.len() - 1)
    }

    /// The samples of a band. This waits until they are there.
    #[inline]
    pub fn band<S: Sample>(&self, band: usize) -> &[Grid<S>] {
        match S::bands(self)[band].get() {
            Some(planes) => planes,
            None => self.wait_for(band),
        }
    }

    #[cold]
    fn wait_for<S: Sample>(&self, band: usize) -> &[Grid<S>] {
        let mut has_failed = lock(&self.has_failed);
        loop {
            if let Some(planes) = S::bands(self)[band].get() {
                return planes;
            }
            assert!(!*has_failed, "a thread of the decoder has panicked");
            has_failed = wait(&self.changed, has_failed);
        }
    }

    /// The same, but if the band is not finished yet, this works on tasks until there are none left
    /// to start, and then waits.
    fn band_with_help<S: Sample>(&self, band: usize) -> &[Grid<S>] {
        while S::bands(self)[band].get().is_none() && self.queue.help() {}
        self.band(band)
    }

    /// Whether the samples have 8 bits.
    pub fn has_bytes(&self) -> bool {
        self.color.bit_depth == 8
    }

    /// A row of a plane.
    pub fn row(&self, plane: usize, row: usize, width: usize) -> &[u16] {
        let band = self.band_of(row, self.shifts(plane).1);
        let planes = if self.has_bytes() {
            self.words[band].get_or_init(|| self.widen(self.band_with_help(band)))
        } else {
            self.band_with_help(band)
        };
        planes[plane].row(row, 0..width)
    }

    /// A row of a plane with 8 bits
    pub fn row_8(&self, plane: usize, row: usize, width: usize) -> &[u8] {
        let band = self.band_of(row, self.shifts(plane).1);
        self.band_with_help(band)[plane].row(row, 0..width)
    }

    /// Copies samples with 8 bits.
    fn widen(&self, planes: &[Grid<u8>]) -> Vec<Grid<u16>> {
        let copy = |samples: &Grid<u8>| {
            let mut data = self.queue.buffer(samples.data().len());
            for (word, &byte) in data.iter_mut().zip(samples.data()) {
                *word = byte.into();
            }
            samples.with_data(data)
        };
        planes.iter().map(copy).collect()
    }

    /// Hands in the samples of a band.
    pub fn finish_band<S: Sample>(&self, band: usize, planes: Vec<Grid<S>>) {
        let _ = S::bands(self)[band].set(planes);
        // With the lock, nobody can miss this between looking for the band and waiting.
        drop(lock(&self.has_failed));
        self.changed.notify_all();
    }

    /// Tells everyone not to wait any longer.
    pub fn fail(&self) {
        *lock(&self.has_failed) = true;
        self.changed.notify_all();
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        // Enough for two pictures
        let limit = 2 * self.bytes.len() * 3;
        let bytes = self.bytes.iter_mut().filter_map(OnceLock::take).flatten();
        self.queue.keep(bytes.map(Grid::into_data), limit);
        let words = self.words.iter_mut().filter_map(OnceLock::take).flatten();
        self.queue.keep(words.map(Grid::into_data), limit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{ChromaLayout, ColorSpace};

    #[test]
    fn bands() {
        let pool = crate::vp9::pool::Pool::new(1);
        let color = ColorConfig {
            bit_depth: 8,
            layout: ChromaLayout::Yuv420,
            color_space: ColorSpace::Unknown,
            full_range: false,
        };
        let picture = Picture::new(FrameSize::new(100, 130), color, pool.queue());
        assert_eq!(picture.bytes.len(), 3);
        assert_eq!([0, 47, 48, 111, 112, 129].map(|y| picture.band_of(y, 0)), [0, 0, 1, 1, 2, 2]);
        assert_eq!([23, 24, 60].map(|y| picture.band_of(y, 1)), [0, 1, 2]);
    }
}
