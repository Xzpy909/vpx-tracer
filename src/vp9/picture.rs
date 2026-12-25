//! Frames that may still be in the works.

use super::grid::Grid;
use super::header::{ColorConfig, FrameSize};
use super::pool::{lock, wait, Queue};
use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// How far the bands of a frame are shifted up from the superblocks, in luma rows. The filters
/// for the last rows of a superblock need the ones below it. For color planes with half the height,
/// these are 8 rows.
pub(crate) const BAND_OFFSET: usize = 16;

/// The height of a band in luma rows is `1 << BAND_LOG2`, like that of a superblock.
const BAND_LOG2: usize = 6;

/// The samples of a frame, which may still be in the works. The planes are divided into bands, and
/// each of them is finished as a whole.
pub(crate) struct Picture {
    pub size: FrameSize,
    pub color: ColorConfig,
    /// All planes for the rows of a band. They may be wider and higher than the frame.
    bands: Vec<OnceLock<Vec<Grid<u16>>>>,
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
            bands: (0..count).map(|_| OnceLock::new()).collect(),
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
        self.bands.len()
    }

    /// The rows of a plane that belong to a band. The end of the last one is rounded up to whole
    /// blocks of 8x8 luma samples.
    pub fn band_rows(&self, band: usize, shift_y: usize) -> Range<usize> {
        let start = |band: usize| ((band << BAND_LOG2).saturating_sub(BAND_OFFSET)) >> shift_y;
        let end = match band + 1 == self.bands.len() {
            true => (self.size.rows * 8) >> shift_y,
            false => start(band + 1),
        };
        start(band)..end
    }

    /// The width of a plane, rounded up to whole blocks of 8x8 luma samples.
    pub fn band_width(&self, shift_x: usize) -> usize {
        (self.size.columns * 8) >> shift_x
    }

    /// Which band has a row.
    #[inline]
    pub fn band_of(&self, row: usize, shift_y: usize) -> usize {
        (((row << shift_y) + BAND_OFFSET) >> BAND_LOG2).min(self.bands.len() - 1)
    }

    /// The samples of a band. This waits until they are there.
    #[inline]
    pub fn band(&self, band: usize) -> &[Grid<u16>] {
        match self.bands[band].get() {
            Some(planes) => planes,
            None => self.wait_for(band),
        }
    }

    #[cold]
    fn wait_for(&self, band: usize) -> &[Grid<u16>] {
        let mut has_failed = lock(&self.has_failed);
        loop {
            if let Some(planes) = self.bands[band].get() {
                return planes;
            }
            assert!(!*has_failed, "a thread of the decoder has panicked");
            has_failed = wait(&self.changed, has_failed);
        }
    }

    /// A row of a plane. If it is not finished yet, this works on tasks until there are none left
    /// to start, and then waits.
    pub fn row(&self, plane: usize, row: usize, width: usize) -> &[u16] {
        let band = self.band_of(row, self.shifts(plane).1);
        while self.bands[band].get().is_none() && self.queue.help() {}
        self.band(band)[plane].row(row, 0..width)
    }

    /// Memory for a plane of a band, which can still have old samples.
    pub fn band_buffer(&self, rows: Range<usize>, columns: Range<usize>) -> Grid<u16> {
        let data = self.queue.buffer(rows.len() * columns.len());
        Grid::from_data(rows, columns, data)
    }

    /// Hands in the samples of a band.
    pub fn finish_band(&self, band: usize, planes: Vec<Grid<u16>>) {
        let _ = self.bands[band].set(planes);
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
        let limit = 2 * self.bands.len() * 3;
        let planes = self.bands.iter_mut().filter_map(OnceLock::take).flatten();
        self.queue.keep(planes.map(Grid::into_data), limit);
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
        assert_eq!(picture.bands.len(), 3);
        assert_eq!([0, 1, 2].map(|i| picture.band_rows(i, 0)), [0..48, 48..112, 112..136]);
        assert_eq!([0, 1, 2].map(|i| picture.band_rows(i, 1)), [0..24, 24..56, 56..68]);
        assert_eq!([0, 47, 48, 111, 112, 129].map(|y| picture.band_of(y, 0)), [0, 0, 1, 1, 2, 2]);
        assert_eq!([23, 24, 60].map(|y| picture.band_of(y, 1)), [0, 1, 2]);
    }
}
