//! Decoded frames.

use crate::vp9;
use std::fmt;
use std::sync::Arc;

/// How large the color planes are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ChromaLayout {
    /// Half the width and half the height. VP8 always has this.
    Yuv420,
    /// Half the width.
    Yuv422,
    /// Half the height.
    Yuv440,
    /// The full size.
    Yuv444,
}

impl ChromaLayout {
    /// How much smaller than luma the color planes are in each direction, as powers of two.
    pub(crate) fn shifts(self) -> (usize, usize) {
        match self {
            ChromaLayout::Yuv420 => (1, 1),
            ChromaLayout::Yuv422 => (1, 0),
            ChromaLayout::Yuv440 => (0, 1),
            ChromaLayout::Yuv444 => (0, 0),
        }
    }
}

/// How to turn samples into colors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorSpace {
    /// The video does not say.
    Unknown,
    /// ITU-R BT.601, for standard definition. VP8 videos usually say this, whatever they hold.
    Bt601,
    /// ITU-R BT.709, for high definition.
    Bt709,
    /// SMPTE 170M, which is nearly the same as BT.601.
    Smpte170,
    /// SMPTE 240M.
    Smpte240,
    /// ITU-R BT.2020, for ultra high definition.
    Bt2020,
    /// The planes are G, B and R.
    Srgb,
}

/// What is the same for all samples of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Format {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub layout: ChromaLayout,
    pub color_space: ColorSpace,
    pub full_range: bool,
}

/// The samples of a plane. It can be larger than the frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Samples {
    pub data: Vec<u16>,
    /// The number of samples from one row to the next.
    pub stride: usize,
}

/// A frame that the decoder can use for later ones.
#[derive(Debug)]
pub(crate) struct Picture {
    pub format: Format,
    pub planes: [Samples; 3],
}

/// A decoded frame of a video.
///
/// With several threads, a VP9 frame can still be in the works. Its size and the other facts are
/// known from the start, and looking at the samples waits until they are finished.
#[derive(Clone)]
pub struct Frame {
    format: Format,
    samples: FrameSamples,
}

/// Where the samples of a frame are
#[derive(Clone)]
enum FrameSamples {
    Finished(Arc<Picture>),
    Vp9(Arc<vp9::Picture>),
}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("bit_depth", &self.bit_depth())
            .field("layout", &self.layout())
            .finish_non_exhaustive()
    }
}

impl Frame {
    pub(crate) fn new(picture: Arc<Picture>) -> Self {
        Frame { format: picture.format, samples: FrameSamples::Finished(picture) }
    }

    pub(crate) fn from_vp9(picture: Arc<vp9::Picture>) -> Self {
        let format = picture.color.format(&picture.size);
        Frame { format, samples: FrameSamples::Vp9(picture) }
    }

    /// The width in samples of the first plane.
    pub fn width(&self) -> usize {
        self.format.width
    }

    /// The height in samples of the first plane.
    pub fn height(&self) -> usize {
        self.format.height
    }

    /// The number of bits per sample: 8, 10 or 12.
    pub fn bit_depth(&self) -> u8 {
        self.format.bit_depth
    }

    /// How large the color planes are.
    pub fn layout(&self) -> ChromaLayout {
        self.format.layout
    }

    /// How to turn samples into colors.
    pub fn color_space(&self) -> ColorSpace {
        self.format.color_space
    }

    /// Whether the samples use all values, and not only those from 16 to 235 or 240. (With more
    /// than 8 bits, these limits are larger too.)
    pub fn full_range(&self) -> bool {
        self.format.full_range
    }

    /// The planes: Y, U and V.
    pub fn planes(&self) -> impl ExactSizeIterator<Item = Plane<'_>> {
        let format = self.format;
        (0..3).map(move |index| {
            let (shift_x, shift_y) = if index > 0 { format.layout.shifts() } else { (0, 0) };
            Plane {
                samples: match &self.samples {
                    FrameSamples::Finished(picture) => {
                        PlaneSamples::Finished(&picture.planes[index])
                    }
                    FrameSamples::Vp9(picture) => PlaneSamples::Vp9(picture, index),
                },
                width: format.width.div_ceil(1 << shift_x),
                height: format.height.div_ceil(1 << shift_y),
            }
        })
    }
}

/// One color component of a frame.
#[derive(Clone, Copy)]
pub struct Plane<'a> {
    samples: PlaneSamples<'a>,
    width: usize,
    height: usize,
}

/// Where the samples of a plane are
#[derive(Clone, Copy)]
enum PlaneSamples<'a> {
    Finished(&'a Samples),
    /// With the number of the plane
    Vp9(&'a vp9::Picture, usize),
}

impl fmt::Debug for Plane<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plane")
            .field("width", &self.width)
            .field("height", &self.height)
            .finish_non_exhaustive()
    }
}

impl<'a> Plane<'a> {
    /// The number of samples in a row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The number of rows.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The rows from top to bottom.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &'a [u16]> {
        let plane = *self;
        (0..self.height).map(move |y| plane.row(y))
    }

    /// One row. The first one has the number 0. If it is still in the works, this waits for it.
    ///
    /// # Panics
    ///
    /// If there are not that many rows.
    pub fn row(&self, y: usize) -> &'a [u16] {
        assert!(y < self.height, "the plane has only {} rows", self.height);
        match self.samples {
            PlaneSamples::Finished(samples) => &samples.data[y * samples.stride..][..self.width],
            PlaneSamples::Vp9(picture, plane) => picture.row(plane, y, self.width),
        }
    }

    /// The same as [`row`](Self::row), but with one byte for each sample. This is a little
    /// faster, because `row` has to make a copy. It only works for VP9 videos with 8 bits per
    /// sample, and gives `None` for all others.
    ///
    /// # Panics
    ///
    /// If there are not that many rows.
    pub fn row_8(&self, y: usize) -> Option<&'a [u8]> {
        assert!(y < self.height, "the plane has only {} rows", self.height);
        match self.samples {
            PlaneSamples::Vp9(picture, plane) if picture.has_bytes() => {
                Some(picture.row_8(plane, y, self.width))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_have_the_right_size() {
        let format = Format {
            width: 5,
            height: 3,
            bit_depth: 8,
            layout: ChromaLayout::Yuv420,
            color_space: ColorSpace::Unknown,
            full_range: false,
        };
        let planes = [8, 4, 4]
            .map(|stride| Samples { data: (0..stride * 4).collect(), stride: stride.into() });
        let frame = Frame::new(Arc::new(Picture { format, planes }));
        let rows: Vec<Vec<_>> = frame.planes().map(|plane| plane.rows().collect()).collect();
        assert_eq!(rows[0], [&[0, 1, 2, 3, 4], &[8, 9, 10, 11, 12], &[16, 17, 18, 19, 20]]);
        assert_eq!(rows[1], [&[0, 1, 2], &[4, 5, 6]]);
        assert_eq!(rows[2], rows[1]);
    }
}
