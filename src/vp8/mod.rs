//! VP8 video.

mod draw;
mod header;
mod inter;
mod intra;
mod loop_filter;
mod modes;
mod residual;
mod tables;
mod transform;

use crate::error::{DecodeError, Result};
use crate::frame::{ChromaLayout, ColorSpace, Format, Frame, Picture, Samples};
use draw::Drawing;
use header::{read_tag, split_partitions, FrameHeader, Refresh, State};
use modes::ModeReader;
use residual::{read_residuals, Neighbours};
use std::sync::Arc;

/// Decodes VP8 video.
///
/// Pass the data of each packet to [`decode`](Self::decode), in the order of the file. After an
/// error, go on with the next packet. Frames that need the damaged one give errors too, but from
/// the next key frame on everything is fine again.
///
/// ```
/// use vpx_tracer::{vp8, DecodeError, StreamReader};
///
/// fn print_frames(file: &[u8]) -> Result<(), DecodeError> {
///     let mut decoder = vp8::Decoder::new();
///     for packet in StreamReader::new(file)? {
///         for frame in decoder.decode(packet?)? {
///             println!("{}x{}", frame.width(), frame.height());
///         }
///     }
///     Ok(())
/// }
/// # print_frames(include_bytes!("../../tests/data/vp8-inter.ivf")).unwrap();
/// ```
#[derive(Debug)]
pub struct Decoder {
    max_samples: usize,
    state: State,
    color_space: ColorSpace,
    /// The segment of each macroblock.
    segment_map: Vec<u8>,
    /// The last, the golden and the alternate frame. There are either all of them or none.
    references: Option<[Arc<Picture>; 3]>,
    /// Pictures from before, whose memory can be used again once nobody else has them.
    pictures: Vec<Arc<Picture>>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder that has not seen any data yet.
    pub fn new() -> Self {
        Decoder {
            max_samples: 16384 * 16384,
            state: State::default(),
            color_space: ColorSpace::Unknown,
            segment_map: Vec::new(),
            references: None,
            pictures: Vec::new(),
        }
    }

    /// Frames with more luma samples than this give an error. The default is 16384 * 16384, which
    /// allows every size.
    ///
    /// A few bytes are enough to ask for a very large frame, so this keeps damaged files from
    /// using up the memory.
    pub fn set_max_samples(&mut self, max_samples: usize) {
        self.max_samples = max_samples;
    }

    /// Decodes a packet of a video, which holds one frame.
    ///
    /// This gives no frame if it is only there for later ones to refer to. Encoders can also
    /// leave out a frame with an empty packet. Then the one before should stay on the screen.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        let result = self.decode_frame(data);
        if result.is_err() {
            // Later frames expect something else in these slots.
            self.references = None;
        }
        Ok(result?.into_iter().collect())
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<Option<Frame>> {
        let (tag, first_partition, rest) = read_tag(data)?;
        let is_key_frame = tag.key_frame_size.is_some();
        let (width, height) = match (tag.key_frame_size, &self.references) {
            (Some(size), _) => size,
            (None, Some([last, ..])) => (last.format.width, last.format.height),
            (None, None) => return Err(DecodeError::MissingReference),
        };
        if width * height > self.max_samples {
            return Err(DecodeError::Unsupported("the frame is larger than allowed"));
        }

        let mut bits = crate::bool_reader::BoolReader::new(first_partition);
        let header = FrameHeader::read(&mut bits, is_key_frame, &mut self.state)?;
        if is_key_frame {
            self.color_space = header.color_space;
        }
        let mut partitions = split_partitions(rest, header.partition_count)?;

        let (columns, rows) = (width.div_ceil(16), height.div_ceil(16));
        self.segment_map.resize(columns * rows, 0);
        let mut modes = ModeReader::new(
            bits,
            &header,
            &self.state.segments,
            &self.state.probabilities,
            &mut self.segment_map,
            (columns, rows),
        );
        let planes = take_planes(&mut self.pictures, columns, rows);
        let references = self.references.as_ref().filter(|_| !is_key_frame);
        let mut drawing = Drawing::new(planes, references, &header, tag.version);
        let mut top_neighbours = vec![Neighbours::default(); columns];
        for mb_y in 0..rows {
            let tokens = &mut partitions[mb_y % header.partition_count];
            let mut left = Neighbours::default();
            modes.start_row();
            for (mb_x, top) in top_neighbours.iter_mut().enumerate() {
                let macroblock = modes.read(mb_x, mb_y);
                let has_luma_dc = macroblock.has_luma_dc();
                let residuals = if macroblock.has_no_coefficients {
                    top.clear(has_luma_dc);
                    left.clear(has_luma_dc);
                    None
                } else {
                    read_residuals(
                        tokens,
                        &self.state.probabilities.coefficients,
                        &header.steps[usize::from(macroblock.segment)],
                        has_luma_dc,
                        top,
                        &mut left,
                    )
                };
                drawing.draw(mb_x, mb_y, &macroblock, residuals.as_ref());
            }
            if modes.is_overrun() || tokens.is_overrun() {
                return Err(DecodeError::Invalid("the frame is cut off"));
            }
            drawing.finish_row(mb_y);
        }
        let planes = drawing.finish(rows);

        let format = Format {
            width,
            height,
            bit_depth: 8,
            layout: ChromaLayout::Yuv420,
            color_space: self.color_space,
            full_range: false,
        };
        let picture = Arc::new(Picture { format, planes });
        self.pictures.push(picture.clone());
        self.update_references(&header, &picture);
        if let Some(saved) = header.saved_probabilities {
            self.state.probabilities = *saved;
        }
        Ok(tag.is_shown.then(|| Frame::new(picture)))
    }

    fn update_references(&mut self, header: &FrameHeader, new: &Arc<Picture>) {
        let Some([last, golden, alternate]) = &mut self.references else {
            self.references = Some([(); 3].map(|_| new.clone()));
            return;
        };
        // The order matters if both change: golden can get what is new in the alternate slot.
        for (refresh, is_golden) in
            [(header.refresh_alternate, false), (header.refresh_golden, true)]
        {
            let source = match (refresh, is_golden) {
                (Refresh::Keep | Refresh::New, _) => continue,
                (Refresh::Last, _) => last.clone(),
                (Refresh::Other, true) => alternate.clone(),
                (Refresh::Other, false) => golden.clone(),
            };
            *if is_golden { &mut *golden } else { &mut *alternate } = source;
        }
        if header.refresh_golden == Refresh::New {
            *golden = new.clone();
        }
        if header.refresh_alternate == Refresh::New {
            *alternate = new.clone();
        }
        if header.refresh_last {
            *last = new.clone();
        }
    }
}

/// Gives planes for so many macroblocks, which can still have old samples.
fn take_planes(pictures: &mut Vec<Arc<Picture>>, columns: usize, rows: usize) -> [Samples; 3] {
    let stride = columns * 16;
    let length = stride * rows * 16;
    // Three pictures can be references, and some more can wait to be shown.
    const MAX_PICTURES: usize = 8;
    if pictures.len() >= MAX_PICTURES {
        pictures.retain(|picture| Arc::strong_count(picture) == 1);
    }
    while let Some(i) = pictures.iter().position(|picture| Arc::strong_count(picture) == 1) {
        if let Ok(Picture { planes, .. }) = Arc::try_unwrap(pictures.swap_remove(i)) {
            if planes[0].stride == stride && planes[0].data.len() == length {
                return planes;
            }
        }
    }
    [(stride, length), (stride / 2, length / 4), (stride / 2, length / 4)]
        .map(|(stride, length)| Samples { data: vec![0; length], stride })
}
