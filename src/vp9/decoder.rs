//! Puts the parts together: takes packets and gives frames.

use super::bits::BitReader;
use super::draw::Drawing;
use super::grid::Grid;
use super::header::{
    ColorConfig, ContextReset, Earlier, FrameHeader, FrameSize, LevelDeltas, ParsedHeader,
    Segmentation,
};
use super::picture::Picture;
use super::pool::{FrameBlocks, Pool};
use super::predict::inter::Scale;
use super::probabilities::{adapt, CompressedHeader, Probabilities};
use super::tile::{decode_tiles, FrameContext};
use crate::error::{DecodeError, Result};
use crate::frame::Frame;
use std::fmt;
use std::sync::Arc;

/// All eight slots for reference frames
const ALL_SLOTS: u8 = 0xff;

/// Decodes VP9 video.
///
/// Pass the data of each packet to [`decode`](Self::decode), in the order of the file. After an
/// error, go on with the next packet. Frames that need the damaged part give errors too, but
/// from the next key frame on everything is fine again.
///
/// ```
/// use vpx_tracer::{vp9::Decoder, StreamReader};
///
/// # let file = include_bytes!("../../tests/data/vp9-odd-size.ivf");
/// let mut decoder = Decoder::new();
/// for packet in StreamReader::new(file)? {
///     for frame in decoder.decode(packet?)? {
///         println!("{} x {}", frame.width(), frame.height());
///     }
/// }
/// # Ok::<(), vpx_tracer::DecodeError>(())
/// ```
pub struct Decoder {
    max_samples: usize,
    references: [Option<Arc<Picture>>; 8],
    /// The slots that cannot be used any more if there is an error now, with one bit for each.
    at_risk: u8,
    /// What the last frame leaves behind for the next one. After an error there is nothing.
    state: Option<State>,
    pool: Pool,
}

/// What a frame leaves behind for the next one, besides its samples
#[derive(Clone)]
struct State {
    /// The four sets of probabilities that frames can start with.
    contexts: [Arc<Probabilities>; 4],
    level_deltas: LevelDeltas,
    segmentation: Segmentation,
    /// The segment of each block, if there were segments.
    segments: Option<Arc<Grid<u8>>>,
    color: ColorConfig,
    last_frame: Arc<FrameBlocks>,
    last_size: FrameSize,
    was_key_frame: bool,
    was_shown: bool,
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder").field("max_samples", &self.max_samples).finish_non_exhaustive()
    }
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
            references: Default::default(),
            at_risk: ALL_SLOTS,
            state: None,
            pool: Pool::new(std::thread::available_parallelism().map_or(1, usize::from)),
        }
    }

    /// The largest number of threads to use, by default one per CPU core. The result does not
    /// depend on it. Use 1 if the program already decodes several videos at once.
    ///
    /// Set this before the first packet.
    pub fn set_threads(&mut self, threads: usize) {
        self.pool = Pool::new(threads);
    }

    /// Frames with more luma samples than this give an error. The default is 16384 * 16384.
    ///
    /// A few bytes are enough to ask for a very large frame, so this keeps damaged files from
    /// using up the memory.
    pub fn set_max_samples(&mut self, max_samples: usize) {
        self.max_samples = max_samples;
    }

    /// Decodes a packet of a video. This gives one frame, or none if it is only there for later
    /// ones to refer to.
    ///
    /// With several threads, the frame may still be in the works, but errors are always found
    /// here. Looking at the samples waits for them. It is fastest to decode a few more packets
    /// before that, so that the threads always have enough to do.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
        let mut shown = None;
        for data in split_packet(data)? {
            // A packet can have the same frame in several sizes. The last one is the best.
            shown = self.decode_frame(data)?.or(shown);
        }
        self.pool.catch_up();
        Ok(shown.map(Frame::from_vp9).into_iter().collect())
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<Option<Arc<Picture>>> {
        self.at_risk = ALL_SLOTS;
        let result = self.try_decode_frame(data);
        if result.is_err() {
            // Later frames expect something else in these slots.
            for (i, slot) in self.references.iter_mut().enumerate() {
                if self.at_risk >> i & 1 == 1 {
                    *slot = None;
                }
            }
            if self.at_risk != 0 {
                self.state = None;
            }
        }
        result
    }

    fn try_decode_frame(&mut self, data: &[u8]) -> Result<Option<Arc<Picture>>> {
        let mut r = BitReader::new(data);
        let no_segmentation = Segmentation::default();
        let state = self.state.as_ref();
        let earlier = Earlier {
            color: state.map(|state| state.color),
            slots: std::array::from_fn(|i| {
                self.references[i].as_ref().map(|picture| (picture.size, picture.color))
            }),
            level_deltas: state.map_or_else(LevelDeltas::default, |state| state.level_deltas),
            segmentation: state.map_or(&no_segmentation, |state| &state.segmentation),
        };
        let mut refresh = ALL_SLOTS;
        let header = FrameHeader::parse(&mut r, &earlier, &mut refresh);
        self.at_risk = refresh;
        let header = match header? {
            ParsedHeader::New(header) => *header,
            ParsedHeader::ShowExisting(slot) => {
                self.at_risk = 0;
                let picture = self.references[slot].clone();
                return picture.map(Some).ok_or(DecodeError::MissingReference);
            }
        };
        if header.size.width.saturating_mul(header.size.height) > self.max_samples {
            return Err(DecodeError::Unsupported("the frame is larger than allowed"));
        }
        let (references, scales) = self.find_references(&header)?;
        let data = r.remaining_bytes();
        let (compressed, tiles) = data
            .split_at_checked(header.compressed_size)
            .ok_or(DecodeError::Invalid("the compressed header is cut off"))?;

        let defaults = || std::array::from_fn(|_| Arc::default());
        let mut contexts = match (&self.state, header.context_reset) {
            (_, ContextReset::All) => defaults(),
            (Some(state), _) => state.contexts.clone(),
            // Without the probabilities of earlier frames, nothing can be read. Frames without
            // references often start a video, and then the first one uses the defaults.
            (None, _) if header.is_intra => defaults(),
            (None, _) => return Err(DecodeError::MissingReference),
        };
        if let ContextReset::One(index) = header.context_reset {
            contexts[index] = Arc::default();
        }
        let previous = contexts[header.context].clone();
        let mut probabilities = Probabilities::clone(&previous);
        let settings = CompressedHeader::parse(compressed, &header, &mut probabilities)?;

        let state = self.state.as_ref();
        let has_same_size = state.is_some_and(|state| state.last_size == header.size);
        let is_fresh = header.is_intra || header.error_resilient;
        let previous_segments =
            state.and_then(|state| state.segments.clone()).filter(|_| has_same_size && !is_fresh);
        let previous_blocks = state
            .filter(|state| has_same_size && !is_fresh && state.was_shown)
            .map(|state| state.last_frame.clone());
        let context = FrameContext {
            header: &header,
            settings,
            probabilities: &probabilities,
            previous_segments: previous_segments.as_deref(),
            previous_blocks: previous_blocks.as_ref().map(|blocks| &blocks.grid),
            is_usable: scales.map(|scale| scale.is_some()),
        };
        let queue = self.pool.queue();
        let blocks = queue.block_grid(header.size.rows, header.size.columns);
        let decoded = decode_tiles(tiles, &context, blocks, queue)?;

        if header.adapt {
            let is_after_key_frame = state.is_some_and(|state| state.was_key_frame);
            let tx_mode = settings.tx_mode;
            let current = &mut probabilities;
            adapt(current, &previous, &decoded.counts, &header, tx_mode, is_after_key_frame);
        }
        if header.refresh_context {
            contexts[header.context] = Arc::new(probabilities);
        }
        let blocks = Arc::new(FrameBlocks::new(decoded.blocks, queue));
        let picture = Arc::new(Picture::new(header.size, header.color, queue));
        self.state = Some(State {
            contexts,
            level_deltas: header.loop_filter.deltas,
            segmentation: header.segmentation.clone(),
            segments: decoded.segments.map(Arc::new).or(previous_segments),
            color: header.color,
            last_frame: blocks,
            last_size: header.size,
            was_key_frame: header.is_key,
            was_shown: header.show_frame,
        });
        for (i, slot) in self.references.iter_mut().enumerate() {
            if header.refresh >> i & 1 == 1 {
                *slot = Some(picture.clone());
            }
        }
        let is_shown = header.show_frame;
        let scales = scales.map(|scale| scale.unwrap_or(Scale::NONE));
        if picture.has_bytes() {
            Drawing::<u8>::new(header, references, scales, picture.clone(), queue)
                .start(decoded.plans, &self.pool);
        } else {
            Drawing::<u16>::new(header, references, scales, picture.clone(), queue)
                .start(decoded.plans, &self.pool);
        }
        Ok(is_shown.then_some(picture))
    }

    /// The reference frames of a frame by their numbers, and how much larger they are. Those
    /// with a size that is not allowed have no scale.
    #[allow(clippy::type_complexity)]
    fn find_references(
        &self,
        header: &FrameHeader,
    ) -> Result<([Option<Arc<Picture>>; 4], [Option<Scale>; 4])> {
        let mut references: [Option<Arc<Picture>>; 4] = Default::default();
        let mut scales = [Some(Scale::NONE); 4];
        if header.is_intra {
            return Ok((references, scales));
        }
        for (i, &slot) in header.ref_slots.iter().enumerate() {
            let picture = self.references[usize::from(slot)].clone();
            let picture = picture.ok_or(DecodeError::MissingReference)?;
            let (a, b) = (&picture.color, &header.color);
            if (a.bit_depth, a.layout) != (b.bit_depth, b.layout) {
                return Err(DecodeError::Invalid("a reference frame has another format"));
            }
            scales[i + 1] = Scale::new(&header.size, &picture.size);
            references[i + 1] = Some(picture);
        }
        if scales[1..].iter().all(|scale| scale.is_none()) {
            return Err(DecodeError::Invalid("no reference frame has a size that is allowed"));
        }
        Ok((references, scales))
    }
}

/// Finds the frames in a packet. If there are several, their sizes are at the end.
fn split_packet(data: &[u8]) -> Result<Vec<&[u8]>> {
    let Some(&marker) = data.last() else { return Ok(Vec::new()) };
    let count = usize::from(marker & 7) + 1;
    let bytes = usize::from(marker >> 3 & 3) + 1;
    let length = 2 + count * bytes;
    let start = data.len().wrapping_sub(length);
    if marker >> 5 != 0b110 || data.get(start) != Some(&marker) {
        return Ok(vec![data]);
    }
    let (mut data, index) = data.split_at(start);
    let mut frames = Vec::with_capacity(count);
    for size in index[1..=count * bytes].chunks_exact(bytes) {
        let size = size.iter().rev().fold(0, |size, &byte| size << 8 | usize::from(byte));
        let (frame, rest) =
            data.split_at_checked(size).ok_or(DecodeError::Invalid("a frame is cut off"))?;
        if !frame.is_empty() {
            frames.push(frame);
        }
        data = rest;
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets_with_several_frames() {
        let single = [1, 2, 3];
        assert_eq!(split_packet(&single).unwrap(), [&single[..]]);
        let marker = 0b1100_1001;
        let mut packet = vec![1, 2, 3, marker, 1, 0, 2, 0, marker];
        assert_eq!(split_packet(&packet).unwrap(), [&[1][..], &[2, 3]]);
        packet[6] = 3;
        assert!(split_packet(&packet).is_err());
        assert!(split_packet(&[]).unwrap().is_empty());
    }
}
