//! A VP8 and VP9 video decoder in pure Rust, with no dependencies and no unsafe code.
//!
//! [`vp8::Decoder`] takes the packets of a video and gives frames. VP9 is still missing. For `.ivf`
//! files, [`StreamReader`] finds the packets. For WebM they come from a demuxer.
//!
//! Damaged files give errors, never a panic. After an error, decoding can go on with the next
//! packet.

mod bool_reader;
mod error;
mod frame;
mod stream;
pub mod vp8;

pub use error::DecodeError;
pub use frame::{ChromaLayout, ColorSpace, Frame, Plane};
pub use stream::{Codec, StreamReader};
