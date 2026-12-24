//! A VP8 and VP9 video decoder in pure Rust, with no dependencies and no unsafe code.

#![allow(dead_code)] // Until the first decoder uses the shared parts.

mod bool_reader;
mod error;
mod frame;
mod stream;

pub use error::DecodeError;
pub use frame::{ChromaLayout, ColorSpace, Frame, Plane};
pub use stream::{Codec, StreamReader};
