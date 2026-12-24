//! IVF files, which hold nothing but video.

use crate::error::{DecodeError, Result};

/// The format of a video.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Codec {
    /// For [`vp8::Decoder`](crate::vp8::Decoder).
    Vp8,
    /// VP9
    Vp9,
}

/// Splits an IVF file into the packets that the decoders take.
///
/// WebM and other files need a demuxer instead.
#[derive(Clone, Debug)]
pub struct StreamReader<'a> {
    codec: Codec,
    rest: &'a [u8],
    frame_rate: Option<(u32, u32)>,
}

impl<'a> StreamReader<'a> {
    /// Reads the header of a file.
    pub fn new(data: &'a [u8]) -> Result<Self, DecodeError> {
        if !data.starts_with(b"DKIF") {
            return Err(DecodeError::Invalid("the file is not in the IVF format"));
        }
        if data.len() < 32 {
            return Err(DecodeError::Invalid("the IVF header is cut off"));
        }
        let codec = match &data[8..12] {
            b"VP80" => Codec::Vp8,
            b"VP90" => Codec::Vp9,
            _ => return Err(DecodeError::Unsupported("the IVF file holds neither VP8 nor VP9")),
        };
        let header_size = usize::from(u16::from_le_bytes([data[6], data[7]])).max(32);
        let rest = data.get(header_size..).unwrap_or(&[]);
        let number =
            |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        let rate = (number(16), number(20));
        let frame_rate =
            Some(rate).filter(|&(numerator, denominator)| numerator > 0 && denominator > 0);
        Ok(StreamReader { codec, rest, frame_rate })
    }

    /// Which decoder the packets are for.
    pub fn codec(&self) -> Codec {
        self.codec
    }

    /// Frames per second as a fraction, if the file has them. They are not always right.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        self.frame_rate
    }

    fn next_packet(&mut self) -> Result<&'a [u8]> {
        const CUT_OFF: DecodeError = DecodeError::Invalid("an IVF frame is cut off");
        let (header, rest) = self.rest.split_at_checked(12).ok_or(CUT_OFF)?;
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let (packet, rest) = rest.split_at_checked(size).ok_or(CUT_OFF)?;
        self.rest = rest;
        Ok(packet)
    }
}

impl<'a> Iterator for StreamReader<'a> {
    type Item = Result<&'a [u8], DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let packet = self.next_packet();
        if packet.is_err() {
            self.rest = &[];
        }
        Some(packet)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packets() {
        let mut data = b"DKIF\0\0\x20\0VP80".to_vec();
        data.extend_from_slice(&[64, 0, 48, 0, 30, 0, 0, 0, 1, 0, 0, 0]);
        data.resize(32, 0);
        for packet in [&[1, 2, 3][..], &[], &[4]] {
            data.extend_from_slice(&[packet.len() as u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            data.extend_from_slice(packet);
        }
        let reader = StreamReader::new(&data).unwrap();
        assert_eq!((reader.codec(), reader.frame_rate()), (Codec::Vp8, Some((30, 1))));
        let packets: Vec<_> = reader.map(Result::unwrap).collect();
        assert_eq!(packets, [&[1, 2, 3][..], &[], &[4]]);

        data.pop();
        let results: Vec<_> = StreamReader::new(&data).unwrap().map(|p| p.is_ok()).collect();
        assert_eq!(results, [true, true, false]);

        data[8..12].copy_from_slice(b"VP90");
        assert_eq!(StreamReader::new(&data).unwrap().codec(), Codec::Vp9);
    }

    #[test]
    fn other_files() {
        assert!(StreamReader::new(b"").is_err());
        assert!(StreamReader::new(b"RIFF1234AVI ").is_err());
        assert!(StreamReader::new(b"DKIF").is_err());
        let av1 = [&b"DKIF\0\0\x20\0AV01"[..], &[0; 20]].concat();
        assert!(matches!(StreamReader::new(&av1), Err(DecodeError::Unsupported(_))));
    }
}
