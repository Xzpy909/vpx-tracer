<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/vpx-tracer-logo-dark.svg">
    <img src="assets/vpx-tracer-logo-light.svg" alt="vpx-tracer" width="480">
  </picture>
</p>

# vpx-tracer

A VP8 and VP9 video decoder in pure Rust, with no dependencies and no unsafe code.

## Status

In development. VP8 works, and VP9 comes next.

### VP8

- Key frames and inter frames, with all prediction modes, split motion and segments
- Golden and alternate reference frames, also hidden ones
- Both loop filters, and all four versions of the format

Every pixel is the same as with libvpx in its 62 test videos for VP8, in 81 more that were encoded
for this project, and in 1000 streams with random contents, which reach what encoders hardly ever
use. Damaged files give errors, and never a panic.

Key frames can ask the player to show the video larger. The decoder ignores that and gives the frames
as they are.

## Use

```rust
use vpx_tracer::{vp8, StreamReader};

let mut decoder = vp8::Decoder::new();
for packet in StreamReader::new(&file)? {
    for frame in decoder.decode(packet?)? {
        for plane in frame.planes() {
            for row in plane.rows() {
                // The samples of a row, as `u16` for all bit depths
            }
        }
    }
}
```

`StreamReader` reads IVF files, and `StreamReader::codec` tells which format they hold. For WebM, a
demuxer gives the packets.

After an error, go on with the next packet. Frames that need the damaged one give errors too, but
from the next key frame on everything is fine again.

This example writes the frames of a video as raw samples, one plane after the other. Without an
output, it measures the time:

```
cargo run --release --example vpxdec -- input.ivf output.yuv
```

## Speed

VP8 runs on one thread for now. On a cloud server, it decodes about 160 frames per second at
1920x1080. libvpx, which has a lot of hand-written assembly, gets about 290 there.

## Tests

`cargo test` decodes the small videos in `tests/data`, damaged versions of them, and random streams.

`cargo test -- --ignored --skip test_vectors` encodes more videos and compares every pixel with
libvpx. It needs an `ffmpeg` with libvpx. `test_vectors` checks the official test videos, which have
to be downloaded first. `tests/suite/vp8_reference.rs` tells how.

## Origin

VP8 is defined by [RFC 6386](https://www.rfc-editor.org/rfc/rfc6386) and by libvpx, its reference
implementation. The code here is original, and libvpx's source was the guide for the details.
It shares some code with
[webp-tracer](https://github.com/Xzpy909/webp-tracer), as lossy WebP images are VP8 key frames.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option. The values of the constant tables in
`src/vp8/tables.rs` are taken from libvpx, whose notice is in [LICENSE-LIBVPX](LICENSE-LIBVPX).
