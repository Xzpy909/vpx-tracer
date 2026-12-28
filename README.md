<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/vpx-tracer-logo-dark.svg">
    <img src="assets/vpx-tracer-logo-light.svg" alt="vpx-tracer" width="480">
  </picture>
</p>

# vpx-tracer

A VP8 and VP9 video decoder in pure Rust, with no dependencies and no unsafe code.

## Status

In development. VP8 and VP9 both work.

### VP8

- Key frames and inter frames, with all prediction modes, split motion and segments
- Golden and alternate reference frames, also hidden ones
- Both loop filters, and all four versions of the format

Every pixel is the same as with libvpx in its 62 test videos for VP8, in 81 more that were encoded
for this project, and in 1000 streams with random contents, which reach what encoders hardly ever
use. Damaged files give errors, and never a panic.

Key frames can ask the player to show the video larger. The decoder ignores that and gives the frames
as they are.

### VP9

- All four profiles: 8, 10 or 12 bits, with 4:2:0, 4:2:2, 4:4:0 and 4:4:4
- Everything in the format, also tiles, segments, lossless blocks, and reference frames of other
  sizes
- Several threads

Every pixel is the same as with libvpx in its 315 test videos for VP9, in 90 more that were encoded
for this project, and in 900 streams with random contents. Damaged files give errors, and never a
panic.

If a packet has the same frame in several sizes, you get the last one, which is the largest.

## Use

```rust
use vpx_tracer::{vp9, StreamReader};

let mut decoder = vp9::Decoder::new(); // Or `vp8::Decoder`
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

For VP9 videos with 8 bits, `plane.row_8(y)` gives a row as `u8`. This is a little faster,
because it is what the decoder uses itself, and `rows` has to make a copy.

`StreamReader` reads IVF files, and `StreamReader::codec` tells which format they hold. For WebM, a
demuxer gives the packets.

After an error, go on with the next packet. Frames that need the damaged one give errors too, but
from the next key frame on everything is fine again.

### Threads

VP9 uses one thread per CPU core by default, and `vp9::Decoder::set_threads` changes that. The result
does not depend on it. Use 1 if your program already decodes several files at once.

With several threads, `decode` can return frames whose samples are still in the works. Looking at a
row waits for it. It is fastest to decode about 8 packets ahead before you look at the first frame,
because then the threads always have enough to do. The example `vpxdec` does this.

VP8 runs on one thread for now.

### Example

This example writes the frames of a video as raw samples, one plane after the other. Without an
output, it measures the time:

```
cargo run --release --example vpxdec -- input.ivf output.yuv
```

## Speed

Decoding 1920x1080 videos on a cloud server with 4 cores, in frames per second:

| Video | 1 thread | 4 threads | libvpx, 1 thread | libvpx, 4 threads |
| --- | ---: | ---: | ---: | ---: |
| VP8 | 160 | | 290 | |
| VP9 | 84 | 184 | 197 | 369 |

libvpx has a lot of hand-written assembly.

If your program only has to run on newer processors, let the compiler use their instructions. With
AVX2, one thread is about 8 to 15 % faster for VP9:

```
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

## Tests

`cargo test` decodes the small videos in `tests/data`, damaged versions of them, and random streams.

`cargo test -- --ignored --skip test_vectors` encodes more videos and compares every pixel with
libvpx. It needs an `ffmpeg` with libvpx. `test_vectors` checks the official test videos, which have
to be downloaded first. `tests/suite/vp8_reference.rs` and `tests/suite/vp9_reference.rs` tell how.

## Origin

VP8 is defined by [RFC 6386](https://www.rfc-editor.org/rfc/rfc6386) and by libvpx, its reference
implementation. VP9 is defined by the
[VP9 Bitstream & Decoding Process Specification](https://www.webmproject.org/vp9/). The code here is
original, and libvpx's source was the guide for the details of VP8. The VP8 decoder shares some code with
[webp-tracer](https://github.com/Xzpy909/webp-tracer), as lossy WebP images are VP8 key frames.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option. The values of the constant tables in
`src/vp8/tables.rs` are taken from libvpx, and those in `src/vp9/tables` are the ones of the VP9
specification, which libvpx has too. Its notice is in [LICENSE-LIBVPX](LICENSE-LIBVPX).

If you pass on vpx-tracer or a program that contains it, please give credit: keep the copyright line and
the text of the license that you chose, and the notice of libvpx. With the Apache License,
[NOTICE](NOTICE) belongs to it too.
